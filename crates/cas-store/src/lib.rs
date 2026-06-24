//! Content-addressed blob store with page-level deduplication and pluggable
//! compression.
//!
//! This is the storage substrate that makes per-kernel capture viable: identical
//! content (e.g. weights re-read by a kernel on every iteration) is stored
//! exactly once, addressed by the BLAKE3 hash of its *uncompressed* bytes.
//! Buffers are additionally split into fixed-size pages so that a buffer which
//! changes in only a few pages between dispatches stores just the changed pages
//! (dirty-delta), with unchanged pages deduping for free.
//!
//! On-disk layout (rooted at `root`):
//! ```text
//! root/objects/<aa>/<hex-hash>    # one file per unique blob
//! ```
//! Each object file is `[codec:u8][orig_len:u64-le][payload...]`.

use std::fs;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

mod blobid;
pub use blobid::BlobId;

/// Default page size used for buffer chunking (64 KiB). Chosen to balance
/// dedup granularity against per-page bookkeeping overhead.
pub const DEFAULT_PAGE_SIZE: u32 = 64 * 1024;

/// Compression codec applied to a stored object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Codec {
    Raw,
    /// zstd at the given level (best ratio; ~hundreds of MB/s/core).
    Zstd(i32),
    /// lz4 (fastest; multi-GB/s/core, lower ratio).
    Lz4,
}

impl Codec {
    fn tag(self) -> u8 {
        match self {
            Codec::Raw => 0,
            Codec::Zstd(_) => 1,
            Codec::Lz4 => 2,
        }
    }
}

/// Outcome of a `put`, used to compute dedup statistics.
#[derive(Debug, Clone, Copy)]
pub struct PutOutcome {
    pub id: BlobId,
    /// True if the object did not previously exist in the store.
    pub newly_stored: bool,
    /// Bytes actually written to disk (0 if it already existed).
    pub stored_bytes: u64,
    /// Original (uncompressed) length.
    pub logical_bytes: u64,
}

/// A buffer captured as an ordered list of content-addressed pages.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ChunkedBuffer {
    pub total_len: u64,
    pub page_size: u32,
    pub pages: Vec<BlobId>,
}

/// Running totals for reporting how effective dedup/compression were.
#[derive(Debug, Default, Clone, Copy)]
pub struct StoreStats {
    pub logical_bytes: u64,
    pub stored_bytes: u64,
    pub objects_written: u64,
    pub objects_deduped: u64,
}

impl StoreStats {
    fn record(&mut self, o: &PutOutcome) {
        self.logical_bytes += o.logical_bytes;
        self.stored_bytes += o.stored_bytes;
        if o.newly_stored {
            self.objects_written += 1;
        } else {
            self.objects_deduped += 1;
        }
    }

    /// Logical bytes divided by stored bytes. >1 means we saved space.
    pub fn reduction_ratio(&self) -> f64 {
        if self.stored_bytes == 0 {
            return 0.0;
        }
        self.logical_bytes as f64 / self.stored_bytes as f64
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CasError {
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("object {0} not found")]
    NotFound(BlobId),
    #[error("corrupt object {0}: {1}")]
    Corrupt(BlobId, String),
    #[error("decompression failed: {0}")]
    Decompress(String),
}

/// A content-addressed store backed by a directory tree.
pub struct CasStore {
    objects_dir: PathBuf,
    default_codec: Codec,
    stats: parking_lot_lite::Mutex<StoreStats>,
}

// Minimal mutex wrapper so cas-store has no external sync dependency.
mod parking_lot_lite {
    use std::sync::Mutex as StdMutex;
    pub struct Mutex<T>(StdMutex<T>);
    impl<T> Mutex<T> {
        pub fn new(v: T) -> Self {
            Mutex(StdMutex::new(v))
        }
        pub fn lock(&self) -> std::sync::MutexGuard<'_, T> {
            self.0.lock().unwrap_or_else(|e| e.into_inner())
        }
    }
}

impl CasStore {
    /// Open (creating if needed) a store rooted at `root`.
    pub fn open(root: impl AsRef<Path>, default_codec: Codec) -> Result<Self, CasError> {
        let objects_dir = root.as_ref().join("objects");
        fs::create_dir_all(&objects_dir)?;
        Ok(CasStore {
            objects_dir,
            default_codec,
            stats: parking_lot_lite::Mutex::new(StoreStats::default()),
        })
    }

    pub fn stats(&self) -> StoreStats {
        *self.stats.lock()
    }

    fn path_for(&self, id: &BlobId) -> PathBuf {
        let hex = id.to_hex();
        self.objects_dir.join(&hex[0..2]).join(hex)
    }

    pub fn has(&self, id: &BlobId) -> bool {
        self.path_for(id).exists()
    }

    /// Store `data`, returning its id. Deduplicates: if an object with the same
    /// content hash already exists, nothing is written.
    pub fn put(&self, data: &[u8]) -> Result<PutOutcome, CasError> {
        self.put_with(data, self.default_codec)
    }

    pub fn put_with(&self, data: &[u8], codec: Codec) -> Result<PutOutcome, CasError> {
        let id = BlobId::of(data);
        let path = self.path_for(&id);
        if path.exists() {
            let outcome = PutOutcome {
                id,
                newly_stored: false,
                stored_bytes: 0,
                logical_bytes: data.len() as u64,
            };
            self.stats.lock().record(&outcome);
            return Ok(outcome);
        }

        let payload = compress(data, codec)?;
        let mut object = Vec::with_capacity(payload.len() + 9);
        object.push(codec.tag());
        object.extend_from_slice(&(data.len() as u64).to_le_bytes());
        object.extend_from_slice(&payload);

        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        // Atomic publish via temp file + rename. The temp name includes the pid
        // and id so concurrent writers do not collide.
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&object)?;
            f.flush()?;
        }
        // rename is atomic on the same filesystem; if another writer won the
        // race the destination already exists and we can drop our temp.
        match fs::rename(&tmp, &path) {
            Ok(()) => {}
            Err(_) if path.exists() => {
                let _ = fs::remove_file(&tmp);
            }
            Err(e) => return Err(e.into()),
        }

        let outcome = PutOutcome {
            id,
            newly_stored: true,
            stored_bytes: object.len() as u64,
            logical_bytes: data.len() as u64,
        };
        self.stats.lock().record(&outcome);
        Ok(outcome)
    }

    /// Retrieve and decompress an object.
    pub fn get(&self, id: &BlobId) -> Result<Vec<u8>, CasError> {
        let path = self.path_for(id);
        let mut f = match fs::File::open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Err(CasError::NotFound(*id)),
            Err(e) => return Err(e.into()),
        };
        let mut object = Vec::new();
        f.read_to_end(&mut object)?;
        if object.len() < 9 {
            return Err(CasError::Corrupt(*id, "truncated header".into()));
        }
        let tag = object[0];
        let orig_len = u64::from_le_bytes(object[1..9].try_into().unwrap()) as usize;
        let payload = &object[9..];
        let data = decompress(tag, payload, orig_len)?;
        if data.len() != orig_len {
            return Err(CasError::Corrupt(*id, "length mismatch".into()));
        }
        Ok(data)
    }

    /// Split `data` into pages, store each page (deduped), and return the page
    /// list. This is how read-sets / write-sets are persisted: re-reading the
    /// same buffer later only stores the pages that actually changed.
    pub fn put_buffer(&self, data: &[u8], page_size: u32) -> Result<ChunkedBuffer, CasError> {
        let ps = page_size as usize;
        let mut pages = Vec::with_capacity(data.len() / ps.max(1) + 1);
        for chunk in data.chunks(ps.max(1)) {
            pages.push(self.put(chunk)?.id);
        }
        Ok(ChunkedBuffer {
            total_len: data.len() as u64,
            page_size,
            pages,
        })
    }

    /// Reassemble a buffer previously stored with [`put_buffer`].
    pub fn read_buffer(&self, cb: &ChunkedBuffer) -> Result<Vec<u8>, CasError> {
        let mut out = Vec::with_capacity(cb.total_len as usize);
        for page in &cb.pages {
            out.extend_from_slice(&self.get(page)?);
        }
        Ok(out)
    }
}

fn compress(data: &[u8], codec: Codec) -> Result<Vec<u8>, CasError> {
    Ok(match codec {
        Codec::Raw => data.to_vec(),
        Codec::Zstd(level) => zstd::stream::encode_all(data, level)?,
        Codec::Lz4 => lz4_flex::compress(data),
    })
}

fn decompress(tag: u8, payload: &[u8], orig_len: usize) -> Result<Vec<u8>, CasError> {
    Ok(match tag {
        0 => payload.to_vec(),
        1 => zstd::stream::decode_all(payload).map_err(|e| CasError::Decompress(e.to_string()))?,
        2 => lz4_flex::decompress(payload, orig_len)
            .map_err(|e| CasError::Decompress(e.to_string()))?,
        other => return Err(CasError::Decompress(format!("unknown codec tag {other}"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_collapses_identical_content() {
        let dir = tempdir();
        let store = CasStore::open(&dir, Codec::Zstd(3)).unwrap();
        let weights = vec![7u8; 1 << 20];
        // Simulate a weight buffer read by 100 dispatches.
        for _ in 0..100 {
            store.put_buffer(&weights, DEFAULT_PAGE_SIZE).unwrap();
        }
        let s = store.stats();
        // Only the first pass should have written objects.
        assert!(s.objects_written < s.objects_deduped);
        assert!(s.reduction_ratio() > 50.0);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn roundtrip_buffer() {
        let dir = tempdir();
        let store = CasStore::open(&dir, Codec::Lz4).unwrap();
        let mut data = vec![0u8; 200_000];
        for (i, b) in data.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let cb = store.put_buffer(&data, 4096).unwrap();
        let back = store.read_buffer(&cb).unwrap();
        assert_eq!(data, back);
        std::fs::remove_dir_all(&dir).ok();
    }

    fn tempdir() -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("cas-test-{}-{}", std::process::id(), rand_u64()));
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn rand_u64() -> u64 {
        use std::time::{SystemTime, UNIX_EPOCH};
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64
    }
}
