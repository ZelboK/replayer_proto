//! On-disk format for det_replay capsules.
//!
//! A capsule is a directory:
//! ```text
//! <capsule>/
//!   manifest.json     # human-readable header + capture config + stats
//!   records.bin       # bincode Vec<KernelRecord> referencing CAS blobs
//!   cas/objects/...   # the content-addressed store (see `cas-store`)
//! ```
//!
//! The format is versioned and intentionally able to express more than the v1
//! per-kernel model (e.g. a future checkpoint/whole-program mode) without a
//! breaking change: [`CaptureMode`] is recorded in the manifest and new record
//! variants can be added behind it.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

use cas_store::{CasStore, ChunkedBuffer, Codec};
use serde::{Deserialize, Serialize};

pub use cas_store::BlobId;

/// Bump on any breaking change to `records.bin` / manifest semantics.
pub const FORMAT_VERSION: u32 = 2;
pub const MIN_READABLE_FORMAT_VERSION: u32 = 1;

pub const MANIFEST_FILE: &str = "manifest.json";
pub const RECORDS_FILE: &str = "records.bin";
pub const CAS_SUBDIR: &str = "cas";

#[derive(Debug, thiserror::Error)]
pub enum FormatError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("bincode error: {0}")]
    Bincode(#[from] bincode::Error),
    #[error("cas error: {0}")]
    Cas(#[from] cas_store::CasError),
    #[error("unsupported format version {found} (this build supports {supported})")]
    Version { found: u32, supported: u32 },
    #[error("invalid capsule operation: {0}")]
    Invalid(String),
}

/// What replay model the capsule was recorded for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CaptureMode {
    /// Each dispatch is a self-contained capsule entry (the v1 default).
    PerKernelIsolated,
    /// Reserved: periodic checkpoints + op log.
    CheckpointLog,
}

/// How the read-set of each dispatch was determined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReadSetStrategy {
    /// Snapshot every live allocation (robust, relies on dedup to control size).
    AllLive,
    /// Scan the kernarg blob for pointers into live allocations.
    KernargPointerScan,
}

/// The accelerator the capture was recorded on.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AgentInfo {
    pub name: String,
    /// e.g. "gfx942". Replay on a different ISA requires recompilation.
    pub isa: String,
    pub agent_handle: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RuntimeInfo {
    pub hsa_version: String,
    pub rocm_path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureConfig {
    pub mode: CaptureMode,
    pub read_set_strategy: ReadSetStrategy,
    pub page_size: u32,
    /// Codec name recorded for provenance (e.g. "zstd:3").
    pub codec: String,
    /// Maximum number of captured invocations per unique kernel signature.
    pub invocation_cap: Option<u32>,
    /// Optional symbol substring applied before dispatches are captured.
    #[serde(default)]
    pub kernel_filter: Option<String>,
}

/// AQL kernel-dispatch geometry, copied verbatim from the dispatch packet.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Geometry {
    pub grid_size: [u32; 3],
    pub workgroup_size: [u16; 3],
    pub group_segment_size: u32,
    pub private_segment_size: u32,
    pub kernarg_size: u32,
}

/// A lossless copy of the 64-byte AQL dispatch packet submitted by the
/// application. Replay replaces only the process-local fields (kernel object,
/// kernarg address, dependency/completion signals); every scheduling and
/// geometry bit remains identical to capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DispatchPacketKind {
    Standard,
    AmdExtended,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DispatchPacketTemplate {
    pub kind: DispatchPacketKind,
    /// Exactly one AQL packet. A Vec is used so serde/bincode v1 toolchains do
    /// not depend on fixed-array support above 32 elements.
    pub bytes: Vec<u8>,
    /// Whether the original extended packet carried a dependency signal.
    /// Replay intentionally substitutes an already-satisfied dependency after
    /// restoring the captured input state.
    pub dependency_present: bool,
}

impl DispatchPacketTemplate {
    pub const SIZE: usize = 64;

    pub fn new(
        kind: DispatchPacketKind,
        bytes: Vec<u8>,
        dependency_present: bool,
    ) -> Result<Self, FormatError> {
        if bytes.len() != Self::SIZE {
            return Err(FormatError::Invalid(format!(
                "dispatch packet template is {} bytes, expected {}",
                bytes.len(),
                Self::SIZE
            )));
        }
        Ok(Self {
            kind,
            bytes,
            dependency_present,
        })
    }
}

/// Identifies a buffer's role in a dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BufferRole {
    /// Read by the kernel (an input).
    Read,
    /// Written by the kernel (golden output / restore set).
    Write,
}

/// A captured device buffer, addressed by its virtual address at capture time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BufferSnapshot {
    /// Virtual address of the allocation at capture time.
    pub va: u64,
    /// Size of the allocation in bytes.
    pub size: u64,
    pub role: BufferRole,
    /// The buffer's contents as content-addressed pages.
    pub data: ChunkedBuffer,
}

/// A stable identity for a kernel invocation, used by the capture policy to cap
/// how many invocations of the "same" kernel are captured.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct KernelSignature {
    pub symbol_name: String,
    pub kernarg_size: u32,
    pub grid_size: [u32; 3],
    pub workgroup_size: [u16; 3],
}

/// One captured dispatch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelRecord {
    /// Monotonic capture index (submission order).
    pub index: u64,
    pub symbol_name: String,
    /// The loaded code object (hsaco) bytes, deduped in the CAS.
    pub code_object: Option<BlobId>,
    /// Device address of the kernel object (for cross-referencing).
    pub kernel_object: u64,
    pub geometry: Geometry,
    /// Original packet bytes. Absent only in capsules upgraded from v1.
    pub dispatch_packet: Option<DispatchPacketTemplate>,
    /// The kernarg segment bytes.
    pub kernarg: BlobId,
    pub read_set: Vec<BufferSnapshot>,
    /// Buffers (or pages) the kernel wrote: the golden output + restore set.
    pub write_set: Vec<BufferSnapshot>,
    pub signature: KernelSignature,
    /// Optional failure annotation set by the flight-recorder.
    pub failure: Option<String>,
}

/// Exact v1 bincode layout. Serde defaults cannot make a sequence-based
/// bincode struct grow compatibly, so v1 records are decoded explicitly and
/// upgraded in memory.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct KernelRecordV1 {
    index: u64,
    symbol_name: String,
    code_object: Option<BlobId>,
    kernel_object: u64,
    geometry: Geometry,
    kernarg: BlobId,
    read_set: Vec<BufferSnapshot>,
    write_set: Vec<BufferSnapshot>,
    signature: KernelSignature,
    failure: Option<String>,
}

impl From<KernelRecordV1> for KernelRecord {
    fn from(v1: KernelRecordV1) -> Self {
        Self {
            index: v1.index,
            symbol_name: v1.symbol_name,
            code_object: v1.code_object,
            kernel_object: v1.kernel_object,
            geometry: v1.geometry,
            dispatch_packet: None,
            kernarg: v1.kernarg,
            read_set: v1.read_set,
            write_set: v1.write_set,
            signature: v1.signature,
            failure: v1.failure,
        }
    }
}

/// Aggregate capture statistics for the manifest.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CaptureStats {
    pub dispatches_seen: u64,
    pub dispatches_captured: u64,
    pub logical_bytes: u64,
    pub stored_bytes: u64,
    pub objects_written: u64,
    pub objects_deduped: u64,
}

impl CaptureStats {
    pub fn reduction_ratio(&self) -> f64 {
        if self.stored_bytes == 0 {
            0.0
        } else {
            self.logical_bytes as f64 / self.stored_bytes as f64
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub format_version: u32,
    pub tool_version: String,
    pub created_unix: u64,
    pub agent: AgentInfo,
    pub runtime: RuntimeInfo,
    pub config: CaptureConfig,
    pub stats: CaptureStats,
}

impl Manifest {
    pub fn new(agent: AgentInfo, runtime: RuntimeInfo, config: CaptureConfig) -> Self {
        Manifest {
            format_version: FORMAT_VERSION,
            tool_version: env!("CARGO_PKG_VERSION").to_string(),
            created_unix: now_unix(),
            agent,
            runtime,
            config,
            stats: CaptureStats::default(),
        }
    }
}

fn now_unix() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Incrementally builds a capsule on disk.
pub struct CapsuleWriter {
    dir: PathBuf,
    store: CasStore,
    manifest: Manifest,
    records: Vec<KernelRecord>,
}

impl CapsuleWriter {
    pub fn create(
        dir: impl AsRef<Path>,
        manifest: Manifest,
        codec: Codec,
    ) -> Result<Self, FormatError> {
        let dir = dir.as_ref().to_path_buf();
        fs::create_dir_all(&dir)?;
        let store = CasStore::open(dir.join(CAS_SUBDIR), codec)?;
        Ok(CapsuleWriter {
            dir,
            store,
            manifest,
            records: Vec::new(),
        })
    }

    pub fn store(&self) -> &CasStore {
        &self.store
    }

    pub fn manifest_mut(&mut self) -> &mut Manifest {
        &mut self.manifest
    }

    pub fn push_record(&mut self, rec: KernelRecord) {
        self.records.push(rec);
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    /// Flush the manifest (with final stats) and records to disk.
    pub fn finish(mut self) -> Result<PathBuf, FormatError> {
        let s = self.store.stats();
        self.manifest.stats.logical_bytes = s.logical_bytes;
        self.manifest.stats.stored_bytes = s.stored_bytes;
        self.manifest.stats.objects_written = s.objects_written;
        self.manifest.stats.objects_deduped = s.objects_deduped;
        self.manifest.stats.dispatches_captured = self.records.len() as u64;

        let manifest_json = serde_json::to_vec_pretty(&self.manifest)?;
        fs::write(self.dir.join(MANIFEST_FILE), manifest_json)?;

        let records_bin = bincode::serialize(&self.records)?;
        fs::write(self.dir.join(RECORDS_FILE), records_bin)?;
        Ok(self.dir)
    }
}

/// Reads a capsule from disk for inspection / replay.
pub struct CapsuleReader {
    dir: PathBuf,
    store: CasStore,
    manifest: Manifest,
    records: Vec<KernelRecord>,
}

impl CapsuleReader {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self, FormatError> {
        let dir = dir.as_ref().to_path_buf();
        let manifest: Manifest = serde_json::from_slice(&fs::read(dir.join(MANIFEST_FILE))?)?;
        if !(MIN_READABLE_FORMAT_VERSION..=FORMAT_VERSION).contains(&manifest.format_version) {
            return Err(FormatError::Version {
                found: manifest.format_version,
                supported: FORMAT_VERSION,
            });
        }
        let record_bytes = fs::read(dir.join(RECORDS_FILE))?;
        let records: Vec<KernelRecord> = if manifest.format_version == 1 {
            bincode::deserialize::<Vec<KernelRecordV1>>(&record_bytes)?
                .into_iter()
                .map(Into::into)
                .collect()
        } else {
            bincode::deserialize(&record_bytes)?
        };
        // Codec on read is irrelevant (it is stored per object); use Raw default.
        let store = CasStore::open(dir.join(CAS_SUBDIR), Codec::Raw)?;
        Ok(CapsuleReader {
            dir,
            store,
            manifest,
            records,
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn manifest(&self) -> &Manifest {
        &self.manifest
    }

    pub fn store(&self) -> &CasStore {
        &self.store
    }

    pub fn records(&self) -> &[KernelRecord] {
        &self.records
    }

    /// Materialize a buffer snapshot's bytes from the CAS.
    pub fn read_snapshot(&self, snap: &BufferSnapshot) -> Result<Vec<u8>, FormatError> {
        Ok(self.store.read_buffer(&snap.data)?)
    }

    /// Write a self-contained capsule containing only `records` and the CAS
    /// objects reachable from them.
    pub fn extract_records(
        &self,
        out_dir: impl AsRef<Path>,
        records: &[KernelRecord],
    ) -> Result<PathBuf, FormatError> {
        if records.is_empty() {
            return Err(FormatError::Invalid(
                "at least one dispatch record must be selected".into(),
            ));
        }
        let out_dir = out_dir.as_ref();
        if out_dir.exists() {
            return Err(FormatError::Invalid(format!(
                "output path already exists: {}",
                out_dir.display()
            )));
        }

        let codec = parse_codec_name(&self.manifest.config.codec)?;
        let manifest = Manifest::new(
            self.manifest.agent.clone(),
            self.manifest.runtime.clone(),
            self.manifest.config.clone(),
        );
        let mut writer = CapsuleWriter::create(out_dir, manifest, codec)?;
        let mut copied = HashSet::new();

        for record in records {
            let ids = std::iter::once(record.kernarg)
                .chain(record.code_object)
                .chain(
                    record
                        .read_set
                        .iter()
                        .chain(record.write_set.iter())
                        .flat_map(|snapshot| snapshot.data.pages.iter().copied()),
                );
            for id in ids {
                if copied.insert(id) {
                    let bytes = self.store.get(&id)?;
                    let copied_id = writer.store().put(&bytes)?.id;
                    if copied_id != id {
                        return Err(FormatError::Invalid(format!(
                            "content id changed while copying object {id}"
                        )));
                    }
                }
            }
            writer.push_record(record.clone());
        }
        writer.manifest_mut().stats.dispatches_seen = records.len() as u64;
        Ok(writer.finish()?)
    }
}

fn parse_codec_name(name: &str) -> Result<Codec, FormatError> {
    match name {
        "raw" => Ok(Codec::Raw),
        "lz4" => Ok(Codec::Lz4),
        z if z == "zstd" || z.starts_with("zstd:") => {
            let level = z
                .split(':')
                .nth(1)
                .map(str::parse)
                .transpose()
                .map_err(|_| FormatError::Invalid(format!("invalid codec '{name}'")))?
                .unwrap_or(3);
            Ok(Codec::Zstd(level))
        }
        _ => Err(FormatError::Invalid(format!("unsupported codec '{name}'"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tempdir(tag: &str) -> PathBuf {
        let unique = format!(
            "capsule-{tag}-{}-{}",
            std::process::id(),
            now_unix()
        );
        let path = std::env::temp_dir().join(unique);
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn config() -> CaptureConfig {
        CaptureConfig {
            mode: CaptureMode::PerKernelIsolated,
            read_set_strategy: ReadSetStrategy::AllLive,
            page_size: 4096,
            codec: "raw".into(),
            invocation_cap: Some(1),
            kernel_filter: Some("kernel".into()),
        }
    }

    fn signature() -> KernelSignature {
        KernelSignature {
            symbol_name: "kernel".into(),
            kernarg_size: 8,
            grid_size: [64, 8, 2],
            workgroup_size: [32, 2, 1],
        }
    }

    #[test]
    fn v2_round_trips_standard_and_extended_packet_templates() {
        let dir = tempdir("v2-packets");
        let manifest = Manifest::new(AgentInfo::default(), RuntimeInfo::default(), config());
        let mut writer = CapsuleWriter::create(&dir, manifest, Codec::Raw).unwrap();
        let kernarg = writer.store().put(&[0u8; 8]).unwrap().id;
        for (index, kind) in [
            DispatchPacketKind::Standard,
            DispatchPacketKind::AmdExtended,
        ]
        .into_iter()
        .enumerate()
        {
            let mut bytes = (0..DispatchPacketTemplate::SIZE)
                .map(|n| (n as u8).wrapping_add(index as u8))
                .collect::<Vec<_>>();
            // Exercise non-default setup/fence/perf/cluster/dependency bytes.
            bytes[0] = 0x5a;
            bytes[2] = 0xc3;
            bytes[19] = 7;
            writer.push_record(KernelRecord {
                index: index as u64,
                symbol_name: "kernel".into(),
                code_object: None,
                kernel_object: 0x1234,
                geometry: Geometry {
                    grid_size: [64, 8, 2],
                    workgroup_size: [32, 2, 1],
                    group_segment_size: 4096,
                    private_segment_size: 128,
                    kernarg_size: 8,
                },
                dispatch_packet: Some(
                    DispatchPacketTemplate::new(
                        kind,
                        bytes.clone(),
                        kind == DispatchPacketKind::AmdExtended,
                    )
                    .unwrap(),
                ),
                kernarg,
                read_set: vec![],
                write_set: vec![],
                signature: signature(),
                failure: None,
            });
        }
        writer.finish().unwrap();
        let reader = CapsuleReader::open(&dir).unwrap();
        assert_eq!(reader.manifest().format_version, 2);
        assert_eq!(reader.records().len(), 2);
        assert_eq!(
            reader.records()[1].dispatch_packet.as_ref().unwrap().kind,
            DispatchPacketKind::AmdExtended
        );
        assert!(reader.records()[1]
            .dispatch_packet
            .as_ref()
            .unwrap()
            .dependency_present);
        assert_eq!(reader.records()[1].geometry.grid_size, [64, 8, 2]);
        fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn reads_v1_records_without_packet_template() {
        let dir = tempdir("v1-compat");
        let store = CasStore::open(dir.join(CAS_SUBDIR), Codec::Raw).unwrap();
        let kernarg = store.put(&[0u8; 8]).unwrap().id;
        let mut manifest = Manifest::new(AgentInfo::default(), RuntimeInfo::default(), config());
        manifest.format_version = 1;
        fs::write(
            dir.join(MANIFEST_FILE),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
        let records = vec![KernelRecordV1 {
            index: 0,
            symbol_name: "kernel".into(),
            code_object: None,
            kernel_object: 1,
            geometry: Geometry::default(),
            kernarg,
            read_set: vec![],
            write_set: vec![],
            signature: signature(),
            failure: None,
        }];
        fs::write(dir.join(RECORDS_FILE), bincode::serialize(&records).unwrap()).unwrap();
        let reader = CapsuleReader::open(&dir).unwrap();
        assert_eq!(reader.records().len(), 1);
        assert!(reader.records()[0].dispatch_packet.is_none());
        fs::remove_dir_all(dir).ok();
    }
}
