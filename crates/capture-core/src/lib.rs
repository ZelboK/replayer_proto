//! The capture engine.
//!
//! This crate is deliberately free of any HSA dependency: all device access goes
//! through the [`DeviceMemory`] trait, which the intercept shim implements with
//! real D2H copies and tests implement with an in-memory fake. That keeps the
//! core logic (allocation tracking, read/write-set determination, capture
//! policy, golden-output diffing) testable on any host.
//!
//! The write-set is determined the portable way: snapshot the candidate buffers
//! *before* the dispatch, let it run, snapshot *after*, and diff at page
//! granularity. Pages whose content hash changed are the write-set (the golden
//! output and the restore set for repeated replay). Content-addressed storage
//! makes both snapshots cheap - unchanged pages (e.g. weights) dedup to nothing.

use std::collections::HashMap;

use capsule_format::{
    BufferRole, BufferSnapshot, CaptureMode, CapsuleWriter, DispatchPacketTemplate, Geometry,
    KernelRecord, KernelSignature, ReadSetStrategy,
};
use cas_store::BlobId;

mod registry;
pub use registry::{AllocInfo, AllocRegistry, PoolKind};

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("device memory access failed: {0}")]
    Device(String),
    #[error("cas error: {0}")]
    Cas(#[from] cas_store::CasError),
    #[error("format error: {0}")]
    Format(#[from] capsule_format::FormatError),
}

/// Abstraction over reading device memory (a D2H copy in the real shim).
pub trait DeviceMemory {
    /// Read `out.len()` bytes starting at device virtual address `va`.
    fn read(&self, va: u64, out: &mut [u8]) -> Result<(), CaptureError>;
}

/// Everything needed to capture one dispatch, gathered from the AQL packet and
/// the shim's bookkeeping.
#[derive(Debug, Clone)]
pub struct DispatchInfo {
    pub symbol_name: String,
    pub kernel_object: u64,
    pub code_object: Option<BlobId>,
    pub geometry: Geometry,
    pub dispatch_packet: Option<DispatchPacketTemplate>,
    /// Host copy of the kernarg segment bytes.
    pub kernarg: Vec<u8>,
    pub kernarg_va: u64,
}

impl DispatchInfo {
    pub fn signature(&self) -> KernelSignature {
        KernelSignature {
            symbol_name: self.symbol_name.clone(),
            kernarg_size: self.geometry.kernarg_size,
            grid_size: self.geometry.grid_size,
            workgroup_size: self.geometry.workgroup_size,
        }
    }
}

/// Capture knobs.
#[derive(Debug, Clone)]
pub struct CapturePolicy {
    pub mode: CaptureMode,
    pub read_set_strategy: ReadSetStrategy,
    /// Cap on captured invocations per unique signature (None = unlimited).
    pub invocation_cap: Option<u32>,
    pub page_size: u32,
    /// Flight-recorder option: scan each dispatch's outputs for non-finite f32
    /// values (NaN/Inf) and annotate the record if found.
    pub detect_nonfinite: bool,
}

impl Default for CapturePolicy {
    fn default() -> Self {
        CapturePolicy {
            mode: CaptureMode::PerKernelIsolated,
            read_set_strategy: ReadSetStrategy::KernargPointerScan,
            invocation_cap: Some(2),
            page_size: cas_store::DEFAULT_PAGE_SIZE,
            detect_nonfinite: false,
        }
    }
}

/// Scan a byte buffer interpreted as little-endian f32 for NaN/Inf, returning the
/// count of non-finite lanes. Used by the flight-recorder failure detector.
pub fn count_nonfinite_f32(bytes: &[u8]) -> u64 {
    let mut n = 0u64;
    let mut off = 0;
    while off + 4 <= bytes.len() {
        let v = f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        if !v.is_finite() {
            n += 1;
        }
        off += 4;
    }
    n
}

/// A capture in flight: the read-set has been snapshotted and the dispatch is
/// (about to be) running. Call [`Recorder::complete`] after the kernel finishes
/// to snapshot the write-set and finalize the record.
pub struct PendingCapture {
    record: KernelRecord,
    /// (va, size) of each candidate buffer, parallel to `pre_pages`.
    candidates: Vec<(u64, u64)>,
    /// Page hashes of each candidate captured *before* the dispatch.
    pre_pages: Vec<Vec<BlobId>>,
    signature: KernelSignature,
}

/// Drives capture across the lifetime of a recording session.
pub struct Recorder<D: DeviceMemory> {
    writer: CapsuleWriter,
    mem: D,
    policy: CapturePolicy,
    registry: AllocRegistry,
    counts: HashMap<KernelSignature, u32>,
    next_index: u64,
    dispatches_seen: u64,
}

impl<D: DeviceMemory> Recorder<D> {
    pub fn new(writer: CapsuleWriter, mem: D, policy: CapturePolicy) -> Self {
        Recorder {
            writer,
            mem,
            policy,
            registry: AllocRegistry::default(),
            counts: HashMap::new(),
            next_index: 0,
            dispatches_seen: 0,
        }
    }

    pub fn registry_mut(&mut self) -> &mut AllocRegistry {
        &mut self.registry
    }

    pub fn on_alloc(&mut self, base: u64, size: u64, kind: PoolKind) {
        self.registry.insert(AllocInfo { base, size, kind });
    }

    pub fn on_free(&mut self, base: u64) {
        self.registry.remove(base);
    }

    pub fn policy(&self) -> &CapturePolicy {
        &self.policy
    }

    pub fn dispatches_seen(&self) -> u64 {
        self.dispatches_seen
    }

    /// Borrow the device-memory backend (used by the shim to wait on signals).
    pub fn device(&self) -> &D {
        &self.mem
    }

    /// Store an arbitrary blob (e.g. a code object) in the capsule's CAS.
    pub fn store_blob(&self, data: &[u8]) -> Result<BlobId, CaptureError> {
        Ok(self.writer.store().put(data)?.id)
    }

    /// Find the live allocation that contains `va`, if any.
    pub fn find_alloc(&self, va: u64) -> Option<AllocInfo> {
        self.registry.find(va)
    }

    /// Decide which allocations form the read-set for this dispatch.
    fn read_set_allocs(&self, info: &DispatchInfo) -> Vec<AllocInfo> {
        match self.policy.read_set_strategy {
            ReadSetStrategy::AllLive => self.registry.iter().copied().collect(),
            ReadSetStrategy::KernargPointerScan => {
                let scanned = registry::scan_kernarg_pointers(&info.kernarg, &self.registry);
                if scanned.is_empty() {
                    // Fall back to all-live so we never silently capture nothing.
                    self.registry.iter().copied().collect()
                } else {
                    scanned
                }
            }
        }
    }

    /// Snapshot the read-set and start a capture. Returns `None` if the capture
    /// policy declined this dispatch (e.g. per-signature cap reached).
    pub fn begin(&mut self, info: &DispatchInfo) -> Result<Option<PendingCapture>, CaptureError> {
        self.dispatches_seen += 1;
        let signature = info.signature();

        if let Some(cap) = self.policy.invocation_cap {
            let seen = self.counts.get(&signature).copied().unwrap_or(0);
            if seen >= cap {
                return Ok(None);
            }
        }

        let kernarg_id = self.writer.store().put(&info.kernarg)?.id;

        let allocs = self.read_set_allocs(info);
        let mut read_set = Vec::with_capacity(allocs.len());
        let mut candidates = Vec::with_capacity(allocs.len());
        let mut pre_pages = Vec::with_capacity(allocs.len());

        for a in &allocs {
            let mut buf = vec![0u8; a.size as usize];
            self.mem.read(a.base, &mut buf)?;
            let chunked = self.writer.store().put_buffer(&buf, self.policy.page_size)?;
            pre_pages.push(chunked.pages.clone());
            candidates.push((a.base, a.size));
            read_set.push(BufferSnapshot {
                va: a.base,
                size: a.size,
                role: BufferRole::Read,
                data: chunked,
            });
        }

        let record = KernelRecord {
            index: 0, // assigned at completion
            symbol_name: info.symbol_name.clone(),
            code_object: info.code_object,
            kernel_object: info.kernel_object,
            geometry: info.geometry.clone(),
            dispatch_packet: info.dispatch_packet.clone(),
            kernarg: kernarg_id,
            read_set,
            write_set: Vec::new(),
            signature: signature.clone(),
            failure: None,
        };

        Ok(Some(PendingCapture {
            record,
            candidates,
            pre_pages,
            signature,
        }))
    }

    /// Snapshot the write-set (post-dispatch), diff against the pre-snapshot, and
    /// finalize the record. `failure` optionally annotates a detected fault.
    pub fn complete(
        &mut self,
        mut pending: PendingCapture,
        failure: Option<String>,
    ) -> Result<u64, CaptureError> {
        let mut write_set = Vec::new();
        let mut nonfinite = 0u64;
        for (i, (va, size)) in pending.candidates.iter().enumerate() {
            let mut buf = vec![0u8; *size as usize];
            self.mem.read(*va, &mut buf)?;
            let chunked = self.writer.store().put_buffer(&buf, self.policy.page_size)?;
            if chunked.pages != pending.pre_pages[i] {
                // This buffer was written by the kernel: it is golden output.
                if self.policy.detect_nonfinite {
                    nonfinite += count_nonfinite_f32(&buf);
                }
                write_set.push(BufferSnapshot {
                    va: *va,
                    size: *size,
                    role: BufferRole::Write,
                    data: chunked,
                });
            }
        }

        let index = self.next_index;
        self.next_index += 1;
        pending.record.index = index;
        pending.record.write_set = write_set;
        // Caller-supplied failure takes precedence; otherwise flag non-finite output.
        pending.record.failure = failure.or_else(|| {
            (nonfinite > 0).then(|| format!("{nonfinite} non-finite f32 lane(s) in output"))
        });

        self.writer.push_record(pending.record);
        *self.counts.entry(pending.signature).or_insert(0) += 1;
        Ok(index)
    }

    /// Convenience wrapper: snapshot read-set, run the dispatch via `run`, then
    /// snapshot the write-set. `run` is responsible for submitting the packet and
    /// waiting for completion.
    pub fn capture<F>(&mut self, info: &DispatchInfo, run: F) -> Result<Option<u64>, CaptureError>
    where
        F: FnOnce() -> Option<String>,
    {
        match self.begin(info)? {
            None => {
                // Policy declined; still run the workload.
                let _ = run();
                Ok(None)
            }
            Some(pending) => {
                let failure = run();
                let idx = self.complete(pending, failure)?;
                Ok(Some(idx))
            }
        }
    }

    /// Finalize the capsule, writing the manifest and records to disk.
    pub fn finish(mut self) -> Result<std::path::PathBuf, CaptureError> {
        self.writer.manifest_mut().stats.dispatches_seen = self.dispatches_seen;
        Ok(self.writer.finish()?)
    }
}

#[cfg(test)]
mod tests;
