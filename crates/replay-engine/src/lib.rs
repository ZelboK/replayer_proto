//! Replay engine.
//!
//! Loads a capsule and, for each captured dispatch, reconstructs the input
//! state, patches kernarg pointers to the freshly-allocated addresses, runs the
//! kernel, and diffs the result against the captured golden output.
//!
//! Execution is abstracted behind [`ReplayExecutor`] so the reconstruct/patch/
//! verify logic is testable on any host. The real HSA-backed executor lives in
//! the [`hsa`] module behind the `hsa-exec` feature.

use std::collections::BTreeMap;

use capsule_format::{CapsuleReader, DispatchPacketTemplate, Geometry, KernelRecord, Manifest};

#[cfg(feature = "hsa-exec")]
pub mod hsa;

#[derive(Debug, thiserror::Error)]
pub enum ReplayError {
    #[error("format error: {0}")]
    Format(#[from] capsule_format::FormatError),
    #[error("cas error: {0}")]
    Cas(#[from] cas_store::CasError),
    #[error("executor error: {0}")]
    Executor(String),
    #[error("record {0} has no code object captured; cannot replay")]
    MissingCodeObject(u64),
}

/// A backend capable of running a single reconstructed dispatch.
pub trait ReplayExecutor {
    /// Reset any per-dispatch state (buffers, executables).
    fn reset(&mut self) -> Result<(), ReplayError>;

    /// Drop only loaded code objects, preserving the queue and replay
    /// allocations. Multi-pass profiling replaces one kernel variant at a
    /// time and must not reconstruct captured memory for every pass.
    fn reset_executable(&mut self) -> Result<(), ReplayError>;

    /// Allocate `size` bytes for the buffer originally at `original_va`.
    /// Returns the actual VA (may differ; the engine remaps pointers).
    fn alloc(&mut self, original_va: u64, size: u64) -> Result<u64, ReplayError>;

    fn write(&mut self, va: u64, data: &[u8]) -> Result<(), ReplayError>;
    fn read(&mut self, va: u64, size: u64) -> Result<Vec<u8>, ReplayError>;

    /// Load a code object and resolve `symbol` to its kernel object handle.
    fn load_kernel(
        &mut self,
        code_object: Option<&[u8]>,
        symbol: &str,
        kernel_object_hint: u64,
    ) -> Result<u64, ReplayError>;

    /// Submit the dispatch with the (already pointer-patched) kernarg and wait.
    fn dispatch(
        &mut self,
        kernel_object: u64,
        geometry: &Geometry,
        packet: Option<&DispatchPacketTemplate>,
        kernarg: &[u8],
    ) -> Result<(), ReplayError>;
}

/// Per-buffer verification result.
#[derive(Debug, Clone)]
pub struct BufferDiff {
    pub va: u64,
    pub size: u64,
    pub mismatched_bytes: u64,
    pub ok: bool,
}

/// Verification result for one replayed dispatch.
#[derive(Debug, Clone)]
pub struct VerifyReport {
    pub index: u64,
    pub symbol: String,
    pub buffers: Vec<BufferDiff>,
    pub ok: bool,
}

impl VerifyReport {
    pub fn total_mismatched_bytes(&self) -> u64 {
        self.buffers.iter().map(|b| b.mismatched_bytes).sum()
    }
}

pub struct ReplayEngine {
    reader: CapsuleReader,
}

/// A captured dispatch prepared once for repeated, bit-exact replay.
/// Allocation addresses and the patched kernarg remain stable across passes;
/// captured input bytes are restored before every dispatch.
pub struct PreparedReplay {
    pub index: u64,
    pub symbol: String,
    pub kernel_object_hint: u64,
    pub geometry: Geometry,
    pub dispatch_packet: Option<DispatchPacketTemplate>,
    pub kernarg: Vec<u8>,
    pub code_object: Option<Vec<u8>>,
    kernel_object: u64,
    remap: BTreeMap<u64, (u64, u64)>,
    inputs: Vec<(u64, Vec<u8>)>,
    write_only: Vec<(u64, u64)>,
    golden: Vec<(u64, u64, Vec<u8>)>,
}

impl PreparedReplay {
    /// Original allocation base to stable replay allocation `(base, size)`.
    /// Profiling integrations use this map when binding tool-owned buffers.
    pub fn allocation_map(&self) -> &BTreeMap<u64, (u64, u64)> {
        &self.remap
    }
}

impl ReplayEngine {
    pub fn open(dir: impl AsRef<std::path::Path>) -> Result<Self, ReplayError> {
        Ok(ReplayEngine {
            reader: CapsuleReader::open(dir)?,
        })
    }

    pub fn manifest(&self) -> &Manifest {
        self.reader.manifest()
    }

    pub fn records(&self) -> &[KernelRecord] {
        self.reader.records()
    }

    /// Reconstruct input state, run the kernel, and diff against golden output.
    pub fn replay_record<E: ReplayExecutor>(
        &self,
        exec: &mut E,
        rec: &KernelRecord,
    ) -> Result<VerifyReport, ReplayError> {
        exec.reset()?;

        // 1) Allocate every read-set buffer and write its captured input state.
        //    Build old_va -> (new_base, size) so we can remap kernarg pointers.
        let mut remap: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        for snap in &rec.read_set {
            let new_base = exec.alloc(snap.va, snap.size)?;
            let bytes = self.reader.read_snapshot(snap)?;
            exec.write(new_base, &bytes)?;
            remap.insert(snap.va, (new_base, snap.size));
        }
        // Any write-only buffers not present as inputs still need backing memory.
        for snap in &rec.write_set {
            if !remap.contains_key(&snap.va) {
                let new_base = exec.alloc(snap.va, snap.size)?;
                remap.insert(snap.va, (new_base, snap.size));
            }
        }

        // 2) Load the kernel.
        let code_object = match &rec.code_object {
            Some(id) => Some(self.reader.store().get(id)?),
            None => None,
        };
        let kernel_object = exec.load_kernel(
            code_object.as_deref(),
            &rec.symbol_name,
            rec.kernel_object,
        )?;

        // 3) Patch kernarg pointers (interior pointers handled via interval map).
        let kernarg_bytes = self.reader.store().get(&rec.kernarg)?;
        let patched = patch_kernarg(&kernarg_bytes, &remap);

        // 4) Dispatch.
        exec.dispatch(
            kernel_object,
            &rec.geometry,
            rec.dispatch_packet.as_ref(),
            &patched,
        )?;

        // 5) Verify against golden write-set.
        let mut buffers = Vec::with_capacity(rec.write_set.len());
        let mut all_ok = true;
        for snap in &rec.write_set {
            let (new_base, _) = remap[&snap.va];
            let got = exec.read(new_base, snap.size)?;
            let golden = self.reader.read_snapshot(snap)?;
            let mismatched = count_mismatch(&got, &golden);
            let ok = mismatched == 0;
            all_ok &= ok;
            buffers.push(BufferDiff {
                va: snap.va,
                size: snap.size,
                mismatched_bytes: mismatched,
                ok,
            });
        }

        Ok(VerifyReport {
            index: rec.index,
            symbol: rec.symbol_name.clone(),
            buffers,
            ok: all_ok,
        })
    }

    /// Allocate a captured dispatch and patch its kernarg once. The returned
    /// state is reusable with any number of instrumented code-object variants.
    pub fn prepare_record<E: ReplayExecutor>(
        &self,
        exec: &mut E,
        rec: &KernelRecord,
    ) -> Result<PreparedReplay, ReplayError> {
        exec.reset()?;

        let mut remap: BTreeMap<u64, (u64, u64)> = BTreeMap::new();
        let mut inputs = Vec::with_capacity(rec.read_set.len());
        for snap in &rec.read_set {
            let new_base = exec.alloc(snap.va, snap.size)?;
            let bytes = self.reader.read_snapshot(snap)?;
            exec.write(new_base, &bytes)?;
            remap.insert(snap.va, (new_base, snap.size));
            inputs.push((new_base, bytes));
        }

        let mut write_only = Vec::new();
        for snap in &rec.write_set {
            if !remap.contains_key(&snap.va) {
                let new_base = exec.alloc(snap.va, snap.size)?;
                remap.insert(snap.va, (new_base, snap.size));
                write_only.push((new_base, snap.size));
            }
        }

        let code_object = match &rec.code_object {
            Some(id) => Some(self.reader.store().get(id)?),
            None => None,
        };
        let kernarg_bytes = self.reader.store().get(&rec.kernarg)?;
        let kernarg = patch_kernarg(&kernarg_bytes, &remap);

        let mut golden = Vec::with_capacity(rec.write_set.len());
        for snap in &rec.write_set {
            let (new_base, _) = remap[&snap.va];
            golden.push((snap.va, new_base, self.reader.read_snapshot(snap)?));
        }

        let kernel_object = exec.load_kernel(
            code_object.as_deref(),
            &rec.symbol_name,
            rec.kernel_object,
        )?;

        Ok(PreparedReplay {
            index: rec.index,
            symbol: rec.symbol_name.clone(),
            kernel_object_hint: rec.kernel_object,
            geometry: rec.geometry.clone(),
            dispatch_packet: rec.dispatch_packet.clone(),
            kernarg,
            code_object,
            kernel_object,
            remap,
            inputs,
            write_only,
            golden,
        })
    }

    /// Restore the captured state, replace only the executable, dispatch one
    /// variant, and verify it bit-for-bit against the captured golden output.
    pub fn replay_prepared<E: ReplayExecutor>(
        &self,
        exec: &mut E,
        prepared: &PreparedReplay,
        code_object_override: Option<&[u8]>,
    ) -> Result<VerifyReport, ReplayError> {
        for (va, bytes) in &prepared.inputs {
            exec.write(*va, bytes)?;
        }
        for (va, size) in &prepared.write_only {
            exec.write(*va, &vec![0u8; *size as usize])?;
        }

        let kernel_object = if let Some(code) = code_object_override {
            exec.reset_executable()?;
            exec.load_kernel(
                Some(code),
                &prepared.symbol,
                prepared.kernel_object_hint,
            )?
        } else {
            prepared.kernel_object
        };
        exec.dispatch(
            kernel_object,
            &prepared.geometry,
            prepared.dispatch_packet.as_ref(),
            &prepared.kernarg,
        )?;

        let mut buffers = Vec::with_capacity(prepared.golden.len());
        let mut all_ok = true;
        for (original_va, replay_va, golden) in &prepared.golden {
            let got = exec.read(*replay_va, golden.len() as u64)?;
            let mismatched = count_mismatch(&got, golden);
            let ok = mismatched == 0;
            all_ok &= ok;
            buffers.push(BufferDiff {
                va: *original_va,
                size: golden.len() as u64,
                mismatched_bytes: mismatched,
                ok,
            });
        }

        Ok(VerifyReport {
            index: prepared.index,
            symbol: prepared.symbol.clone(),
            buffers,
            ok: all_ok,
        })
    }

    pub fn replay_all<E: ReplayExecutor>(
        &self,
        exec: &mut E,
    ) -> Result<Vec<VerifyReport>, ReplayError> {
        // Clone records to avoid borrowing `self` while passing `exec`.
        let records = self.reader.records().to_vec();
        let mut out = Vec::with_capacity(records.len());
        for rec in &records {
            out.push(self.replay_record(exec, rec)?);
        }
        Ok(out)
    }
}

/// Outcome of deciding which kernel in a loaded module a dispatch refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KernelResolution {
    /// Resolved unambiguously by symbol name.
    ByName(u64),
    /// The module exposes exactly one kernel, so it is safe to use even without
    /// a name match.
    SingleKernel(u64),
    /// The name did not match and the module has multiple kernels: we cannot
    /// safely guess which one the dispatch meant.
    Ambiguous,
    /// The module exposes no kernels at all.
    NotFound,
}

/// Decide which kernel object to dispatch given the by-name lookup result and the
/// full list of `(symbol_name, kernel_object)` kernels the loaded module exposes.
pub fn resolve_kernel_object(
    by_name: Option<u64>,
    module_kernels: &[(String, u64)],
) -> KernelResolution {
    if let Some(ko) = by_name {
        return KernelResolution::ByName(ko);
    }
    // No name match. Picking an arbitrary kernel here would silently dispatch the
    // wrong kernel for multi-kernel modules (e.g. HIP), faulting the GPU, so we
    // only fall back when the module exposes exactly one kernel.
    match module_kernels {
        [] => KernelResolution::NotFound,
        [(_, ko)] => KernelResolution::SingleKernel(*ko),
        _ => KernelResolution::Ambiguous,
    }
}

/// Rewrite 8-byte pointer-sized words in the kernarg that fall within a captured
/// buffer's address range, mapping them to the corresponding replay address
/// (preserving interior offsets).
fn patch_kernarg(kernarg: &[u8], remap: &BTreeMap<u64, (u64, u64)>) -> Vec<u8> {
    let mut out = kernarg.to_vec();
    let mut off = 0usize;
    while off + 8 <= out.len() {
        let val = u64::from_le_bytes(out[off..off + 8].try_into().unwrap());
        if let Some((&old_base, &(new_base, size))) = remap.range(..=val).next_back() {
            if val >= old_base && val < old_base.saturating_add(size) {
                let new_val = new_base + (val - old_base);
                out[off..off + 8].copy_from_slice(&new_val.to_le_bytes());
            }
        }
        off += 8;
    }
    out
}

fn count_mismatch(a: &[u8], b: &[u8]) -> u64 {
    if a.len() != b.len() {
        return a.len().abs_diff(b.len()) as u64
            + a.iter()
                .zip(b.iter())
                .filter(|(x, y)| x != y)
                .count() as u64;
    }
    a.iter().zip(b.iter()).filter(|(x, y)| x != y).count() as u64
}

#[cfg(test)]
mod tests;
