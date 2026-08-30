use super::*;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use capsule_format::{
    AgentInfo, CaptureConfig, CaptureMode, CapsuleWriter, Manifest, ReadSetStrategy, RuntimeInfo,
};
use cas_store::Codec;
use capture_core::{CaptureError, CapturePolicy, DeviceMemory, DispatchInfo, PoolKind, Recorder};

/// Fake device memory used to build a capsule for the test.
#[derive(Clone, Default)]
struct FakeDev {
    inner: Rc<RefCell<HashMap<u64, Vec<u8>>>>,
}
impl FakeDev {
    fn set(&self, base: u64, data: Vec<u8>) {
        self.inner.borrow_mut().insert(base, data);
    }
    fn xor_region(&self, base: u64, key: u8) {
        let mut m = self.inner.borrow_mut();
        let b = m.get_mut(&base).unwrap();
        for x in b.iter_mut() {
            *x ^= key;
        }
    }
}
impl DeviceMemory for FakeDev {
    fn read(&self, va: u64, out: &mut [u8]) -> Result<(), CaptureError> {
        let m = self.inner.borrow();
        let b = m
            .get(&va)
            .ok_or_else(|| CaptureError::Device(format!("no region {va:#x}")))?;
        out.copy_from_slice(&b[..out.len()]);
        Ok(())
    }
}

/// Transform applied by the mock kernel during replay.
#[derive(Clone, Copy)]
enum Transform {
    /// output = input ^ key  (matches what the capture-side fake did)
    Xor(u8),
}

/// Host executor that "runs" a kernel as a fixed transform over kernarg buffers.
struct MockExecutor {
    next_va: u64,
    mem: HashMap<u64, Vec<u8>>,
    transform: Transform,
}
impl MockExecutor {
    fn new(transform: Transform) -> Self {
        MockExecutor {
            next_va: 0x7f00_0000_0000,
            mem: HashMap::new(),
            transform,
        }
    }
}
impl ReplayExecutor for MockExecutor {
    fn reset(&mut self) -> Result<(), ReplayError> {
        self.mem.clear();
        Ok(())
    }
    fn reset_executable(&mut self) -> Result<(), ReplayError> {
        Ok(())
    }
    fn alloc(&mut self, _original_va: u64, size: u64) -> Result<u64, ReplayError> {
        let va = self.next_va;
        // Page-align the bump allocator and leave a gap.
        self.next_va += (size + 0xfff) & !0xfff;
        self.next_va += 0x1000;
        self.mem.insert(va, vec![0u8; size as usize]);
        Ok(va)
    }
    fn write(&mut self, va: u64, data: &[u8]) -> Result<(), ReplayError> {
        let b = self
            .mem
            .get_mut(&va)
            .ok_or_else(|| ReplayError::Executor(format!("no buf {va:#x}")))?;
        b[..data.len()].copy_from_slice(data);
        Ok(())
    }
    fn read(&mut self, va: u64, size: u64) -> Result<Vec<u8>, ReplayError> {
        let b = self
            .mem
            .get(&va)
            .ok_or_else(|| ReplayError::Executor(format!("no buf {va:#x}")))?;
        Ok(b[..size as usize].to_vec())
    }
    fn load_kernel(
        &mut self,
        _code_object: Option<&[u8]>,
        _symbol: &str,
        kernel_object_hint: u64,
    ) -> Result<u64, ReplayError> {
        Ok(kernel_object_hint)
    }
    fn dispatch(
        &mut self,
        _kernel_object: u64,
        _geometry: &Geometry,
        _packet: Option<&capsule_format::DispatchPacketTemplate>,
        kernarg: &[u8],
    ) -> Result<(), ReplayError> {
        // Kernarg layout (from the test): [input_ptr u64][output_ptr u64].
        let in_ptr = u64::from_le_bytes(kernarg[0..8].try_into().unwrap());
        let out_ptr = u64::from_le_bytes(kernarg[8..16].try_into().unwrap());
        let input = self.mem.get(&in_ptr).cloned().unwrap();
        let out = self
            .mem
            .get_mut(&out_ptr)
            .ok_or_else(|| ReplayError::Executor("no out".into()))?;
        match self.transform {
            Transform::Xor(key) => {
                for i in 0..out.len() {
                    out[i] = input[i] ^ key;
                }
            }
        }
        Ok(())
    }
}

fn build_capsule(dir: &std::path::Path) {
    let policy = CapturePolicy {
        mode: CaptureMode::PerKernelIsolated,
        read_set_strategy: ReadSetStrategy::KernargPointerScan,
        invocation_cap: None,
        page_size: 4096,
        detect_nonfinite: false,
    };
    let manifest = Manifest::new(
        AgentInfo { name: "fake".into(), isa: "gfx942".into(), agent_handle: 1 },
        RuntimeInfo::default(),
        CaptureConfig {
            mode: policy.mode,
            read_set_strategy: policy.read_set_strategy,
            page_size: policy.page_size,
            codec: "zstd:3".into(),
            invocation_cap: policy.invocation_cap,
            kernel_filter: None,
        },
    );
    let writer = CapsuleWriter::create(dir, manifest, Codec::Zstd(3)).unwrap();
    let dev = FakeDev::default();

    const IN: u64 = 0x1000;
    const OUT: u64 = 0x8000;
    let mut input = vec![0u8; 4096];
    for (i, b) in input.iter_mut().enumerate() {
        *b = (i % 256) as u8;
    }
    dev.set(IN, input);
    dev.set(OUT, vec![0u8; 4096]);

    let mut rec = Recorder::new(writer, dev.clone(), policy);
    rec.on_alloc(IN, 4096, PoolKind::DeviceGlobal);
    rec.on_alloc(OUT, 4096, PoolKind::DeviceGlobal);

    let mut kernarg = Vec::new();
    kernarg.extend_from_slice(&IN.to_le_bytes());
    kernarg.extend_from_slice(&OUT.to_le_bytes());
    let info = DispatchInfo {
        symbol_name: "xor_copy".into(),
        kernel_object: 0x1234,
        code_object: None,
        geometry: Geometry {
            grid_size: [4096, 1, 1],
            workgroup_size: [64, 1, 1],
            group_segment_size: 0,
            private_segment_size: 0,
            kernarg_size: kernarg.len() as u32,
        },
        dispatch_packet: None,
        kernarg,
        kernarg_va: 0,
    };

    rec.capture(&info, || {
        dev.xor_region(OUT, 0); // ensure OUT exists then set to input^0xFF below
        // produce output = input ^ 0xFF
        let input = dev.inner.borrow().get(&IN).unwrap().clone();
        let mut m = dev.inner.borrow_mut();
        let out = m.get_mut(&OUT).unwrap();
        for i in 0..out.len() {
            out[i] = input[i] ^ 0xFF;
        }
        None
    })
    .unwrap();

    rec.finish().unwrap();
}

fn tempdir(tag: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let n = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let p = std::env::temp_dir().join(format!("replay-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

#[test]
fn replay_matches_golden() {
    let dir = tempdir("ok");
    build_capsule(&dir);
    let engine = ReplayEngine::open(&dir).unwrap();
    let mut exec = MockExecutor::new(Transform::Xor(0xFF));
    let reports = engine.replay_all(&mut exec).unwrap();
    assert_eq!(reports.len(), 1);
    assert!(reports[0].ok, "expected bit-exact match: {:?}", reports[0]);
    assert_eq!(reports[0].total_mismatched_bytes(), 0);
    std::fs::remove_dir_all(&dir).ok();
}

/// Reproducer for the wrong-kernel-resolution bug (isolated, no GPU required).
///
/// When the by-name lookup fails (the capture side stored a synthetic name that
/// never matches a real symbol) and the loaded module exposes *multiple* kernels,
/// the resolver must NOT silently pick an arbitrary kernel. Doing so dispatches
/// the wrong kernel and faults the GPU. This asserts the safe behavior; with the
/// original "fall back to the first kernel" logic it fails here instead of on the
/// GPU.
#[test]
fn wrong_kernel_resolution_is_not_silently_guessed() {
    // Mirrors a HIP module: several kernels, none matching the synthetic name.
    let kernels = vec![
        ("__amd_rocclr_fillBufferAligned".to_string(), 0xAAAA_0000u64),
        ("vec_add".to_string(), 0xBBBB_0000u64),
        ("relu".to_string(), 0xCCCC_0000u64),
    ];

    let res = resolve_kernel_object(None, &kernels);
    assert_eq!(
        res,
        KernelResolution::Ambiguous,
        "name lookup failed with multiple kernels present; resolver must report \
         Ambiguous instead of silently picking a kernel (got {res:?})"
    );

    // A genuine name match must still resolve directly.
    assert_eq!(
        resolve_kernel_object(Some(0xBBBB_0000), &kernels),
        KernelResolution::ByName(0xBBBB_0000)
    );

    // A single-kernel module is safe to use even without a name match.
    let one = vec![("only".to_string(), 0xDEAD_0000u64)];
    assert_eq!(
        resolve_kernel_object(None, &one),
        KernelResolution::SingleKernel(0xDEAD_0000)
    );

    // An empty module resolves to NotFound.
    assert_eq!(resolve_kernel_object(None, &[]), KernelResolution::NotFound);
}

#[test]
fn replay_detects_divergence() {
    let dir = tempdir("bad");
    build_capsule(&dir);
    let engine = ReplayEngine::open(&dir).unwrap();
    // Wrong key -> output diverges from golden; verification must catch it.
    let mut exec = MockExecutor::new(Transform::Xor(0x0F));
    let reports = engine.replay_all(&mut exec).unwrap();
    assert!(!reports[0].ok);
    assert!(reports[0].total_mismatched_bytes() > 0);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn prepared_replay_restores_inputs_between_passes() {
    let dir = tempdir("prepared");
    build_capsule(&dir);
    let engine = ReplayEngine::open(&dir).unwrap();
    let rec = engine.records()[0].clone();
    let mut exec = MockExecutor::new(Transform::Xor(0xFF));
    let prepared = engine.prepare_record(&mut exec, &rec).unwrap();

    let first = engine.replay_prepared(&mut exec, &prepared, None).unwrap();
    let second = engine.replay_prepared(&mut exec, &prepared, None).unwrap();

    assert!(first.ok && second.ok);
    assert_eq!(prepared.allocation_map().len(), 2);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn kernarg_pointer_patching_preserves_interior_offsets() {
    let mut remap = BTreeMap::new();
    remap.insert(0x1000, (0x9000, 0x100));
    let mut kernarg = Vec::new();
    kernarg.extend_from_slice(&0x1040u64.to_le_bytes());
    kernarg.extend_from_slice(&0x2000u64.to_le_bytes());
    let patched = patch_kernarg(&kernarg, &remap);
    assert_eq!(u64::from_le_bytes(patched[0..8].try_into().unwrap()), 0x9040);
    assert_eq!(u64::from_le_bytes(patched[8..16].try_into().unwrap()), 0x2000);
}
