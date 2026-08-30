//! Produce a small synthetic capsule on disk (no GPU required) for exercising the
//! `detr inspect` / `detr verify` CLI paths.
//!
//! Usage: `cargo run -p capture-core --example synth_capsule -- <out_dir>`

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use capsule_format::{
    AgentInfo, CaptureConfig, CaptureMode, CapsuleWriter, Geometry, Manifest, ReadSetStrategy,
    RuntimeInfo,
};
use capture_core::{CaptureError, CapturePolicy, DeviceMemory, DispatchInfo, PoolKind, Recorder};
use cas_store::Codec;

#[derive(Clone, Default)]
struct FakeMem {
    inner: Rc<RefCell<HashMap<u64, Vec<u8>>>>,
}
impl FakeMem {
    fn set(&self, base: u64, data: Vec<u8>) {
        self.inner.borrow_mut().insert(base, data);
    }
}
impl DeviceMemory for FakeMem {
    fn read(&self, va: u64, out: &mut [u8]) -> Result<(), CaptureError> {
        let m = self.inner.borrow();
        let b = m
            .get(&va)
            .ok_or_else(|| CaptureError::Device(format!("no region {va:#x}")))?;
        out.copy_from_slice(&b[..out.len()]);
        Ok(())
    }
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "./synth-capsule".to_string());

    let policy = CapturePolicy {
        mode: CaptureMode::PerKernelIsolated,
        read_set_strategy: ReadSetStrategy::KernargPointerScan,
        invocation_cap: Some(2),
        page_size: 4096,
        detect_nonfinite: true,
    };
    let manifest = Manifest::new(
        AgentInfo {
            name: "synthetic".into(),
            isa: "gfx942".into(),
            agent_handle: 1,
        },
        RuntimeInfo {
            hsa_version: "synthetic".into(),
            rocm_path: "/opt/rocm".into(),
        },
        CaptureConfig {
            mode: policy.mode,
            read_set_strategy: policy.read_set_strategy,
            page_size: policy.page_size,
            codec: "zstd:3".into(),
            invocation_cap: policy.invocation_cap,
            kernel_filter: None,
        },
    );
    let writer = CapsuleWriter::create(&out, manifest, Codec::Zstd(3)).unwrap();
    let dev = FakeMem::default();

    const W: u64 = 0x1000;
    const O: u64 = 0x8000;
    let mut weights = vec![0u8; 64 * 1024];
    for (i, b) in weights.iter_mut().enumerate() {
        *b = (i % 256) as u8;
    }
    dev.set(W, weights);
    dev.set(O, vec![0u8; 64 * 1024]);

    let mut rec = Recorder::new(writer, dev.clone(), policy);
    rec.on_alloc(W, 64 * 1024, PoolKind::DeviceGlobal);
    rec.on_alloc(O, 64 * 1024, PoolKind::DeviceGlobal);

    let mut kernarg = Vec::new();
    kernarg.extend_from_slice(&W.to_le_bytes());
    kernarg.extend_from_slice(&O.to_le_bytes());
    let info = DispatchInfo {
        symbol_name: "synthetic_kernel".into(),
        kernel_object: 0xABCD,
        code_object: None,
        geometry: Geometry {
            grid_size: [65536, 1, 1],
            workgroup_size: [256, 1, 1],
            group_segment_size: 0,
            private_segment_size: 0,
            kernarg_size: kernarg.len() as u32,
        },
        dispatch_packet: None,
        kernarg,
        kernarg_va: 0,
    };

    // Capture a few invocations (policy caps to 2).
    for it in 0..3u8 {
        let d = dev.clone();
        rec.capture(&info, || {
            let w = d.inner.borrow().get(&W).unwrap().clone();
            let mut m = d.inner.borrow_mut();
            let o = m.get_mut(&O).unwrap();
            for i in 0..o.len() {
                o[i] = w[i].wrapping_add(it);
            }
            None
        })
        .unwrap();
    }

    let dir = rec.finish().unwrap();
    println!("wrote synthetic capsule to {}", dir.display());
}
