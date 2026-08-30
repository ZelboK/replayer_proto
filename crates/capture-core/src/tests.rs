use super::*;
use capsule_format::{
    AgentInfo, CaptureConfig, CapsuleReader, CapsuleWriter, Geometry, Manifest, RuntimeInfo,
};
use cas_store::Codec;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// In-memory stand-in for device memory. Reads locate the allocation whose base
/// equals `va` (the recorder always reads whole allocations from their base).
#[derive(Clone, Default)]
struct FakeMem {
    inner: Rc<RefCell<HashMap<u64, Vec<u8>>>>,
}

impl FakeMem {
    fn set(&self, base: u64, data: Vec<u8>) {
        self.inner.borrow_mut().insert(base, data);
    }
    fn write_region(&self, base: u64, data: &[u8]) {
        let mut m = self.inner.borrow_mut();
        let buf = m.get_mut(&base).expect("region");
        buf[..data.len()].copy_from_slice(data);
    }
}

impl DeviceMemory for FakeMem {
    fn read(&self, va: u64, out: &mut [u8]) -> Result<(), CaptureError> {
        let m = self.inner.borrow();
        let buf = m
            .get(&va)
            .ok_or_else(|| CaptureError::Device(format!("no region at {va:#x}")))?;
        out.copy_from_slice(&buf[..out.len()]);
        Ok(())
    }
}

fn tempdir(tag: &str) -> std::path::PathBuf {
    use std::time::{SystemTime, UNIX_EPOCH};
    let n = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let p = std::env::temp_dir().join(format!("capcore-{tag}-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn make_recorder(dir: &std::path::Path, policy: CapturePolicy) -> Recorder<FakeMem> {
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
    Recorder::new(writer, FakeMem::default(), policy)
}

fn kernarg_with(ptrs: &[u64]) -> Vec<u8> {
    let mut k = Vec::new();
    for p in ptrs {
        k.extend_from_slice(&p.to_le_bytes());
    }
    k
}

#[test]
fn captures_read_and_write_sets() {
    let dir = tempdir("rw");
    let policy = CapturePolicy {
        read_set_strategy: ReadSetStrategy::KernargPointerScan,
        invocation_cap: None,
        page_size: 4096,
        ..Default::default()
    };
    let mut rec = make_recorder(&dir, policy);

    const W: u64 = 0x1000; // weights (read-only)
    const O: u64 = 0x8000; // output (written)
    let weights = vec![0xABu8; 16 * 1024];
    let output = vec![0u8; 8 * 1024];

    // Bind both into the fake memory and the registry.
    rec.mem.set(W, weights.clone());
    rec.mem.set(O, output.clone());
    rec.on_alloc(W, weights.len() as u64, PoolKind::DeviceGlobal);
    rec.on_alloc(O, output.len() as u64, PoolKind::DeviceGlobal);
    let mem = rec.mem.clone();

    let kernarg = kernarg_with(&[W, O]);
    let info = DispatchInfo {
        symbol_name: "matmul".into(),
        kernel_object: 0xdead,
        code_object: None,
        geometry: Geometry {
            grid_size: [256, 1, 1],
            workgroup_size: [64, 1, 1],
            group_segment_size: 0,
            private_segment_size: 0,
            kernarg_size: kernarg.len() as u32,
        },
        dispatch_packet: None,
        kernarg,
        kernarg_va: 0x9000,
    };

    let idx = rec
        .capture(&info, || {
            // Simulate the kernel writing to the output buffer.
            mem.write_region(O, &[0x5Au8; 8 * 1024]);
            None
        })
        .unwrap();
    assert_eq!(idx, Some(0));

    let capsule_dir = rec.finish().unwrap();
    let reader = CapsuleReader::open(&capsule_dir).unwrap();
    assert_eq!(reader.records().len(), 1);
    let r = &reader.records()[0];

    // Both buffers are inputs; only the output is in the write-set.
    assert_eq!(r.read_set.len(), 2);
    assert_eq!(r.write_set.len(), 1);
    assert_eq!(r.write_set[0].va, O);

    // Golden output matches what the "kernel" produced.
    let golden = reader.read_snapshot(&r.write_set[0]).unwrap();
    assert_eq!(golden, vec![0x5Au8; 8 * 1024]);

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn flight_recorder_flags_nonfinite_output() {
    let dir = tempdir("nan");
    let policy = CapturePolicy {
        read_set_strategy: ReadSetStrategy::KernargPointerScan,
        invocation_cap: None,
        page_size: 4096,
        detect_nonfinite: true,
        ..Default::default()
    };
    let mut rec = make_recorder(&dir, policy);

    const IN: u64 = 0x1000;
    const OUT: u64 = 0x8000;
    rec.mem.set(IN, vec![0u8; 4096]);
    rec.mem.set(OUT, vec![0u8; 4096]);
    rec.on_alloc(IN, 4096, PoolKind::DeviceGlobal);
    rec.on_alloc(OUT, 4096, PoolKind::DeviceGlobal);
    let mem = rec.mem.clone();

    let kernarg = kernarg_with(&[IN, OUT]);
    let info = DispatchInfo {
        symbol_name: "boom".into(),
        kernel_object: 1,
        code_object: None,
        geometry: Geometry {
            grid_size: [1024, 1, 1],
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
        // Write f32 NaN bit-pattern across the output.
        let nan = f32::NAN.to_le_bytes();
        let mut block = Vec::with_capacity(4096);
        for _ in 0..1024 {
            block.extend_from_slice(&nan);
        }
        mem.write_region(OUT, &block);
        None
    })
    .unwrap();

    let capsule_dir = rec.finish().unwrap();
    let reader = CapsuleReader::open(&capsule_dir).unwrap();
    let r = &reader.records()[0];
    assert!(r.failure.is_some(), "expected non-finite failure annotation");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn invocation_cap_limits_capture() {
    let dir = tempdir("cap");
    let policy = CapturePolicy {
        read_set_strategy: ReadSetStrategy::AllLive,
        invocation_cap: Some(2),
        page_size: 4096,
        ..Default::default()
    };
    let mut rec = make_recorder(&dir, policy);
    const A: u64 = 0x2000;
    rec.mem.set(A, vec![1u8; 4096]);
    rec.on_alloc(A, 4096, PoolKind::DeviceGlobal);

    let kernarg = kernarg_with(&[A]);
    let info = DispatchInfo {
        symbol_name: "k".into(),
        kernel_object: 1,
        code_object: None,
        geometry: Geometry {
            grid_size: [1, 1, 1],
            workgroup_size: [1, 1, 1],
            group_segment_size: 0,
            private_segment_size: 0,
            kernarg_size: kernarg.len() as u32,
        },
        dispatch_packet: None,
        kernarg,
        kernarg_va: 0,
    };

    let mut captured = 0;
    for _ in 0..5 {
        if rec.capture(&info, || None).unwrap().is_some() {
            captured += 1;
        }
    }
    assert_eq!(captured, 2);
    assert_eq!(rec.dispatches_seen(), 5);

    let capsule_dir = rec.finish().unwrap();
    let reader = CapsuleReader::open(&capsule_dir).unwrap();
    assert_eq!(reader.records().len(), 2);
    assert_eq!(reader.manifest().stats.dispatches_seen, 5);
    std::fs::remove_dir_all(&dir).ok();
}
