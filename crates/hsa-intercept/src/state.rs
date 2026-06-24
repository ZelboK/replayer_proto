//! Global shim state: the active recorder plus a little bookkeeping.

use std::collections::HashMap;
use std::path::Path;

use capsule_format::{
    AgentInfo, CaptureConfig, CaptureMode, CapsuleWriter, Manifest, ReadSetStrategy, RuntimeInfo,
};
use capture_core::{CapturePolicy, Recorder};
use cas_store::Codec;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;

use crate::device::HsaDeviceMemory;
use capsule_format::BlobId;

pub struct ShimState {
    pub recorder: Option<Recorder<HsaDeviceMemory>>,
    /// Most-recently loaded code object (fallback association with dispatches).
    pub last_code_object: Option<BlobId>,
    /// code-object reader handle -> stored blob id.
    pub reader_to_blob: HashMap<u64, BlobId>,
    /// executable handle -> code-object blob it was loaded from.
    pub exec_to_blob: HashMap<u64, BlobId>,
    /// kernel_object handle -> (symbol name, owning code-object blob), built at
    /// executable-freeze time. The precise map used to resolve dispatches.
    pub kernel_map: HashMap<u64, (String, Option<BlobId>)>,
}

pub static STATE: OnceCell<Mutex<ShimState>> = OnceCell::new();

impl ShimState {
    /// Build the recorder and install the global state. Idempotent: a second
    /// call is ignored.
    pub fn initialize(
        out_dir: &str,
        dev: HsaDeviceMemory,
        agent_handle: u64,
    ) -> Result<(), String> {
        let codec = parse_codec(std::env::var("DETR_CODEC").ok().as_deref());
        let cap = parse_cap(std::env::var("DETR_CAP").ok().as_deref());
        let strategy = match std::env::var("DETR_READSET").ok().as_deref() {
            Some("all") => ReadSetStrategy::AllLive,
            _ => ReadSetStrategy::KernargPointerScan,
        };

        let detect_nonfinite = matches!(
            std::env::var("DETR_NANCHECK").ok().as_deref(),
            Some("1") | Some("true")
        );

        let policy = CapturePolicy {
            mode: CaptureMode::PerKernelIsolated,
            read_set_strategy: strategy,
            invocation_cap: cap,
            page_size: cas_store::DEFAULT_PAGE_SIZE,
            detect_nonfinite,
        };

        let manifest = Manifest::new(
            AgentInfo {
                name: "rocm-gpu".into(),
                isa: String::new(),
                agent_handle,
            },
            RuntimeInfo {
                hsa_version: String::new(),
                rocm_path: std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into()),
            },
            CaptureConfig {
                mode: policy.mode,
                read_set_strategy: policy.read_set_strategy,
                page_size: policy.page_size,
                codec: codec_name(codec),
                invocation_cap: policy.invocation_cap,
            },
        );

        let writer = CapsuleWriter::create(Path::new(out_dir), manifest, codec)
            .map_err(|e| format!("create capsule: {e}"))?;
        let recorder = Recorder::new(writer, dev, policy);

        let _ = STATE.set(Mutex::new(ShimState {
            recorder: Some(recorder),
            last_code_object: None,
            reader_to_blob: HashMap::new(),
            exec_to_blob: HashMap::new(),
            kernel_map: HashMap::new(),
        }));
        Ok(())
    }
}

fn parse_codec(s: Option<&str>) -> Codec {
    match s {
        Some("raw") => Codec::Raw,
        Some("lz4") => Codec::Lz4,
        Some(z) if z.starts_with("zstd") => {
            let level = z.split(':').nth(1).and_then(|l| l.parse().ok()).unwrap_or(3);
            Codec::Zstd(level)
        }
        _ => Codec::Zstd(3),
    }
}

fn codec_name(c: Codec) -> String {
    match c {
        Codec::Raw => "raw".into(),
        Codec::Lz4 => "lz4".into(),
        Codec::Zstd(l) => format!("zstd:{l}"),
    }
}

fn parse_cap(s: Option<&str>) -> Option<u32> {
    match s {
        Some(v) => match v.parse::<u32>() {
            Ok(0) => None,
            Ok(n) => Some(n),
            Err(_) => Some(2),
        },
        None => Some(2),
    }
}
