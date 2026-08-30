//! Global shim state: the active recorder plus a little bookkeeping.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use capsule_format::{
    AgentInfo, CapsuleWriter, CaptureConfig, CaptureMode, Manifest, ReadSetStrategy, RuntimeInfo,
};
use capture_core::{CapturePolicy, Recorder};
use cas_store::Codec;
use once_cell::sync::OnceCell;
use parking_lot::Mutex;

use crate::device::HsaDeviceMemory;
use capsule_format::BlobId;

pub struct ShimState {
    pub recorder: Option<Recorder<HsaDeviceMemory>>,
    pub kernel_filter: Option<String>,
    /// Most-recently loaded code object (fallback association with dispatches).
    pub last_code_object: Option<BlobId>,
    /// code-object reader handle -> stored blob id.
    pub reader_to_blob: HashMap<u64, BlobId>,
    /// executable handle -> code-object blob it was loaded from.
    pub exec_to_blob: HashMap<u64, BlobId>,
    /// kernel_object handle -> exact metadata, built at executable-freeze time.
    pub kernel_map: HashMap<u64, KernelMetadata>,
    /// Environment-driven capture uses a process-wide cap so "1" means the
    /// first matching invocation, even if later matches have different grids.
    pub total_invocation_cap: Option<u32>,
    pub captured_total: u32,
}

#[derive(Debug, Clone)]
pub struct KernelMetadata {
    pub symbol_name: String,
    pub code_object: Option<BlobId>,
    pub kernarg_size: u32,
}

pub static STATE: OnceCell<Mutex<ShimState>> = OnceCell::new();

#[derive(Debug, Clone)]
pub struct CaptureOptions {
    pub output_dir: PathBuf,
    pub codec: Codec,
    pub device: u32,
    pub invocation_cap: Option<u32>,
    pub read_set_strategy: ReadSetStrategy,
    pub detect_nonfinite: bool,
    pub kernel_filter: Option<String>,
    pub total_invocation_cap: Option<u32>,
}

impl ShimState {
    fn empty() -> Self {
        Self {
            recorder: None,
            kernel_filter: None,
            last_code_object: None,
            reader_to_blob: HashMap::new(),
            exec_to_blob: HashMap::new(),
            kernel_map: HashMap::new(),
            total_invocation_cap: None,
            captured_total: 0,
        }
    }

    pub fn global() -> &'static Mutex<Self> {
        STATE.get_or_init(|| Mutex::new(Self::empty()))
    }

    /// Build and install the recorder after HSA has called `OnLoad`.
    pub fn initialize(
        options: &CaptureOptions,
        dev: HsaDeviceMemory,
        agent: AgentInfo,
        runtime: RuntimeInfo,
    ) -> Result<(), String> {
        let policy = CapturePolicy {
            mode: CaptureMode::PerKernelIsolated,
            read_set_strategy: options.read_set_strategy,
            invocation_cap: options.invocation_cap,
            page_size: cas_store::DEFAULT_PAGE_SIZE,
            detect_nonfinite: options.detect_nonfinite,
        };

        let manifest = Manifest::new(
            agent,
            runtime,
            CaptureConfig {
                mode: policy.mode,
                read_set_strategy: policy.read_set_strategy,
                page_size: policy.page_size,
                codec: codec_name(options.codec),
                invocation_cap: policy.invocation_cap,
                kernel_filter: options.kernel_filter.clone(),
            },
        );

        let writer = CapsuleWriter::create(Path::new(&options.output_dir), manifest, options.codec)
            .map_err(|e| format!("create capsule: {e}"))?;
        let recorder = Recorder::new(writer, dev, policy);

        let mut state = Self::global().lock();
        if state.recorder.is_some() {
            return Err("capture recorder is already initialized".into());
        }
        state.recorder = Some(recorder);
        state.kernel_filter.clone_from(&options.kernel_filter);
        state.last_code_object = None;
        state.reader_to_blob.clear();
        state.exec_to_blob.clear();
        state.kernel_map.clear();
        state.total_invocation_cap = options.total_invocation_cap;
        state.captured_total = 0;
        Ok(())
    }
}

pub fn parse_codec(s: &str) -> Option<Codec> {
    match s {
        "raw" => Some(Codec::Raw),
        "lz4" => Some(Codec::Lz4),
        z if z == "zstd" || z.starts_with("zstd:") => {
            let level = z
                .split(':')
                .nth(1)
                .and_then(|l| l.parse().ok())
                .unwrap_or(3);
            (-7..=22).contains(&level).then_some(Codec::Zstd(level))
        }
        _ => None,
    }
}

fn codec_name(c: Codec) -> String {
    match c {
        Codec::Raw => "raw".into(),
        Codec::Lz4 => "lz4".into(),
        Codec::Zstd(l) => format!("zstd:{l}"),
    }
}
