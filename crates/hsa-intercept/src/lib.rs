//! In-process HSA interception and capture library.
//!
//! The ROCm runtime loads any library named in `HSA_TOOLS_LIB` and calls its
//! exported `OnLoad(HsaApiTable*, ...)`. We save the original function pointers
//! out of the table and overwrite the slots we care about with wrappers that:
//!   - track device allocations (`hsa_amd_memory_pool_allocate`/`_free`),
//!   - capture loaded code objects (`hsa_code_object_reader_create_from_memory`),
//!   - turn each created queue into an *intercept queue* so we observe every AQL
//!     kernel-dispatch packet before it executes (`hsa_queue_create`).
//!
//! Applications link this library and call `detr_capture_start` before their
//! first HIP/HSA API. Start configures HSA's tools loader to call `OnLoad` from
//! this already-loaded DSO when HIP initializes the runtime.

mod device;
mod state;

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::path::PathBuf;

use capsule_format::{
    AgentInfo, DispatchPacketKind, DispatchPacketTemplate, ReadSetStrategy, RuntimeInfo,
};
use capture_core::PoolKind;
use hsa_sys::*;
use once_cell::sync::Lazy;
use parking_lot::Mutex;

use state::{CaptureOptions, KernelMetadata, ShimState};

// AQL packets are 64 bytes each.
const PACKET_SIZE: usize = std::mem::size_of::<hsa_kernel_dispatch_packet_s>();

pub const DETR_STATUS_OK: i32 = 0;
pub const DETR_STATUS_INVALID_CONFIGURATION: i32 = 1;
pub const DETR_STATUS_CAPTURE_ALREADY_ACTIVE: i32 = 2;
pub const DETR_STATUS_HSA_ALREADY_INITIALIZED: i32 = 3;
pub const DETR_STATUS_CAPTURE_NOT_ACTIVE: i32 = 4;
pub const DETR_STATUS_INTERNAL_FAILURE: i32 = 5;

const DETR_READ_SET_KERNARG_POINTERS: u32 = 0;
const DETR_READ_SET_ALL_LIVE: u32 = 1;

#[repr(C)]
pub struct DetrCaptureOptions {
    pub struct_size: u32,
    pub output_dir: *const c_char,
    pub codec: *const c_char,
    pub device: u32,
    pub invocation_cap: u32,
    pub read_set: u32,
    pub detect_nonfinite: bool,
    pub kernel_filter: *const c_char,
}

enum Lifecycle {
    Idle,
    Armed(CaptureOptions),
    Active,
    Finished,
    Failed,
}

static LIFECYCLE: Lazy<Mutex<Lifecycle>> = Lazy::new(|| Mutex::new(Lifecycle::Idle));

thread_local! {
    static LAST_ERROR: RefCell<CString> =
        RefCell::new(CString::new("").expect("empty CString is valid"));
}

fn set_error(status: i32, message: impl Into<String>) -> i32 {
    let message = message.into().replace('\0', "\\0");
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(message).expect("NUL bytes were replaced");
    });
    status
}

fn clear_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new("").expect("empty CString is valid");
    });
}

/// Return the error message from the most recent capture API failure on this
/// thread. The pointer remains valid until the next capture API call on it.
#[no_mangle]
pub extern "C" fn detr_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| slot.borrow().as_ptr())
}

fn hsa_is_initialized() -> Result<bool, String> {
    let mut major: u16 = 0;
    let status = unsafe {
        hsa_system_get_info(
            hsa_system_info_t_HSA_SYSTEM_INFO_VERSION_MAJOR,
            &mut major as *mut _ as *mut c_void,
        )
    };
    if status == hsa_status_t_HSA_STATUS_SUCCESS {
        Ok(true)
    } else if status == hsa_status_t_HSA_STATUS_ERROR_NOT_INITIALIZED {
        Ok(false)
    } else {
        Err(format!(
            "could not determine HSA initialization state (status {status})"
        ))
    }
}

unsafe fn required_c_string(ptr: *const c_char, field: &str) -> Result<String, String> {
    if ptr.is_null() {
        return Err(format!("{field} must not be null"));
    }
    let value = CStr::from_ptr(ptr)
        .to_str()
        .map_err(|_| format!("{field} must be valid UTF-8"))?;
    if value.is_empty() {
        return Err(format!("{field} must not be empty"));
    }
    Ok(value.to_owned())
}

unsafe fn validate_options(raw: *const DetrCaptureOptions) -> Result<CaptureOptions, String> {
    if raw.is_null() {
        return Err("options must not be null".into());
    }
    let struct_size = std::ptr::addr_of!((*raw).struct_size).read_unaligned() as usize;
    let v1_size = std::mem::offset_of!(DetrCaptureOptions, kernel_filter);
    if struct_size < v1_size {
        return Err(format!(
            "options struct_size {} is smaller than required size {}",
            struct_size, v1_size
        ));
    }
    let output_dir_ptr = std::ptr::addr_of!((*raw).output_dir).read_unaligned();
    let codec_ptr = std::ptr::addr_of!((*raw).codec).read_unaligned();
    let output_dir = PathBuf::from(required_c_string(output_dir_ptr, "output_dir")?);
    let codec_name = required_c_string(codec_ptr, "codec")?;
    let codec = state::parse_codec(&codec_name)
        .ok_or_else(|| format!("unsupported codec '{codec_name}'"))?;
    let read_set = std::ptr::addr_of!((*raw).read_set).read_unaligned();
    let read_set_strategy = match read_set {
        DETR_READ_SET_KERNARG_POINTERS => ReadSetStrategy::KernargPointerScan,
        DETR_READ_SET_ALL_LIVE => ReadSetStrategy::AllLive,
        value => return Err(format!("unsupported read_set value {value}")),
    };
    let kernel_filter = if struct_size >= std::mem::size_of::<DetrCaptureOptions>() {
        let ptr = std::ptr::addr_of!((*raw).kernel_filter).read_unaligned();
        if ptr.is_null() {
            None
        } else {
            let value = CStr::from_ptr(ptr)
                .to_str()
                .map_err(|_| "kernel_filter must be valid UTF-8")?;
            (!value.is_empty()).then(|| value.to_owned())
        }
    } else {
        None
    };
    Ok(CaptureOptions {
        output_dir,
        codec,
        device: std::ptr::addr_of!((*raw).device).read_unaligned(),
        invocation_cap: {
            let cap = std::ptr::addr_of!((*raw).invocation_cap).read_unaligned();
            (cap != 0).then_some(cap)
        },
        read_set_strategy,
        detect_nonfinite: std::ptr::addr_of!((*raw).detect_nonfinite).read_unaligned(),
        kernel_filter,
        total_invocation_cap: None,
    })
}

/// Parse the opt-in environment interface used by arbitrary preloaded
/// workloads. Merely loading the DSO remains a pass-through unless
/// `DETR_CAPTURE_DIR` is present.
fn automatic_capture_options() -> Result<Option<CaptureOptions>, String> {
    let Some(output) = std::env::var_os("DETR_CAPTURE_DIR") else {
        return Ok(None);
    };
    if output.is_empty() {
        return Err("DETR_CAPTURE_DIR must not be empty".into());
    }
    let cap = std::env::var("DETR_CAPTURE_INVOCATIONS")
        .ok()
        .map(|v| {
            v.parse::<u32>()
                .map_err(|_| format!("invalid DETR_CAPTURE_INVOCATIONS '{v}'"))
                .and_then(|n| (n > 0).then_some(n).ok_or_else(|| {
                    "DETR_CAPTURE_INVOCATIONS must be greater than zero".to_string()
                }))
        })
        .transpose()?
        .or(Some(1));
    let codec_name = std::env::var("DETR_CAPTURE_CODEC").unwrap_or_else(|_| "zstd:3".into());
    let codec = state::parse_codec(&codec_name)
        .ok_or_else(|| format!("unsupported DETR_CAPTURE_CODEC '{codec_name}'"))?;
    let read_set_strategy = match std::env::var("DETR_CAPTURE_READ_SET")
        .unwrap_or_else(|_| "all-live".into())
        .as_str()
    {
        "all-live" | "all_live" => ReadSetStrategy::AllLive,
        "kernarg" | "kernarg-pointers" => ReadSetStrategy::KernargPointerScan,
        value => return Err(format!("unsupported DETR_CAPTURE_READ_SET '{value}'")),
    };
    Ok(Some(CaptureOptions {
        output_dir: PathBuf::from(output),
        codec,
        device: std::env::var("DETR_DEVICE")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0),
        invocation_cap: cap,
        read_set_strategy,
        detect_nonfinite: false,
        kernel_filter: std::env::var("DETR_KERNEL_FILTER")
            .ok()
            .filter(|v| !v.is_empty()),
        total_invocation_cap: cap,
    }))
}

fn this_library_path() -> Result<PathBuf, String> {
    unsafe {
        let mut info: libc::Dl_info = std::mem::zeroed();
        if libc::dladdr(detr_capture_start as *const c_void, &mut info) == 0
            || info.dli_fname.is_null()
        {
            return Err("could not locate libdetr_hsa_intercept.so".into());
        }
        let path = CStr::from_ptr(info.dli_fname)
            .to_str()
            .map_err(|_| "capture library path is not valid UTF-8")?;
        std::fs::canonicalize(path)
            .map_err(|e| format!("canonicalize capture library path '{path}': {e}"))
    }
}

fn prepend_tool_library(variable: &str, library: &std::path::Path) {
    let mut value = library.as_os_str().to_os_string();
    if let Some(existing) = std::env::var_os(variable).filter(|v| !v.is_empty()) {
        if !existing
            .to_string_lossy()
            .split(':')
            .any(|entry| std::path::Path::new(entry) == library)
        {
            value.push(":");
            value.push(existing);
        } else {
            value = existing;
        }
    }
    std::env::set_var(variable, value);
}

/// Arm capture before the process makes its first HIP/HSA call.
#[no_mangle]
pub unsafe extern "C" fn detr_capture_start(options: *const DetrCaptureOptions) -> i32 {
    let _ = env_logger::try_init();
    clear_error();
    let options = match validate_options(options) {
        Ok(options) => options,
        Err(e) => return set_error(DETR_STATUS_INVALID_CONFIGURATION, e),
    };

    let mut lifecycle = LIFECYCLE.lock();
    if matches!(*lifecycle, Lifecycle::Armed(_) | Lifecycle::Active) {
        return set_error(
            DETR_STATUS_CAPTURE_ALREADY_ACTIVE,
            "a capture session is already active",
        );
    }
    match hsa_is_initialized() {
        Ok(true) => {
            return set_error(
                DETR_STATUS_HSA_ALREADY_INITIALIZED,
                "HSA was initialized before detr_capture_start",
            )
        }
        Ok(false) => {}
        Err(e) => return set_error(DETR_STATUS_INTERNAL_FAILURE, e),
    }

    let library = match this_library_path() {
        Ok(path) => path,
        Err(e) => return set_error(DETR_STATUS_INTERNAL_FAILURE, e),
    };
    let device = options.device.to_string();
    prepend_tool_library("HSA_TOOLS_LIB", &library);
    prepend_tool_library("ROCR_TOOLS_LIB", &library);
    std::env::set_var("HIP_VISIBLE_DEVICES", &device);
    std::env::set_var("ROCR_VISIBLE_DEVICES", &device);

    *lifecycle = Lifecycle::Armed(options);
    log::info!(
        "det_replay: capture armed in pid {} using {}",
        std::process::id(),
        library.display()
    );
    DETR_STATUS_OK
}

fn finish_capture() -> Result<PathBuf, String> {
    let mut state = ShimState::global().lock();
    let recorder = state
        .recorder
        .take()
        .ok_or_else(|| "capture recorder was not initialized".to_string())?;
    recorder
        .finish()
        .map_err(|e| format!("finish capsule: {e}"))
}

/// Flush the active capsule and disable further recording.
#[no_mangle]
pub extern "C" fn detr_capture_finish() -> i32 {
    clear_error();
    let mut lifecycle = LIFECYCLE.lock();
    match &*lifecycle {
        Lifecycle::Idle | Lifecycle::Finished | Lifecycle::Failed => {
            return set_error(
                DETR_STATUS_CAPTURE_NOT_ACTIVE,
                "no capture session is active",
            )
        }
        Lifecycle::Armed(_) => {
            *lifecycle = Lifecycle::Failed;
            return set_error(
                DETR_STATUS_INTERNAL_FAILURE,
                "capture was started, but HSA never initialized",
            );
        }
        Lifecycle::Active => {}
    }
    match finish_capture() {
        Ok(dir) => {
            *lifecycle = Lifecycle::Finished;
            log::info!(
                "det_replay: capture finished in pid {}; capsule written to {}",
                std::process::id(),
                dir.display()
            );
            DETR_STATUS_OK
        }
        Err(e) => {
            *lifecycle = Lifecycle::Failed;
            set_error(DETR_STATUS_INTERNAL_FAILURE, e)
        }
    }
}

// ---------------------------------------------------------------------------
// Saved originals
// ---------------------------------------------------------------------------

/// Original (real) HSA function pointers, captured before we overwrite the table.
#[derive(Clone, Copy)]
pub(crate) struct Origs {
    pub pool_allocate:
        unsafe extern "C" fn(hsa_amd_memory_pool_t, usize, u32, *mut *mut c_void) -> hsa_status_t,
    pub pool_free: unsafe extern "C" fn(*mut c_void) -> hsa_status_t,
    /// Real `hsa_queue_create`, retained as a fallback if interception is
    /// disabled for a queue.
    #[allow(dead_code)]
    pub queue_create: unsafe extern "C" fn(
        hsa_agent_t,
        u32,
        hsa_queue_type32_t,
        Option<unsafe extern "C" fn(hsa_status_t, *mut hsa_queue_t, *mut c_void)>,
        *mut c_void,
        u32,
        u32,
        *mut *mut hsa_queue_t,
    ) -> hsa_status_t,
    pub code_reader_from_memory:
        unsafe extern "C" fn(*const c_void, usize, *mut hsa_code_object_reader_t) -> hsa_status_t,
    pub exec_load: unsafe extern "C" fn(
        hsa_executable_t,
        hsa_agent_t,
        hsa_code_object_reader_t,
        *const c_char,
        *mut hsa_loaded_code_object_t,
    ) -> hsa_status_t,
    pub exec_freeze: unsafe extern "C" fn(hsa_executable_t, *const c_char) -> hsa_status_t,
    pub sym_iterate: unsafe extern "C" fn(
        hsa_executable_t,
        hsa_agent_t,
        Option<
            unsafe extern "C" fn(
                hsa_executable_t,
                hsa_agent_t,
                hsa_executable_symbol_t,
                *mut c_void,
            ) -> hsa_status_t,
        >,
        *mut c_void,
    ) -> hsa_status_t,
    pub sym_get_info: unsafe extern "C" fn(
        hsa_executable_symbol_t,
        hsa_executable_symbol_info_t,
        *mut c_void,
    ) -> hsa_status_t,
    pub intercept_create: unsafe extern "C" fn(
        hsa_agent_t,
        u32,
        hsa_queue_type32_t,
        Option<unsafe extern "C" fn(hsa_status_t, *mut hsa_queue_t, *mut c_void)>,
        *mut c_void,
        u32,
        u32,
        *mut *mut hsa_queue_t,
    ) -> hsa_status_t,
    pub intercept_register: unsafe extern "C" fn(
        *mut hsa_queue_t,
        hsa_amd_queue_intercept_handler,
        *mut c_void,
    ) -> hsa_status_t,
    pub amd_queue_create:
        unsafe extern "C" fn(hsa_agent_t, *mut hsa_amd_queue_create_desc_t, u32) -> hsa_status_t,
    pub runtime_queue_register:
        unsafe extern "C" fn(hsa_amd_runtime_queue_notifier, *mut c_void) -> hsa_status_t,
}

static ORIGS: once_cell::sync::OnceCell<Origs> = once_cell::sync::OnceCell::new();

/// GPU agent handle, captured at load, used to iterate an executable's kernel
/// symbols at freeze time.
static GPU_AGENT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn origs() -> &'static Origs {
    ORIGS.get().expect("ORIGS not initialized")
}

// ---------------------------------------------------------------------------
// OnLoad / OnUnload
// ---------------------------------------------------------------------------

/// Entry point invoked by the HSA runtime for every `HSA_TOOLS_LIB`.
///
/// # Safety
/// `table` is provided by the runtime and must point at a valid `HsaApiTable`.
#[no_mangle]
pub unsafe extern "C" fn OnLoad(
    table: *mut HsaApiTable,
    _runtime_version: u64,
    _failed_tool_count: u64,
    _failed_tool_names: *const *const c_char,
) -> bool {
    let _ = env_logger::try_init();

    // The C API may arm capture before HSA initialization. For arbitrary
    // preloaded workloads, DETR_CAPTURE_DIR provides an opt-in automatic arm.
    let options = {
        let mut lifecycle = LIFECYCLE.lock();
        match &*lifecycle {
            Lifecycle::Armed(options) => options.clone(),
            Lifecycle::Idle => match automatic_capture_options() {
                Ok(Some(options)) => {
                    *lifecycle = Lifecycle::Armed(options.clone());
                    options
                }
                Ok(None) => {
                    log::debug!("det_replay: capture not armed; pass-through");
                    return true;
                }
                Err(e) => {
                    *lifecycle = Lifecycle::Failed;
                    log::error!("det_replay: invalid automatic capture configuration: {e}");
                    return true;
                }
            },
            _ => {
                log::debug!("det_replay: capture not armed; pass-through");
                return true;
            }
        }
    };

    if table.is_null() {
        *LIFECYCLE.lock() = Lifecycle::Failed;
        return true;
    }
    let core = (*table).core_;
    let amd = (*table).amd_ext_;
    if core.is_null() || amd.is_null() {
        *LIFECYCLE.lock() = Lifecycle::Failed;
        log::error!("det_replay: null core/amd_ext table");
        return true;
    }

    macro_rules! fail_load {
        ($($arg:tt)*) => {{
            *LIFECYCLE.lock() = Lifecycle::Failed;
            log::error!($($arg)*);
            return true;
        }};
    }

    // Capture the originals we will chain to.
    macro_rules! req {
        ($e:expr, $name:literal) => {
            match $e {
                Some(f) => f,
                None => {
                    fail_load!(
                        "det_replay: runtime missing {}; aborting interception",
                        $name
                    );
                }
            }
        };
    }

    let origs = Origs {
        pool_allocate: req!(
            (*amd).hsa_amd_memory_pool_allocate_fn,
            "memory_pool_allocate"
        ),
        pool_free: req!((*amd).hsa_amd_memory_pool_free_fn, "memory_pool_free"),
        queue_create: req!((*core).hsa_queue_create_fn, "queue_create"),
        code_reader_from_memory: req!(
            (*core).hsa_code_object_reader_create_from_memory_fn,
            "code_object_reader_create_from_memory"
        ),
        exec_load: req!(
            (*core).hsa_executable_load_agent_code_object_fn,
            "executable_load_agent_code_object"
        ),
        exec_freeze: req!((*core).hsa_executable_freeze_fn, "executable_freeze"),
        sym_iterate: req!(
            (*core).hsa_executable_iterate_agent_symbols_fn,
            "executable_iterate_agent_symbols"
        ),
        sym_get_info: req!(
            (*core).hsa_executable_symbol_get_info_fn,
            "executable_symbol_get_info"
        ),
        intercept_create: req!(
            (*amd).hsa_amd_queue_intercept_create_fn,
            "queue_intercept_create"
        ),
        intercept_register: req!(
            (*amd).hsa_amd_queue_intercept_register_fn,
            "queue_intercept_register"
        ),
        runtime_queue_register: req!(
            (*amd).hsa_amd_runtime_queue_create_register_fn,
            "runtime_queue_create_register"
        ),
        amd_queue_create: req!((*amd).hsa_amd_queue_create_fn, "amd_queue_create"),
    };

    // Build the device-memory backend (for D2H snapshots) from the table.
    let copy_ops = device::CopyOps {
        async_copy: req!((*amd).hsa_amd_memory_async_copy_fn, "memory_async_copy"),
        signal_create: req!((*core).hsa_signal_create_fn, "signal_create"),
        signal_destroy: req!((*core).hsa_signal_destroy_fn, "signal_destroy"),
        signal_load_relaxed: req!((*core).hsa_signal_load_relaxed_fn, "signal_load_relaxed"),
        signal_wait_scacquire: req!(
            (*core).hsa_signal_wait_scacquire_fn,
            "signal_wait_scacquire"
        ),
        memory_lock: req!((*amd).hsa_amd_memory_lock_fn, "memory_lock"),
        memory_unlock: req!((*amd).hsa_amd_memory_unlock_fn, "memory_unlock"),
    };

    let iterate_agents = req!((*core).hsa_iterate_agents_fn, "iterate_agents");
    let agent_get_info = req!((*core).hsa_agent_get_info_fn, "agent_get_info");
    let gpu_agent = match find_gpu_agent(iterate_agents, agent_get_info) {
        Some(a) => a,
        None => {
            fail_load!("det_replay: no GPU agent found; aborting interception");
        }
    };
    let cpu_agent = match find_cpu_agent(iterate_agents, agent_get_info) {
        Some(a) => a,
        None => {
            fail_load!("det_replay: no CPU agent found; aborting interception");
        }
    };
    let agent_info = query_agent_info(gpu_agent, agent_get_info);
    let runtime_info = query_runtime_info();

    let _ = ORIGS.set(origs);
    GPU_AGENT.store(gpu_agent.handle, std::sync::atomic::Ordering::Relaxed);

    // HIP creates runtime-owned queues internally rather than necessarily
    // calling through the public hsa_queue_create slot. The notifier is the
    // supported way for tools to discover those queues and attach interception.
    let queue_reg =
        (origs.runtime_queue_register)(Some(runtime_queue_created), std::ptr::null_mut());
    if queue_reg != hsa_status_t_HSA_STATUS_SUCCESS {
        fail_load!("det_replay: runtime queue notifier registration failed: {queue_reg}");
    }

    let dev = device::HsaDeviceMemory {
        gpu_agent,
        cpu_agent,
        ops: copy_ops,
    };
    match ShimState::initialize(&options, dev, agent_info.clone(), runtime_info.clone()) {
        Ok(()) => {}
        Err(e) => {
            fail_load!("det_replay: failed to initialize capture: {e}");
        }
    }

    // Patch the table.
    (*amd).hsa_amd_memory_pool_allocate_fn = Some(w_pool_allocate);
    (*amd).hsa_amd_memory_pool_free_fn = Some(w_pool_free);
    (*amd).hsa_amd_queue_create_fn = Some(w_amd_queue_create);
    (*core).hsa_queue_create_fn = Some(w_queue_create);
    (*core).hsa_code_object_reader_create_from_memory_fn = Some(w_code_reader);
    (*core).hsa_executable_load_agent_code_object_fn = Some(w_exec_load);
    (*core).hsa_executable_freeze_fn = Some(w_exec_freeze);

    *LIFECYCLE.lock() = Lifecycle::Active;
    log::info!(
        "det_replay: interception installed in pid {}; device={} isa={} hsa={} recording to {}",
        std::process::id(),
        agent_info.name,
        agent_info.isa,
        runtime_info.hsa_version,
        options.output_dir.display()
    );
    true
}

/// Invoked by the runtime at unload; flush the capsule.
#[no_mangle]
pub unsafe extern "C" fn OnUnload() {
    let mut lifecycle = LIFECYCLE.lock();
    if matches!(*lifecycle, Lifecycle::Active) {
        match finish_capture() {
            Ok(dir) => {
                *lifecycle = Lifecycle::Finished;
                log::info!("det_replay: capsule written to {}", dir.display());
            }
            Err(e) => {
                *lifecycle = Lifecycle::Failed;
                log::error!("det_replay: failed to finish capsule: {e}");
            }
        }
    }
}

unsafe fn find_gpu_agent(
    iterate_agents: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(hsa_agent_t, *mut c_void) -> hsa_status_t>,
        *mut c_void,
    ) -> hsa_status_t,
    agent_get_info: unsafe extern "C" fn(
        hsa_agent_t,
        hsa_agent_info_t,
        *mut c_void,
    ) -> hsa_status_t,
) -> Option<hsa_agent_t> {
    struct Ctx {
        get_info: unsafe extern "C" fn(hsa_agent_t, hsa_agent_info_t, *mut c_void) -> hsa_status_t,
        found: Option<hsa_agent_t>,
    }
    unsafe extern "C" fn cb(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let mut dev: hsa_device_type_t = 0;
        let st = (ctx.get_info)(
            agent,
            hsa_agent_info_t_HSA_AGENT_INFO_DEVICE,
            &mut dev as *mut _ as *mut c_void,
        );
        if st == hsa_status_t_HSA_STATUS_SUCCESS && dev == hsa_device_type_t_HSA_DEVICE_TYPE_GPU {
            ctx.found = Some(agent);
            // Stop iteration.
            return hsa_status_t_HSA_STATUS_INFO_BREAK;
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx {
        get_info: agent_get_info,
        found: None,
    };
    iterate_agents(Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.found
}

unsafe fn find_cpu_agent(
    iterate_agents: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(hsa_agent_t, *mut c_void) -> hsa_status_t>,
        *mut c_void,
    ) -> hsa_status_t,
    agent_get_info: unsafe extern "C" fn(
        hsa_agent_t,
        hsa_agent_info_t,
        *mut c_void,
    ) -> hsa_status_t,
) -> Option<hsa_agent_t> {
    struct Ctx {
        get_info: unsafe extern "C" fn(hsa_agent_t, hsa_agent_info_t, *mut c_void) -> hsa_status_t,
        found: Option<hsa_agent_t>,
    }
    unsafe extern "C" fn cb(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let mut dev: hsa_device_type_t = 0;
        let st = (ctx.get_info)(
            agent,
            hsa_agent_info_t_HSA_AGENT_INFO_DEVICE,
            &mut dev as *mut _ as *mut c_void,
        );
        if st == hsa_status_t_HSA_STATUS_SUCCESS && dev == hsa_device_type_t_HSA_DEVICE_TYPE_CPU {
            ctx.found = Some(agent);
            return hsa_status_t_HSA_STATUS_INFO_BREAK;
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx {
        get_info: agent_get_info,
        found: None,
    };
    iterate_agents(Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.found
}

unsafe fn query_agent_info(
    agent: hsa_agent_t,
    get_info: unsafe extern "C" fn(hsa_agent_t, hsa_agent_info_t, *mut c_void) -> hsa_status_t,
) -> AgentInfo {
    let mut name_buf = [0u8; 64];
    let _ = get_info(
        agent,
        hsa_agent_info_t_HSA_AGENT_INFO_NAME,
        name_buf.as_mut_ptr() as *mut c_void,
    );

    let mut isa = hsa_isa_t { handle: 0 };
    let mut isa_name = String::new();
    if get_info(
        agent,
        hsa_agent_info_t_HSA_AGENT_INFO_ISA,
        &mut isa as *mut _ as *mut c_void,
    ) == hsa_status_t_HSA_STATUS_SUCCESS
    {
        let mut len: u32 = 0;
        if hsa_isa_get_info_alt(
            isa,
            hsa_isa_info_t_HSA_ISA_INFO_NAME_LENGTH,
            &mut len as *mut _ as *mut c_void,
        ) == hsa_status_t_HSA_STATUS_SUCCESS
        {
            let mut buf = vec![0u8; len as usize + 1];
            if hsa_isa_get_info_alt(
                isa,
                hsa_isa_info_t_HSA_ISA_INFO_NAME,
                buf.as_mut_ptr() as *mut c_void,
            ) == hsa_status_t_HSA_STATUS_SUCCESS
            {
                let full = c_string_bytes(&buf);
                isa_name = full.rsplit("--").next().unwrap_or(&full).to_string();
            }
        }
    }

    AgentInfo {
        name: c_string_bytes(&name_buf),
        isa: isa_name,
        agent_handle: agent.handle,
    }
}

unsafe fn query_runtime_info() -> RuntimeInfo {
    let mut major: u16 = 0;
    let mut minor: u16 = 0;
    let _ = hsa_system_get_info(
        hsa_system_info_t_HSA_SYSTEM_INFO_VERSION_MAJOR,
        &mut major as *mut _ as *mut c_void,
    );
    let _ = hsa_system_get_info(
        hsa_system_info_t_HSA_SYSTEM_INFO_VERSION_MINOR,
        &mut minor as *mut _ as *mut c_void,
    );
    RuntimeInfo {
        hsa_version: format!("{major}.{minor}"),
        rocm_path: std::env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into()),
    }
}

fn c_string_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

// ---------------------------------------------------------------------------
// Wrappers
// ---------------------------------------------------------------------------

unsafe extern "C" fn w_pool_allocate(
    pool: hsa_amd_memory_pool_t,
    size: usize,
    flags: u32,
    ptr: *mut *mut c_void,
) -> hsa_status_t {
    let st = (origs().pool_allocate)(pool, size, flags, ptr);
    if st == hsa_status_t_HSA_STATUS_SUCCESS && !ptr.is_null() {
        let base = *ptr as u64;
        if let Some(s) = state::STATE.get() {
            let mut g = s.lock();
            if let Some(rec) = g.recorder.as_mut() {
                rec.on_alloc(base, size as u64, PoolKind::DeviceGlobal);
            }
        }
    }
    st
}

unsafe extern "C" fn w_pool_free(ptr: *mut c_void) -> hsa_status_t {
    if !ptr.is_null() {
        if let Some(s) = state::STATE.get() {
            let mut g = s.lock();
            if let Some(rec) = g.recorder.as_mut() {
                rec.on_free(ptr as u64);
            }
        }
    }
    (origs().pool_free)(ptr)
}

unsafe extern "C" fn w_code_reader(
    data: *const c_void,
    size: usize,
    reader: *mut hsa_code_object_reader_t,
) -> hsa_status_t {
    let st = (origs().code_reader_from_memory)(data, size, reader);
    if st == hsa_status_t_HSA_STATUS_SUCCESS && !data.is_null() && size > 0 && !reader.is_null() {
        let bytes = std::slice::from_raw_parts(data as *const u8, size);
        let reader_handle = (*reader).handle;
        if let Some(s) = state::STATE.get() {
            let mut g = s.lock();
            // Store the code object, remember it as the most-recently loaded
            // (fallback association), and key it by reader handle so we can map
            // executables back to their code object at load time.
            if let Some(rec) = g.recorder.as_ref() {
                if let Ok(id) = rec.store_blob(bytes) {
                    g.last_code_object = Some(id);
                    g.reader_to_blob.insert(reader_handle, id);
                }
            }
        }
    }
    st
}

/// Intercept executable loads to associate the executable with the code-object
/// blob it was built from (via the reader handle recorded in `w_code_reader`).
unsafe extern "C" fn w_exec_load(
    executable: hsa_executable_t,
    agent: hsa_agent_t,
    reader: hsa_code_object_reader_t,
    options: *const c_char,
    loaded: *mut hsa_loaded_code_object_t,
) -> hsa_status_t {
    let st = (origs().exec_load)(executable, agent, reader, options, loaded);
    if st == hsa_status_t_HSA_STATUS_SUCCESS {
        if let Some(s) = state::STATE.get() {
            let mut g = s.lock();
            if let Some(&blob) = g.reader_to_blob.get(&reader.handle) {
                g.exec_to_blob.insert(executable.handle, blob);
            }
        }
    }
    st
}

/// Intercept executable freeze: once frozen, kernel objects are resolvable, so we
/// enumerate every kernel symbol and record `kernel_object -> (name, code-object
/// blob)`. This is what lets replay dispatch the exact kernel.
unsafe extern "C" fn w_exec_freeze(
    executable: hsa_executable_t,
    options: *const c_char,
) -> hsa_status_t {
    let st = (origs().exec_freeze)(executable, options);
    if st == hsa_status_t_HSA_STATUS_SUCCESS {
        let agent = hsa_agent_t {
            handle: GPU_AGENT.load(std::sync::atomic::Ordering::Relaxed),
        };
        let kernels = collect_kernels(executable, agent);
        if let Some(s) = state::STATE.get() {
            let mut g = s.lock();
            let blob = g
                .exec_to_blob
                .get(&executable.handle)
                .copied()
                .or(g.last_code_object);
            for (ko, name, kernarg_size) in kernels {
                g.kernel_map.insert(
                    ko,
                    KernelMetadata {
                        symbol_name: name,
                        code_object: blob,
                        kernarg_size,
                    },
                );
            }
        }
    }
    st
}

/// Enumerate `(kernel_object, symbol_name)` for every kernel in a frozen
/// executable on `agent`, using the saved runtime function pointers.
unsafe fn collect_kernels(exec: hsa_executable_t, agent: hsa_agent_t) -> Vec<(u64, String, u32)> {
    struct Ctx {
        out: Vec<(u64, String, u32)>,
    }
    unsafe extern "C" fn cb(
        _exec: hsa_executable_t,
        _agent: hsa_agent_t,
        sym: hsa_executable_symbol_t,
        data: *mut c_void,
    ) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let get_info = origs().sym_get_info;
        let mut kind: hsa_symbol_kind_t = 0;
        get_info(
            sym,
            hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
            &mut kind as *mut _ as *mut c_void,
        );
        if kind == hsa_symbol_kind_t_HSA_SYMBOL_KIND_KERNEL {
            let mut ko: u64 = 0;
            get_info(
                sym,
                hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                &mut ko as *mut _ as *mut c_void,
            );
            if ko != 0 {
                let name = symbol_name(sym).unwrap_or_default();
                let mut kernarg_size: u32 = 0;
                get_info(
                    sym,
                    hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE,
                    &mut kernarg_size as *mut _ as *mut c_void,
                );
                ctx.out.push((ko, name, kernarg_size));
            }
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx { out: Vec::new() };
    (origs().sym_iterate)(exec, agent, Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.out
}

/// Read an executable symbol's name via the saved runtime function pointer.
unsafe fn symbol_name(sym: hsa_executable_symbol_t) -> Option<String> {
    let get_info = origs().sym_get_info;
    let mut len: u32 = 0;
    if get_info(
        sym,
        hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH,
        &mut len as *mut _ as *mut c_void,
    ) != hsa_status_t_HSA_STATUS_SUCCESS
        || len == 0
    {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    if get_info(
        sym,
        hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_NAME,
        buf.as_mut_ptr() as *mut c_void,
    ) != hsa_status_t_HSA_STATUS_SUCCESS
    {
        return None;
    }
    Some(c_string_bytes(&buf))
}

unsafe extern "C" fn w_queue_create(
    agent: hsa_agent_t,
    size: u32,
    type_: hsa_queue_type32_t,
    callback: Option<unsafe extern "C" fn(hsa_status_t, *mut hsa_queue_t, *mut c_void)>,
    data: *mut c_void,
    private_segment_size: u32,
    group_segment_size: u32,
    queue: *mut *mut hsa_queue_t,
) -> hsa_status_t {
    // Create an intercept queue instead of a plain one so we observe packets.
    let st = (origs().intercept_create)(
        agent,
        size,
        type_,
        callback,
        data,
        private_segment_size,
        group_segment_size,
        queue,
    );
    if st == hsa_status_t_HSA_STATUS_SUCCESS && !queue.is_null() {
        let q = *queue;
        let reg = (origs().intercept_register)(q, Some(intercept_handler), std::ptr::null_mut());
        if reg != hsa_status_t_HSA_STATUS_SUCCESS {
            log::warn!("det_replay: intercept_register failed: {reg}");
        }
    }
    st
}

/// ELF interposition fallback for HIP runtimes that bypass the writable HSA
/// tools API table and call the exported queue function directly.
#[export_name = "hsa_queue_create"]
pub unsafe extern "C" fn interposed_hsa_queue_create(
    agent: hsa_agent_t,
    size: u32,
    type_: hsa_queue_type32_t,
    callback: Option<unsafe extern "C" fn(hsa_status_t, *mut hsa_queue_t, *mut c_void)>,
    data: *mut c_void,
    private_segment_size: u32,
    group_segment_size: u32,
    queue: *mut *mut hsa_queue_t,
) -> hsa_status_t {
    if ORIGS.get().is_none() {
        return hsa_status_t_HSA_STATUS_ERROR_NOT_INITIALIZED;
    }
    log::debug!("det_replay: interposed hsa_queue_create");
    w_queue_create(
        agent,
        size,
        type_,
        callback,
        data,
        private_segment_size,
        group_segment_size,
        queue,
    )
}

/// ROCm 7.15 HIP creates compute queues through the newer descriptor-based AMD
/// API. Recreate default-placement compute queues as intercept queues, preserving
/// queue type, callback, scratch size, priority, and CU mask. Non-compute or
/// specially placed queues continue through the original implementation.
unsafe extern "C" fn w_amd_queue_create(
    agent: hsa_agent_t,
    descs: *mut hsa_amd_queue_create_desc_t,
    num_descs: u32,
) -> hsa_status_t {
    if descs.is_null() || num_descs == 0 {
        return (origs().amd_queue_create)(agent, descs, num_descs);
    }

    let mut first_error = hsa_status_t_HSA_STATUS_SUCCESS;
    for i in 0..num_descs as usize {
        let desc = &mut *descs.add(i);
        // Engine 0 is COMPUTE. Non-zero placement flags require behavior that
        // the legacy intercept-create API cannot express, so preserve them.
        if desc.engine_type != 0 || desc.flags != 0 {
            let st = (origs().amd_queue_create)(agent, desc as *mut _, 1);
            if first_error == hsa_status_t_HSA_STATUS_SUCCESS
                && st != hsa_status_t_HSA_STATUS_SUCCESS
            {
                first_error = st;
            }
            continue;
        }

        let params = desc.engine.compute;
        let packet_count = desc.queue_size_bytes / PACKET_SIZE as u32;
        let mut queue: *mut hsa_queue_t = std::ptr::null_mut();
        let st = (origs().intercept_create)(
            agent,
            packet_count,
            params.type_,
            desc.callback,
            desc.callback_data,
            params.private_segment_size,
            u32::MAX,
            &mut queue,
        );
        if st == hsa_status_t_HSA_STATUS_SUCCESS {
            let reg =
                (origs().intercept_register)(queue, Some(intercept_handler), std::ptr::null_mut());
            if reg == hsa_status_t_HSA_STATUS_SUCCESS {
                if desc.priority != hsa_amd_queue_priority_s_HSA_AMD_QUEUE_PRIORITY_NORMAL {
                    let _ = hsa_amd_queue_set_priority(queue, desc.priority);
                }
                if params.cu_mask_count > 0 && !params.cu_mask.is_null() {
                    let _ = hsa_amd_queue_cu_set_mask(queue, params.cu_mask_count, params.cu_mask);
                }
                desc.queue = queue;
                log::debug!("det_replay: created descriptor-based intercept queue");
                continue;
            }
            let _ = hsa_queue_destroy(queue);
            if first_error == hsa_status_t_HSA_STATUS_SUCCESS {
                first_error = reg;
            }
            desc.queue = std::ptr::null_mut();
        } else {
            if first_error == hsa_status_t_HSA_STATUS_SUCCESS {
                first_error = st;
            }
            desc.queue = std::ptr::null_mut();
        }
    }
    first_error
}

/// Descriptor-based equivalent of [`interposed_hsa_queue_create`].
#[export_name = "hsa_amd_queue_create"]
pub unsafe extern "C" fn interposed_hsa_amd_queue_create(
    agent: hsa_agent_t,
    descs: *mut hsa_amd_queue_create_desc_t,
    num_descs: u32,
) -> hsa_status_t {
    if ORIGS.get().is_none() {
        return hsa_status_t_HSA_STATUS_ERROR_NOT_INITIALIZED;
    }
    log::debug!("det_replay: interposed hsa_amd_queue_create");
    w_amd_queue_create(agent, descs, num_descs)
}

unsafe extern "C" fn runtime_queue_created(
    queue: *const hsa_queue_t,
    agent: hsa_agent_t,
    _data: *mut c_void,
) {
    if queue.is_null() {
        return;
    }
    log::debug!(
        "det_replay: runtime queue created at {:?} for agent {:#x}",
        queue,
        agent.handle
    );
}

// ---------------------------------------------------------------------------
// Packet interception
// ---------------------------------------------------------------------------

#[inline]
unsafe fn forward(writer: hsa_amd_queue_intercept_packet_writer, pkt: *const c_void, count: u64) {
    if let Some(w) = writer {
        w(pkt, count);
    }
}

/// Forward a captured dispatch followed by a tool-owned barrier packet. Waiting
/// on the barrier avoids racing the application's completion signal (which may
/// already have reached zero by the time the intercept callback regains control)
/// and also works when the dispatch has no completion signal.
unsafe fn forward_dispatch_and_wait(
    writer: hsa_amd_queue_intercept_packet_writer,
    pkt: *const c_void,
    dev: &device::HsaDeviceMemory,
) -> Result<(), String> {
    let mut signal = hsa_signal_t { handle: 0 };
    let st = (dev.ops.signal_create)(1, 0, std::ptr::null(), &mut signal);
    if st != hsa_status_t_HSA_STATUS_SUCCESS {
        return Err(format!("signal_create(capture barrier) failed: {st}"));
    }

    let header: u16 = ((hsa_packet_type_t_HSA_PACKET_TYPE_BARRIER_AND as u16)
        << (hsa_packet_header_t_HSA_PACKET_HEADER_TYPE as u16))
        | (1u16 << (hsa_packet_header_t_HSA_PACKET_HEADER_BARRIER as u16))
        | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
            << (hsa_packet_header_t_HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE as u16))
        | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
            << (hsa_packet_header_t_HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE as u16));

    let mut barrier = hsa_barrier_and_packet_s::default();
    barrier.header = header;
    barrier.completion_signal = signal;

    forward(writer, pkt, 1);
    forward(
        writer,
        &barrier as *const hsa_barrier_and_packet_s as *const c_void,
        1,
    );
    (dev.ops.signal_wait_scacquire)(
        signal,
        hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
        1,
        u64::MAX,
        hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
    );
    let final_value = (dev.ops.signal_load_relaxed)(signal);
    let _ = (dev.ops.signal_destroy)(signal);
    if final_value < 1 {
        Ok(())
    } else {
        Err(format!(
            "capture completion barrier did not complete (value={final_value})"
        ))
    }
}

/// Drain earlier work on this queue and, for an extended dispatch, wait for
/// its external dependency before the input snapshot is taken.
unsafe fn forward_predispatch_barrier_and_wait(
    writer: hsa_amd_queue_intercept_packet_writer,
    dependency: Option<hsa_signal_t>,
    dev: &device::HsaDeviceMemory,
) -> Result<(), String> {
    let mut signal = hsa_signal_t { handle: 0 };
    let st = (dev.ops.signal_create)(1, 0, std::ptr::null(), &mut signal);
    if st != hsa_status_t_HSA_STATUS_SUCCESS {
        return Err(format!("signal_create(pre-dispatch barrier) failed: {st}"));
    }
    let header: u16 = ((hsa_packet_type_t_HSA_PACKET_TYPE_BARRIER_AND as u16)
        << (hsa_packet_header_t_HSA_PACKET_HEADER_TYPE as u16))
        | (1u16 << (hsa_packet_header_t_HSA_PACKET_HEADER_BARRIER as u16))
        | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
            << (hsa_packet_header_t_HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE as u16))
        | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
            << (hsa_packet_header_t_HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE as u16));
    let mut barrier = hsa_barrier_and_packet_s::default();
    barrier.header = header;
    if let Some(dep) = dependency.filter(|s| s.handle != 0) {
        barrier.dep_signal[0] = dep;
    }
    barrier.completion_signal = signal;
    forward(
        writer,
        &barrier as *const hsa_barrier_and_packet_s as *const c_void,
        1,
    );
    (dev.ops.signal_wait_scacquire)(
        signal,
        hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
        1,
        u64::MAX,
        hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
    );
    let final_value = (dev.ops.signal_load_relaxed)(signal);
    let _ = (dev.ops.signal_destroy)(signal);
    (final_value < 1).then_some(()).ok_or_else(|| {
        format!("pre-dispatch barrier did not complete (value={final_value})")
    })
}

/// Invoked by the runtime for each batch of packets submitted to an intercept
/// queue. We capture kernel-dispatch packets and forward everything onward.
unsafe extern "C" fn intercept_handler(
    pkts: *const c_void,
    pkt_count: u64,
    _user_pkt_index: u64,
    _data: *mut c_void,
    writer: hsa_amd_queue_intercept_packet_writer,
) {
    let state = match state::STATE.get() {
        Some(s) => s,
        None => {
            forward(writer, pkts, pkt_count);
            return;
        }
    };

    let base = pkts as *const u8;
    for i in 0..pkt_count {
        let pkt = base.add(i as usize * PACKET_SIZE) as *const c_void;
        let full_header = *(pkt as *const u32);
        let header = full_header as u16;
        let ptype = ((header as u32) >> (hsa_packet_header_t_HSA_PACKET_HEADER_TYPE as u32)) & 0xFF;
        let amd_format = *((pkt as *const u8).add(2));

        if ptype == hsa_packet_type_t_HSA_PACKET_TYPE_KERNEL_DISPATCH as u32 {
            let dp = &*(pkt as *const hsa_kernel_dispatch_packet_s);
            let mut g = state.lock();
            let info = build_dispatch_info(&g, dp);
            handle_dispatch(&mut g, info, writer, pkt, None);
            continue;
        } else if ptype == hsa_packet_type_t_HSA_PACKET_TYPE_VENDOR_SPECIFIC as u32
            && amd_format == hsa_amd_packet_type_t_HSA_AMD_PACKET_TYPE_EXT_KERNEL_DISPATCH as u8
        {
            let dp = &*(pkt as *const hsa_amd_ext_kernel_dispatch_packet_s);
            let mut g = state.lock();
            let info = build_extended_dispatch_info(&g, dp);
            handle_dispatch(&mut g, info, writer, pkt, Some(dp.dep_signal));
            continue;
        } else {
            forward(writer, pkt, 1);
        }
    }
}

unsafe fn handle_dispatch(
    g: &mut ShimState,
    info: Option<capture_core::DispatchInfo>,
    writer: hsa_amd_queue_intercept_packet_writer,
    pkt: *const c_void,
    dependency: Option<hsa_signal_t>,
) {
    if !kernel_matches_filter(g.kernel_filter.as_deref(), info.as_ref()) {
        forward(writer, pkt, 1);
        return;
    }
    if g.total_invocation_cap
        .is_some_and(|cap| g.captured_total >= cap)
    {
        forward(writer, pkt, 1);
        return;
    }
    match info {
        Some(info) => {
            let pre_barrier = {
                let rec = g.recorder.as_ref().unwrap();
                forward_predispatch_barrier_and_wait(writer, dependency, rec.device())
            };
            if let Err(e) = pre_barrier {
                log::error!("det_replay: {e}; dispatch was forwarded without capture");
                forward(writer, pkt, 1);
                return;
            }
            match g.recorder.as_mut().unwrap().begin(&info) {
            Ok(Some(pending)) => {
                let rec = g.recorder.as_mut().unwrap();
                match forward_dispatch_and_wait(writer, pkt, rec.device()) {
                    Ok(()) => {
                        if let Err(e) = rec.complete(pending, None) {
                            log::error!("det_replay: completing capture failed: {e}");
                        } else {
                            g.captured_total += 1;
                        }
                    }
                    Err(e) => {
                        log::error!("det_replay: {e}; dispatch was forwarded without capture");
                    }
                }
            }
            Ok(None) => forward(writer, pkt, 1),
            Err(e) => {
                log::error!("det_replay: beginning capture failed: {e}");
                forward(writer, pkt, 1);
            }
        }
        },
        None => forward(writer, pkt, 1),
    }
}

fn kernel_matches_filter(filter: Option<&str>, info: Option<&capture_core::DispatchInfo>) -> bool {
    match (filter, info) {
        (Some(filter), Some(info)) => info.symbol_name.contains(filter),
        (Some(_), None) => false,
        (None, _) => true,
    }
}

/// Build a `DispatchInfo` from a standard kernel-dispatch packet. Kernarg size
/// comes from executable-symbol metadata, with allocation/fixed-size fallbacks
/// for runtimes that do not expose that metadata.
fn build_dispatch_info(
    g: &ShimState,
    dp: &hsa_kernel_dispatch_packet_s,
) -> Option<capture_core::DispatchInfo> {
    let mut info = build_dispatch_info_fields(
        g,
        dp.kernel_object,
        dp.kernarg_address as u64,
        [dp.grid_size_x, dp.grid_size_y, dp.grid_size_z],
        [
            dp.workgroup_size_x,
            dp.workgroup_size_y,
            dp.workgroup_size_z,
        ],
        dp.group_segment_size,
        dp.private_segment_size,
    )?;
    info.dispatch_packet = Some(dispatch_packet_template(
        DispatchPacketKind::Standard,
        dp as *const _ as *const u8,
        false,
    ));
    Some(info)
}

fn build_extended_dispatch_info(
    g: &ShimState,
    dp: &hsa_amd_ext_kernel_dispatch_packet_s,
) -> Option<capture_core::DispatchInfo> {
    let grid_size = [
        dp.cluster_count_x
            .saturating_mul(dp.cluster_size_x as u32)
            .saturating_mul(dp.workgroup_size_x as u32),
        (dp.cluster_count_y as u32)
            .saturating_mul(dp.cluster_size_y as u32)
            .saturating_mul(dp.workgroup_size_y as u32),
        (dp.cluster_count_z as u32)
            .saturating_mul(dp.cluster_size_z as u32)
            .saturating_mul(dp.workgroup_size_z as u32),
    ];
    let mut info = build_dispatch_info_fields(
        g,
        dp.kernel_object,
        dp.kernarg_address as u64,
        grid_size,
        [
            dp.workgroup_size_x,
            dp.workgroup_size_y,
            dp.workgroup_size_z,
        ],
        dp.group_segment_size,
        dp.private_segment_size,
    )?;
    info.dispatch_packet = Some(dispatch_packet_template(
        DispatchPacketKind::AmdExtended,
        dp as *const _ as *const u8,
        dp.dep_signal.handle != 0,
    ));
    Some(info)
}

fn dispatch_packet_template(
    kind: DispatchPacketKind,
    packet: *const u8,
    dependency_present: bool,
) -> DispatchPacketTemplate {
    let mut bytes = vec![0u8; PACKET_SIZE];
    unsafe { std::ptr::copy_nonoverlapping(packet, bytes.as_mut_ptr(), PACKET_SIZE) };
    DispatchPacketTemplate::new(kind, bytes, dependency_present)
        .expect("HSA AQL packets are exactly 64 bytes")
}

fn build_dispatch_info_fields(
    g: &ShimState,
    kernel_object: u64,
    kernarg_va: u64,
    grid_size: [u32; 3],
    workgroup_size: [u16; 3],
    group_segment_size: u32,
    private_segment_size: u32,
) -> Option<capture_core::DispatchInfo> {
    let rec = g.recorder.as_ref()?;

    let metadata = g.kernel_map.get(&kernel_object);
    let kernarg_len = metadata
        .map(|m| m.kernarg_size as usize)
        .filter(|&n| n > 0)
        .or_else(|| {
            rec.find_alloc(kernarg_va)
                .map(|a| (a.base + a.size).saturating_sub(kernarg_va) as usize)
        })
        .unwrap_or(256)
        .min(64 * 1024);

    let mut kernarg = vec![0u8; kernarg_len];
    if kernarg_va != 0 && kernarg_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                kernarg_va as *const u8,
                kernarg.as_mut_ptr(),
                kernarg_len,
            );
        }
    }

    // Prefer the precise per-kernel metadata recorded at executable-freeze time;
    // fall back to a synthetic name + last-loaded code object if unavailable.
    let (symbol_name, code_object) = match metadata {
        Some(meta) => (meta.symbol_name.clone(), meta.code_object),
        None => (format!("kernel_{kernel_object:#018x}"), g.last_code_object),
    };

    Some(capture_core::DispatchInfo {
        symbol_name,
        kernel_object,
        code_object,
        geometry: capsule_format::Geometry {
            grid_size,
            workgroup_size,
            group_segment_size,
            private_segment_size,
            kernarg_size: kernarg_len as u32,
        },
        dispatch_packet: None,
        kernarg,
        kernarg_va,
    })
}

#[cfg(test)]
mod api_tests {
    use super::*;
    use std::sync::Mutex as StdMutex;

    static ENV_LOCK: StdMutex<()> = StdMutex::new(());

    fn raw_options<'a>(
        output: &'a CString,
        codec: &'a CString,
        read_set: u32,
    ) -> DetrCaptureOptions {
        DetrCaptureOptions {
            struct_size: std::mem::size_of::<DetrCaptureOptions>() as u32,
            output_dir: output.as_ptr(),
            codec: codec.as_ptr(),
            device: 3,
            invocation_cap: 0,
            read_set,
            detect_nonfinite: true,
            kernel_filter: std::ptr::null(),
        }
    }

    #[test]
    fn validates_and_owns_capture_options() {
        let output = CString::new("/tmp/detr-api-test").unwrap();
        let codec = CString::new("zstd:7").unwrap();
        let raw = raw_options(&output, &codec, DETR_READ_SET_ALL_LIVE);
        let parsed = unsafe { validate_options(&raw) }.unwrap();
        assert_eq!(parsed.output_dir, PathBuf::from("/tmp/detr-api-test"));
        assert_eq!(parsed.device, 3);
        assert_eq!(parsed.invocation_cap, None);
        assert_eq!(parsed.read_set_strategy, ReadSetStrategy::AllLive);
        assert!(parsed.detect_nonfinite);
        assert_eq!(parsed.kernel_filter, None);
        assert!(matches!(parsed.codec, cas_store::Codec::Zstd(7)));
    }

    #[test]
    fn accepts_v1_options_without_kernel_filter() {
        let output = CString::new("/tmp/detr-api-test").unwrap();
        let codec = CString::new("raw").unwrap();
        let mut raw = raw_options(&output, &codec, DETR_READ_SET_KERNARG_POINTERS);
        raw.struct_size = std::mem::offset_of!(DetrCaptureOptions, kernel_filter) as u32;
        let parsed = unsafe { validate_options(&raw) }.unwrap();
        assert_eq!(parsed.kernel_filter, None);
    }

    #[test]
    fn validates_kernel_filter() {
        let output = CString::new("/tmp/detr-api-test").unwrap();
        let codec = CString::new("raw").unwrap();
        let filter = CString::new("vec_add").unwrap();
        let mut raw = raw_options(&output, &codec, DETR_READ_SET_KERNARG_POINTERS);
        raw.kernel_filter = filter.as_ptr();
        let parsed = unsafe { validate_options(&raw) }.unwrap();
        assert_eq!(parsed.kernel_filter.as_deref(), Some("vec_add"));
    }

    #[test]
    fn automatic_capture_defaults_to_one_all_live_match() {
        let _guard = ENV_LOCK.lock().unwrap();
        std::env::set_var("DETR_CAPTURE_DIR", "/tmp/detr-auto-test");
        std::env::set_var("DETR_KERNEL_FILTER", "vec_add");
        std::env::remove_var("DETR_CAPTURE_INVOCATIONS");
        std::env::remove_var("DETR_CAPTURE_READ_SET");
        let parsed = automatic_capture_options().unwrap().unwrap();
        assert_eq!(parsed.invocation_cap, Some(1));
        assert_eq!(parsed.total_invocation_cap, Some(1));
        assert_eq!(parsed.read_set_strategy, ReadSetStrategy::AllLive);
        assert_eq!(parsed.kernel_filter.as_deref(), Some("vec_add"));
        std::env::remove_var("DETR_CAPTURE_DIR");
        std::env::remove_var("DETR_KERNEL_FILTER");
    }

    #[test]
    fn kernel_filter_matches_resolved_symbols() {
        let info = capture_core::DispatchInfo {
            symbol_name: "_Z7vec_addPKfS0_Pfi.kd".into(),
            kernel_object: 1,
            code_object: None,
            geometry: capsule_format::Geometry::default(),
            dispatch_packet: None,
            kernarg: Vec::new(),
            kernarg_va: 0,
        };
        assert!(kernel_matches_filter(Some("vec_add"), Some(&info)));
        assert!(!kernel_matches_filter(Some("matmul"), Some(&info)));
        assert!(!kernel_matches_filter(Some("vec_add"), None));
        assert!(kernel_matches_filter(None, Some(&info)));
    }

    #[test]
    fn rejects_invalid_options() {
        assert!(unsafe { validate_options(std::ptr::null()) }.is_err());

        let output = CString::new("/tmp/detr-api-test").unwrap();
        let codec = CString::new("brotli").unwrap();
        let mut raw = raw_options(&output, &codec, DETR_READ_SET_KERNARG_POINTERS);
        assert!(unsafe { validate_options(&raw) }.is_err());

        raw.codec = CString::new("raw").unwrap().into_raw();
        raw.read_set = 99;
        assert!(unsafe { validate_options(&raw) }.is_err());
        unsafe {
            drop(CString::from_raw(raw.codec as *mut c_char));
        }

        raw.struct_size = 0;
        assert!(unsafe { validate_options(&raw) }.is_err());
    }

    #[test]
    fn lifecycle_errors_are_explicit() {
        let _guard = TEST_LIFECYCLE_LOCK.lock();
        *LIFECYCLE.lock() = Lifecycle::Idle;
        assert_eq!(detr_capture_finish(), DETR_STATUS_CAPTURE_NOT_ACTIVE);

        let output = CString::new("/tmp/detr-api-test").unwrap();
        let codec = CString::new("raw").unwrap();
        let raw = raw_options(&output, &codec, DETR_READ_SET_KERNARG_POINTERS);
        *LIFECYCLE.lock() = Lifecycle::Armed(unsafe { validate_options(&raw) }.unwrap());
        assert_eq!(
            unsafe { detr_capture_start(&raw) },
            DETR_STATUS_CAPTURE_ALREADY_ACTIVE
        );
        *LIFECYCLE.lock() = Lifecycle::Idle;
    }

    static TEST_LIFECYCLE_LOCK: Mutex<()> = Mutex::new(());
}
