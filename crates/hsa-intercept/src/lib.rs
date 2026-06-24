//! HSA interception shim (`HSA_TOOLS_LIB`).
//!
//! The ROCm runtime loads any library named in `HSA_TOOLS_LIB` and calls its
//! exported `OnLoad(HsaApiTable*, ...)`. We save the original function pointers
//! out of the table and overwrite the slots we care about with wrappers that:
//!   - track device allocations (`hsa_amd_memory_pool_allocate`/`_free`),
//!   - capture loaded code objects (`hsa_code_object_reader_create_from_memory`),
//!   - turn each created queue into an *intercept queue* so we observe every AQL
//!     kernel-dispatch packet before it executes (`hsa_queue_create`).
//!
//! Recording is enabled only when `DETR_OUT` (the capsule output directory) is
//! set; otherwise `OnLoad` returns immediately and the runtime is untouched
//! (zero overhead).
//!
//! Environment:
//!   - `DETR_OUT`     capsule output directory (enables recording)
//!   - `DETR_CODEC`   `zstd[:level]` (default) | `lz4` | `raw`
//!   - `DETR_CAP`     per-signature invocation cap (default 2; `0` = unlimited)
//!   - `DETR_READSET` `kernarg` (default) | `all`

mod device;
mod state;

use std::os::raw::{c_char, c_void};

use capture_core::PoolKind;
use hsa_sys::*;

use state::ShimState;

// AQL packets are 64 bytes each.
const PACKET_SIZE: usize = std::mem::size_of::<hsa_kernel_dispatch_packet_s>();

// ---------------------------------------------------------------------------
// Saved originals
// ---------------------------------------------------------------------------

/// Original (real) HSA function pointers, captured before we overwrite the table.
#[derive(Clone, Copy)]
pub(crate) struct Origs {
    pub pool_allocate: unsafe extern "C" fn(
        hsa_amd_memory_pool_t,
        usize,
        u32,
        *mut *mut c_void,
    ) -> hsa_status_t,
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

    // Zero overhead unless recording was explicitly requested.
    let out_dir = match std::env::var("DETR_OUT") {
        Ok(d) if !d.is_empty() => d,
        _ => {
            log::debug!("det_replay: DETR_OUT unset; pass-through (no interception)");
            return true;
        }
    };

    if table.is_null() {
        return true;
    }
    let core = (*table).core_;
    let amd = (*table).amd_ext_;
    if core.is_null() || amd.is_null() {
        log::error!("det_replay: null core/amd_ext table");
        return true;
    }

    // Capture the originals we will chain to.
    macro_rules! req {
        ($e:expr, $name:literal) => {
            match $e {
                Some(f) => f,
                None => {
                    log::error!("det_replay: runtime missing {}; aborting interception", $name);
                    return true;
                }
            }
        };
    }

    let origs = Origs {
        pool_allocate: req!((*amd).hsa_amd_memory_pool_allocate_fn, "memory_pool_allocate"),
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
        intercept_create: req!((*amd).hsa_amd_queue_intercept_create_fn, "queue_intercept_create"),
        intercept_register: req!(
            (*amd).hsa_amd_queue_intercept_register_fn,
            "queue_intercept_register"
        ),
    };

    // Build the device-memory backend (for D2H snapshots) from the table.
    let copy_ops = device::CopyOps {
        async_copy: req!((*amd).hsa_amd_memory_async_copy_fn, "memory_async_copy"),
        signal_create: req!((*core).hsa_signal_create_fn, "signal_create"),
        signal_destroy: req!((*core).hsa_signal_destroy_fn, "signal_destroy"),
        signal_load_relaxed: req!((*core).hsa_signal_load_relaxed_fn, "signal_load_relaxed"),
        signal_wait_scacquire: req!((*core).hsa_signal_wait_scacquire_fn, "signal_wait_scacquire"),
        memory_lock: req!((*amd).hsa_amd_memory_lock_fn, "memory_lock"),
        memory_unlock: req!((*amd).hsa_amd_memory_unlock_fn, "memory_unlock"),
    };

    let iterate_agents = req!((*core).hsa_iterate_agents_fn, "iterate_agents");
    let agent_get_info = req!((*core).hsa_agent_get_info_fn, "agent_get_info");
    let gpu_agent = match find_gpu_agent(iterate_agents, agent_get_info) {
        Some(a) => a,
        None => {
            log::error!("det_replay: no GPU agent found; aborting interception");
            return true;
        }
    };

    let _ = ORIGS.set(origs);
    GPU_AGENT.store(gpu_agent.handle, std::sync::atomic::Ordering::Relaxed);

    let dev = device::HsaDeviceMemory {
        agent: gpu_agent,
        ops: copy_ops,
    };
    match ShimState::initialize(&out_dir, dev, gpu_agent.handle) {
        Ok(()) => {}
        Err(e) => {
            log::error!("det_replay: failed to initialize capture: {e}");
            return true;
        }
    }

    // Patch the table.
    (*amd).hsa_amd_memory_pool_allocate_fn = Some(w_pool_allocate);
    (*amd).hsa_amd_memory_pool_free_fn = Some(w_pool_free);
    (*core).hsa_queue_create_fn = Some(w_queue_create);
    (*core).hsa_code_object_reader_create_from_memory_fn = Some(w_code_reader);
    (*core).hsa_executable_load_agent_code_object_fn = Some(w_exec_load);
    (*core).hsa_executable_freeze_fn = Some(w_exec_freeze);

    log::info!("det_replay: interception installed; recording to {out_dir}");
    true
}

/// Invoked by the runtime at unload; flush the capsule.
#[no_mangle]
pub unsafe extern "C" fn OnUnload() {
    if let Some(s) = state::STATE.get() {
        let mut g = s.lock();
        if let Some(rec) = g.recorder.take() {
            match rec.finish() {
                Ok(dir) => log::info!("det_replay: capsule written to {}", dir.display()),
                Err(e) => log::error!("det_replay: failed to finish capsule: {e}"),
            }
        }
    }
}

unsafe fn find_gpu_agent(
    iterate_agents: unsafe extern "C" fn(
        Option<unsafe extern "C" fn(hsa_agent_t, *mut c_void) -> hsa_status_t>,
        *mut c_void,
    ) -> hsa_status_t,
    agent_get_info: unsafe extern "C" fn(hsa_agent_t, hsa_agent_info_t, *mut c_void) -> hsa_status_t,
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
            for (ko, name) in kernels {
                g.kernel_map.insert(ko, (name, blob));
            }
        }
    }
    st
}

/// Enumerate `(kernel_object, symbol_name)` for every kernel in a frozen
/// executable on `agent`, using the saved runtime function pointers.
unsafe fn collect_kernels(exec: hsa_executable_t, agent: hsa_agent_t) -> Vec<(u64, String)> {
    struct Ctx {
        out: Vec<(u64, String)>,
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
                ctx.out.push((ko, name));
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
    String::from_utf8(buf).ok()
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

// ---------------------------------------------------------------------------
// Packet interception
// ---------------------------------------------------------------------------

#[inline]
unsafe fn forward(writer: hsa_amd_queue_intercept_packet_writer, pkt: *const c_void, count: u64) {
    if let Some(w) = writer {
        w(pkt, count);
    }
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
        let header = *(pkt as *const u16);
        let ptype = ((header as u32) >> (hsa_packet_header_t_HSA_PACKET_HEADER_TYPE as u32)) & 0xFF;

        if ptype != hsa_packet_type_t_HSA_PACKET_TYPE_KERNEL_DISPATCH as u32 {
            forward(writer, pkt, 1);
            continue;
        }

        let dp = &*(pkt as *const hsa_kernel_dispatch_packet_s);
        let mut g = state.lock();
        let info = build_dispatch_info(&g, dp);
        match info {
            Some(info) => match g.recorder.as_mut().unwrap().begin(&info) {
                Ok(Some(pending)) => {
                    // Run this dispatch, then wait for it before snapshotting outputs.
                    forward(writer, pkt, 1);
                    let rec = g.recorder.as_mut().unwrap();
                    rec.device().wait_completion(dp.completion_signal);
                    let _ = rec.complete(pending, None);
                }
                _ => forward(writer, pkt, 1),
            },
            None => forward(writer, pkt, 1),
        }
    }
}

/// Build a `DispatchInfo` from a kernel-dispatch packet. The kernarg size is
/// inferred from the allocation the kernarg pointer lives in (kernarg blocks are
/// pool-allocated, which we track).
fn build_dispatch_info(
    g: &ShimState,
    dp: &hsa_kernel_dispatch_packet_s,
) -> Option<capture_core::DispatchInfo> {
    let rec = g.recorder.as_ref()?;
    let kernarg_va = dp.kernarg_address as u64;

    let kernarg_len = match rec.find_alloc(kernarg_va) {
        Some(a) => (a.base + a.size).saturating_sub(kernarg_va) as usize,
        // Fallback: a small fixed window if the kernarg block was not tracked.
        None => 1024,
    }
    .min(64 * 1024);

    let mut kernarg = vec![0u8; kernarg_len];
    if kernarg_va != 0 && kernarg_len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(kernarg_va as *const u8, kernarg.as_mut_ptr(), kernarg_len);
        }
    }

    // Prefer the precise per-kernel metadata recorded at executable-freeze time;
    // fall back to a synthetic name + last-loaded code object if unavailable.
    let (symbol_name, code_object) = match g.kernel_map.get(&dp.kernel_object) {
        Some((name, blob)) => (name.clone(), *blob),
        None => (
            format!("kernel_{:#018x}", dp.kernel_object),
            g.last_code_object,
        ),
    };

    Some(capture_core::DispatchInfo {
        symbol_name,
        kernel_object: dp.kernel_object,
        code_object,
        geometry: capsule_format::Geometry {
            grid_size: [dp.grid_size_x, dp.grid_size_y, dp.grid_size_z],
            workgroup_size: [dp.workgroup_size_x, dp.workgroup_size_y, dp.workgroup_size_z],
            group_segment_size: dp.group_segment_size,
            private_segment_size: dp.private_segment_size,
            kernarg_size: kernarg_len as u32,
        },
        kernarg,
        kernarg_va,
    })
}
