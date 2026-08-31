//! Real HSA-backed replay executor (`hsa-exec` feature).
//!
//! Reconstructs and runs a captured dispatch on a live GPU: allocates device
//! buffers, copies inputs in, loads the code object, builds an AQL kernel
//! dispatch packet, rings the doorbell, and waits for completion. The engine
//! handles pointer remapping and golden-output diffing around this.
//!
//! NOTE: this path requires a working ROCm stack and has not been validated in
//! CI (no GPU). The capture currently stores the kernel's `kernel_object`-derived
//! name; if a code object exposes a single kernel we use it, otherwise we match
//! by symbol name. Resolving precise per-dispatch symbol names at capture time is
//! a known refinement.

use std::ffi::CString;
use std::os::raw::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering};

use capsule_format::{DispatchPacketKind, DispatchPacketTemplate, Geometry};
use hsa_sys::*;

use crate::{ReplayError, ReplayExecutor};

fn ck(st: hsa_status_t, what: &str) -> Result<(), ReplayError> {
    if st == hsa_status_t_HSA_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(ReplayError::Executor(format!("{what} failed: {st}")))
    }
}

pub struct HsaExecutor {
    agent: hsa_agent_t,
    cpu_agent: hsa_agent_t,
    agent_name: String,
    isa: String,
    queue: *mut hsa_queue_t,
    device_pool: hsa_amd_memory_pool_t,
    kernarg_pool: hsa_amd_memory_pool_t,
    allocations: Vec<*mut c_void>,
    executables: Vec<hsa_executable_t>,
}

impl HsaExecutor {
    pub fn new() -> Result<Self, ReplayError> {
        unsafe {
            ck(hsa_init(), "hsa_init")?;
            let agent = find_gpu_agent()?;
            let cpu_agent =
                find_cpu_agent().ok_or_else(|| ReplayError::Executor("no CPU agent".into()))?;
            let agent_name = query_agent_name(agent)?;
            let isa = query_agent_isa(agent)?;

            let mut max_size: u32 = 0;
            ck(
                hsa_agent_get_info(
                    agent,
                    hsa_agent_info_t_HSA_AGENT_INFO_QUEUE_MAX_SIZE,
                    &mut max_size as *mut _ as *mut c_void,
                ),
                "agent_get_info(queue_max_size)",
            )?;
            let qsize = max_size.clamp(1, 1024).next_power_of_two();

            let mut queue: *mut hsa_queue_t = ptr::null_mut();
            ck(
                hsa_queue_create(
                    agent,
                    qsize,
                    hsa_queue_type_t_HSA_QUEUE_TYPE_MULTI as hsa_queue_type32_t,
                    None,
                    ptr::null_mut(),
                    0,
                    0,
                    &mut queue,
                ),
                "queue_create",
            )?;

            let device_pool = find_pool(agent, PoolKind::DeviceCoarse)?;
            // On AMD, kernarg memory is a *system* (CPU-agent) fine-grained pool
            // flagged KERNARG; the GPU agent does not expose one. Search the CPU
            // agent for it, falling back to the GPU agent for unusual configs.
            let kernarg_pool = find_pool(cpu_agent, PoolKind::Kernarg)
                .or_else(|_| find_pool(agent, PoolKind::Kernarg))?;

            Ok(HsaExecutor {
                agent,
                cpu_agent,
                agent_name,
                isa,
                queue,
                device_pool,
                kernarg_pool,
                allocations: Vec::new(),
                executables: Vec::new(),
            })
        }
    }

    pub fn agent_name(&self) -> &str {
        &self.agent_name
    }

    pub fn isa(&self) -> &str {
        &self.isa
    }

    unsafe fn copy(
        &self,
        dst: *mut c_void,
        dst_agent: hsa_agent_t,
        src: *const c_void,
        src_agent: hsa_agent_t,
        size: usize,
    ) -> Result<(), ReplayError> {
        let mut signal = hsa_signal_t { handle: 0 };
        ck(
            hsa_signal_create(1, 0, ptr::null(), &mut signal),
            "signal_create",
        )?;
        let st =
            hsa_amd_memory_async_copy(dst, dst_agent, src, src_agent, size, 0, ptr::null(), signal);
        if st == hsa_status_t_HSA_STATUS_SUCCESS {
            hsa_signal_wait_scacquire(
                signal,
                hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
                1,
                u64::MAX,
                hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
            );
        }
        hsa_signal_destroy(signal);
        ck(st, "async_copy")
    }
}

impl ReplayExecutor for HsaExecutor {
    fn reset(&mut self) -> Result<(), ReplayError> {
        self.reset_executable()?;
        unsafe {
            for p in self.allocations.drain(..) {
                hsa_amd_memory_pool_free(p);
            }
        }
        Ok(())
    }

    fn reset_executable(&mut self) -> Result<(), ReplayError> {
        unsafe {
            for e in self.executables.drain(..) {
                hsa_executable_destroy(e);
            }
        }
        Ok(())
    }

    fn alloc(&mut self, _original_va: u64, size: u64) -> Result<u64, ReplayError> {
        unsafe {
            let mut ptr: *mut c_void = ptr::null_mut();
            ck(
                hsa_amd_memory_pool_allocate(self.device_pool, size.max(1) as usize, 0, &mut ptr),
                "pool_allocate(device)",
            )?;
            let agent = self.agent;
            ck(
                hsa_amd_agents_allow_access(1, &agent, ptr::null(), ptr),
                "agents_allow_access",
            )?;
            self.allocations.push(ptr);
            Ok(ptr as u64)
        }
    }

    fn write(&mut self, va: u64, data: &[u8]) -> Result<(), ReplayError> {
        if data.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut staging = data.to_vec();
            let mut agent = self.agent;
            let mut locked: *mut c_void = ptr::null_mut();
            ck(
                hsa_amd_memory_lock(
                    staging.as_mut_ptr() as *mut c_void,
                    staging.len(),
                    &mut agent,
                    1,
                    &mut locked,
                ),
                "memory_lock(write)",
            )?;
            let r = self.copy(
                va as *mut c_void,
                self.agent,
                locked,
                self.cpu_agent,
                staging.len(),
            );
            hsa_amd_memory_unlock(staging.as_mut_ptr() as *mut c_void);
            r
        }
    }

    fn read(&mut self, va: u64, size: u64) -> Result<Vec<u8>, ReplayError> {
        let mut out = vec![0u8; size as usize];
        if size == 0 {
            return Ok(out);
        }
        unsafe {
            let mut agent = self.agent;
            let mut locked: *mut c_void = ptr::null_mut();
            ck(
                hsa_amd_memory_lock(
                    out.as_mut_ptr() as *mut c_void,
                    out.len(),
                    &mut agent,
                    1,
                    &mut locked,
                ),
                "memory_lock(read)",
            )?;
            let r = self.copy(
                locked,
                self.cpu_agent,
                va as *const c_void,
                self.agent,
                out.len(),
            );
            hsa_amd_memory_unlock(out.as_mut_ptr() as *mut c_void);
            r?;
        }
        Ok(out)
    }

    fn load_kernel(
        &mut self,
        code_object: Option<&[u8]>,
        symbol: &str,
        kernel_object_hint: u64,
    ) -> Result<u64, ReplayError> {
        let code = code_object.ok_or(ReplayError::MissingCodeObject(0))?;
        unsafe {
            let mut reader = hsa_code_object_reader_t { handle: 0 };
            ck(
                hsa_code_object_reader_create_from_memory(
                    code.as_ptr() as *const c_void,
                    code.len(),
                    &mut reader,
                ),
                "code_object_reader_create_from_memory",
            )?;

            let mut exec = hsa_executable_t { handle: 0 };
            ck(
                hsa_executable_create_alt(
                    hsa_profile_t_HSA_PROFILE_FULL,
                    hsa_default_float_rounding_mode_t_HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                    ptr::null(),
                    &mut exec,
                ),
                "executable_create_alt",
            )?;
            ck(
                hsa_executable_load_agent_code_object(
                    exec,
                    self.agent,
                    reader,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "executable_load_agent_code_object",
            )?;
            ck(
                hsa_executable_freeze(exec, ptr::null()),
                "executable_freeze",
            )?;
            self.executables.push(exec);
            hsa_code_object_reader_destroy(reader);

            // Resolve by symbol name; if that fails only fall back when the module
            // is unambiguous (exactly one kernel). Guessing among multiple kernels
            // dispatches the wrong one and faults the GPU.
            let by_name = symbol_kernel_object(exec, self.agent, symbol);
            let module_kernels = all_kernel_objects(exec, self.agent);
            let _ = kernel_object_hint;
            match crate::resolve_kernel_object(by_name, &module_kernels) {
                crate::KernelResolution::ByName(ko) | crate::KernelResolution::SingleKernel(ko) => {
                    Ok(ko)
                }
                crate::KernelResolution::Ambiguous => Err(ReplayError::Executor(format!(
                    "ambiguous kernel resolution for symbol '{symbol}': module exposes {} \
                     kernels but none matched by name; capture-side kernel metadata is required \
                     to disambiguate",
                    module_kernels.len()
                ))),
                crate::KernelResolution::NotFound => Err(ReplayError::Executor(format!(
                    "no kernels found in module while resolving symbol '{symbol}'"
                ))),
            }
        }
    }

    fn dispatch(
        &mut self,
        kernel_object: u64,
        geometry: &Geometry,
        template: Option<&DispatchPacketTemplate>,
        kernarg: &[u8],
    ) -> Result<(), ReplayError> {
        unsafe {
            // Place kernarg in CPU+GPU-accessible kernarg memory.
            let mut karg_ptr: *mut c_void = ptr::null_mut();
            let karg_len = kernarg.len().max(1);
            ck(
                hsa_amd_memory_pool_allocate(self.kernarg_pool, karg_len, 0, &mut karg_ptr),
                "pool_allocate(kernarg)",
            )?;
            let agent = self.agent;
            let _ = hsa_amd_agents_allow_access(1, &agent, ptr::null(), karg_ptr);
            if !kernarg.is_empty() {
                ptr::copy_nonoverlapping(kernarg.as_ptr(), karg_ptr as *mut u8, kernarg.len());
            }

            let mut signal = hsa_signal_t { handle: 0 };
            ck(
                hsa_signal_create(1, 0, ptr::null(), &mut signal),
                "signal_create",
            )?;

            let queue = &*self.queue;
            let index = hsa_queue_add_write_index_screlease(self.queue, 1);
            let mask = (queue.size - 1) as u64;
            let slot = (index & mask) as usize;
            let pkt = (queue.base_address as *mut u8).add(slot * DispatchPacketTemplate::SIZE);

            let dims: u16 = if geometry.grid_size[2] > 1 {
                3
            } else if geometry.grid_size[1] > 1 {
                2
            } else {
                1
            };
            let setup: u16 = dims
                << (hsa_kernel_dispatch_packet_setup_t_HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS
                    as u16);
            let header: u16 = ((hsa_packet_type_t_HSA_PACKET_TYPE_KERNEL_DISPATCH as u16)
                << (hsa_packet_header_t_HSA_PACKET_HEADER_TYPE as u16))
                | (1u16 << (hsa_packet_header_t_HSA_PACKET_HEADER_BARRIER as u16))
                | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
                    << (hsa_packet_header_t_HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE as u16))
                | ((hsa_fence_scope_t_HSA_FENCE_SCOPE_SYSTEM as u16)
                    << (hsa_packet_header_t_HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE as u16));

            let published_header = match template.map(|t| t.kind) {
                Some(DispatchPacketKind::Standard) => {
                    let t = template.unwrap();
                    if t.bytes.len() != DispatchPacketTemplate::SIZE {
                        return Err(ReplayError::Executor(format!(
                            "standard packet template has invalid size {}",
                            t.bytes.len()
                        )));
                    }
                    let mut packet = hsa_kernel_dispatch_packet_s::default();
                    ptr::copy_nonoverlapping(
                        t.bytes.as_ptr(),
                        &mut packet as *mut _ as *mut u8,
                        DispatchPacketTemplate::SIZE,
                    );
                    let full_header = u32::from_le_bytes(t.bytes[0..4].try_into().unwrap());
                    packet.kernel_object = kernel_object;
                    packet.kernarg_address = karg_ptr;
                    packet.completion_signal = signal;
                    packet.__bindgen_anon_1.full_header = 0;
                    ptr::write(pkt as *mut hsa_kernel_dispatch_packet_s, packet);
                    full_header
                }
                Some(DispatchPacketKind::AmdExtended) => {
                    let t = template.unwrap();
                    if t.bytes.len() != DispatchPacketTemplate::SIZE {
                        return Err(ReplayError::Executor(format!(
                            "extended packet template has invalid size {}",
                            t.bytes.len()
                        )));
                    }
                    let mut packet = hsa_amd_ext_kernel_dispatch_packet_s::default();
                    ptr::copy_nonoverlapping(
                        t.bytes.as_ptr(),
                        &mut packet as *mut _ as *mut u8,
                        DispatchPacketTemplate::SIZE,
                    );
                    let full_header = u32::from_le_bytes(t.bytes[0..4].try_into().unwrap());
                    packet.kernel_object = kernel_object;
                    packet.kernarg_address = karg_ptr;
                    // The captured read set is ordered after this dependency;
                    // restoring it makes replay's dependency already satisfied.
                    packet.dep_signal = hsa_signal_t { handle: 0 };
                    packet.completion_signal = signal;
                    packet.header = 0;
                    ptr::write(pkt as *mut hsa_amd_ext_kernel_dispatch_packet_s, packet);
                    full_header
                }
                None => {
                    // v1 capsule compatibility: synthesize the conservative
                    // packet used by the original replay implementation.
                    let mut packet = hsa_kernel_dispatch_packet_s::default();
                    packet.workgroup_size_x = geometry.workgroup_size[0];
                    packet.workgroup_size_y = geometry.workgroup_size[1];
                    packet.workgroup_size_z = geometry.workgroup_size[2];
                    packet.grid_size_x = geometry.grid_size[0];
                    packet.grid_size_y = geometry.grid_size[1];
                    packet.grid_size_z = geometry.grid_size[2];
                    packet.group_segment_size = geometry.group_segment_size;
                    packet.private_segment_size = geometry.private_segment_size;
                    packet.kernel_object = kernel_object;
                    packet.kernarg_address = karg_ptr;
                    packet.completion_signal = signal;
                    packet.__bindgen_anon_1.full_header = 0;
                    ptr::write(pkt as *mut hsa_kernel_dispatch_packet_s, packet);
                    (header as u32) | ((setup as u32) << 16)
                }
            };

            // AQL packets become visible when their header is published. Write
            // the body with an invalid header, then publish the first dword with
            // release ordering so the command processor cannot observe a
            // half-written packet.
            (&*(pkt as *const AtomicU32)).store(published_header, Ordering::Release);

            // Ring the doorbell.
            hsa_signal_store_screlease(queue.doorbell_signal, index as i64);

            // Wait for completion.
            hsa_signal_wait_scacquire(
                signal,
                hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
                1,
                u64::MAX,
                hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
            );

            hsa_signal_destroy(signal);
            hsa_amd_memory_pool_free(karg_ptr);
        }
        Ok(())
    }
}

impl Drop for HsaExecutor {
    fn drop(&mut self) {
        unsafe {
            let _ = self.reset();
            if !self.queue.is_null() {
                hsa_queue_destroy(self.queue);
            }
        }
    }
}

// --- helpers ---------------------------------------------------------------

unsafe fn find_gpu_agent() -> Result<hsa_agent_t, ReplayError> {
    struct Ctx {
        found: Option<hsa_agent_t>,
    }
    unsafe extern "C" fn cb(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let mut dev: hsa_device_type_t = 0;
        let st = hsa_agent_get_info(
            agent,
            hsa_agent_info_t_HSA_AGENT_INFO_DEVICE,
            &mut dev as *mut _ as *mut c_void,
        );
        if st == hsa_status_t_HSA_STATUS_SUCCESS && dev == hsa_device_type_t_HSA_DEVICE_TYPE_GPU {
            ctx.found = Some(agent);
            return hsa_status_t_HSA_STATUS_INFO_BREAK;
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx { found: None };
    hsa_iterate_agents(Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.found
        .ok_or_else(|| ReplayError::Executor("no GPU agent".into()))
}

unsafe fn find_cpu_agent() -> Option<hsa_agent_t> {
    struct Ctx {
        found: Option<hsa_agent_t>,
    }
    unsafe extern "C" fn cb(agent: hsa_agent_t, data: *mut c_void) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let mut dev: hsa_device_type_t = 0;
        let st = hsa_agent_get_info(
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
    let mut ctx = Ctx { found: None };
    hsa_iterate_agents(Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.found
}

unsafe fn query_agent_name(agent: hsa_agent_t) -> Result<String, ReplayError> {
    let mut buf = [0u8; 64];
    ck(
        hsa_agent_get_info(
            agent,
            hsa_agent_info_t_HSA_AGENT_INFO_NAME,
            buf.as_mut_ptr() as *mut c_void,
        ),
        "agent_get_info(name)",
    )?;
    Ok(c_string_bytes(&buf))
}

unsafe fn query_agent_isa(agent: hsa_agent_t) -> Result<String, ReplayError> {
    let mut isa = hsa_isa_t { handle: 0 };
    ck(
        hsa_agent_get_info(
            agent,
            hsa_agent_info_t_HSA_AGENT_INFO_ISA,
            &mut isa as *mut _ as *mut c_void,
        ),
        "agent_get_info(isa)",
    )?;
    let mut len: u32 = 0;
    ck(
        hsa_isa_get_info_alt(
            isa,
            hsa_isa_info_t_HSA_ISA_INFO_NAME_LENGTH,
            &mut len as *mut _ as *mut c_void,
        ),
        "isa_get_info(name_length)",
    )?;
    let mut buf = vec![0u8; len as usize + 1];
    ck(
        hsa_isa_get_info_alt(
            isa,
            hsa_isa_info_t_HSA_ISA_INFO_NAME,
            buf.as_mut_ptr() as *mut c_void,
        ),
        "isa_get_info(name)",
    )?;
    let full = c_string_bytes(&buf);
    Ok(full.rsplit("--").next().unwrap_or(&full).to_string())
}

fn c_string_bytes(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[derive(Clone, Copy, PartialEq)]
enum PoolKind {
    DeviceCoarse,
    Kernarg,
}

unsafe fn find_pool(
    agent: hsa_agent_t,
    kind: PoolKind,
) -> Result<hsa_amd_memory_pool_t, ReplayError> {
    struct Ctx {
        kind: PoolKind,
        found: Option<hsa_amd_memory_pool_t>,
    }
    unsafe extern "C" fn cb(pool: hsa_amd_memory_pool_t, data: *mut c_void) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        if ctx.found.is_some() {
            return hsa_status_t_HSA_STATUS_SUCCESS;
        }
        let mut segment: hsa_amd_segment_t = 0;
        hsa_amd_memory_pool_get_info(
            pool,
            hsa_amd_memory_pool_info_t_HSA_AMD_MEMORY_POOL_INFO_SEGMENT,
            &mut segment as *mut _ as *mut c_void,
        );
        if segment != hsa_amd_segment_t_HSA_AMD_SEGMENT_GLOBAL {
            return hsa_status_t_HSA_STATUS_SUCCESS;
        }
        let mut allowed: bool = false;
        hsa_amd_memory_pool_get_info(
            pool,
            hsa_amd_memory_pool_info_t_HSA_AMD_MEMORY_POOL_INFO_RUNTIME_ALLOC_ALLOWED,
            &mut allowed as *mut _ as *mut c_void,
        );
        if !allowed {
            return hsa_status_t_HSA_STATUS_SUCCESS;
        }
        let mut flags: u32 = 0;
        hsa_amd_memory_pool_get_info(
            pool,
            hsa_amd_memory_pool_info_t_HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS,
            &mut flags as *mut _ as *mut c_void,
        );
        let kernarg = flags
            & (hsa_amd_memory_pool_global_flag_s_HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT
                as u32)
            != 0;
        let coarse = flags
            & (hsa_amd_memory_pool_global_flag_s_HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED
                as u32)
            != 0;
        let matches = match ctx.kind {
            PoolKind::Kernarg => kernarg,
            PoolKind::DeviceCoarse => coarse && !kernarg,
        };
        if matches {
            ctx.found = Some(pool);
            return hsa_status_t_HSA_STATUS_INFO_BREAK;
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx { kind, found: None };
    hsa_amd_agent_iterate_memory_pools(agent, Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.found
        .ok_or_else(|| ReplayError::Executor("no suitable memory pool".into()))
}

unsafe fn symbol_kernel_object(
    exec: hsa_executable_t,
    agent: hsa_agent_t,
    symbol: &str,
) -> Option<u64> {
    let cname = CString::new(symbol).ok()?;
    let mut sym = hsa_executable_symbol_t { handle: 0 };
    let st = hsa_executable_get_symbol_by_name(exec, cname.as_ptr(), &agent, &mut sym);
    if st != hsa_status_t_HSA_STATUS_SUCCESS {
        return None;
    }
    let mut ko: u64 = 0;
    let st = hsa_executable_symbol_get_info(
        sym,
        hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
        &mut ko as *mut _ as *mut c_void,
    );
    if st == hsa_status_t_HSA_STATUS_SUCCESS && ko != 0 {
        Some(ko)
    } else {
        None
    }
}

/// Enumerate every kernel `(symbol_name, kernel_object)` the executable exposes
/// on `agent`. Used to decide whether a name-less resolution is unambiguous.
unsafe fn all_kernel_objects(exec: hsa_executable_t, agent: hsa_agent_t) -> Vec<(String, u64)> {
    struct Ctx {
        out: Vec<(String, u64)>,
    }
    unsafe extern "C" fn cb(
        _exec: hsa_executable_t,
        _agent: hsa_agent_t,
        sym: hsa_executable_symbol_t,
        data: *mut c_void,
    ) -> hsa_status_t {
        let ctx = &mut *(data as *mut Ctx);
        let mut kind: hsa_symbol_kind_t = 0;
        hsa_executable_symbol_get_info(
            sym,
            hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_TYPE,
            &mut kind as *mut _ as *mut c_void,
        );
        if kind == hsa_symbol_kind_t_HSA_SYMBOL_KIND_KERNEL {
            let mut ko: u64 = 0;
            hsa_executable_symbol_get_info(
                sym,
                hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT,
                &mut ko as *mut _ as *mut c_void,
            );
            if ko != 0 {
                ctx.out.push((symbol_name(sym).unwrap_or_default(), ko));
            }
        }
        hsa_status_t_HSA_STATUS_SUCCESS
    }
    let mut ctx = Ctx { out: Vec::new() };
    hsa_executable_iterate_agent_symbols(exec, agent, Some(cb), &mut ctx as *mut _ as *mut c_void);
    ctx.out
}

/// Read an executable symbol's name.
unsafe fn symbol_name(sym: hsa_executable_symbol_t) -> Option<String> {
    let mut len: u32 = 0;
    if hsa_executable_symbol_get_info(
        sym,
        hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_NAME_LENGTH,
        &mut len as *mut _ as *mut c_void,
    ) != hsa_status_t_HSA_STATUS_SUCCESS
        || len == 0
    {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    if hsa_executable_symbol_get_info(
        sym,
        hsa_executable_symbol_info_t_HSA_EXECUTABLE_SYMBOL_INFO_NAME,
        buf.as_mut_ptr() as *mut c_void,
    ) != hsa_status_t_HSA_STATUS_SUCCESS
    {
        return None;
    }
    String::from_utf8(buf).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ReplayExecutor;

    // Regression test for kernarg-pool discovery: AMD exposes the KERNARG pool on
    // the CPU agent, not the GPU agent. Before the fix this failed with
    // "no suitable memory pool". Requires a ROCm GPU (run with --features hsa-exec).
    #[test]
    fn executor_init_finds_device_and_kernarg_pools() {
        let exec = HsaExecutor::new();
        assert!(
            exec.is_ok(),
            "HsaExecutor::new() should resolve both device and kernarg pools, got: {:?}",
            exec.err()
        );
    }

    // End-to-end device memory roundtrip through the same pool + async-copy path the
    // replayer uses for staging inputs and reading back outputs. Asserts the bytes
    // written to device memory read back bitwise-identical.
    #[test]
    fn device_memory_roundtrip_is_bitwise_identical() {
        let mut exec = HsaExecutor::new().expect("init executor");
        let expected: Vec<u8> = (0..4096u32)
            .map(|i| i.wrapping_mul(2_654_435_761) as u8)
            .collect();
        let va = exec
            .alloc(0, expected.len() as u64)
            .expect("alloc device buffer");
        exec.write(va, &expected).expect("write host->device");
        let got = exec
            .read(va, expected.len() as u64)
            .expect("read device->host");
        assert_eq!(got, expected, "device roundtrip must be bitwise-identical");
    }
}
