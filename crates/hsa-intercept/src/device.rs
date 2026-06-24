//! HSA-backed implementation of `capture_core::DeviceMemory`.
//!
//! Reads device memory by locking the host destination so the GPU agent can
//! write to it, issuing an async D2H copy, and waiting on a completion signal.
//! This is the "capture-run" path: it is intentionally synchronous (it perturbs
//! timing), which is fine because perf is measured during replay, not capture.

use std::os::raw::c_void;
use std::ptr;

use capture_core::{CaptureError, DeviceMemory};
use hsa_sys::*;

/// The subset of HSA function pointers needed to snapshot device memory and to
/// wait for dispatch completion. All are plain C function pointers (Copy + Send
/// + Sync), captured from the API table during `OnLoad`.
#[derive(Clone, Copy)]
pub struct CopyOps {
    pub async_copy: unsafe extern "C" fn(
        *mut c_void,
        hsa_agent_t,
        *const c_void,
        hsa_agent_t,
        usize,
        u32,
        *const hsa_signal_t,
        hsa_signal_t,
    ) -> hsa_status_t,
    pub signal_create:
        unsafe extern "C" fn(hsa_signal_value_t, u32, *const hsa_agent_t, *mut hsa_signal_t) -> hsa_status_t,
    pub signal_destroy: unsafe extern "C" fn(hsa_signal_t) -> hsa_status_t,
    pub signal_load_relaxed: unsafe extern "C" fn(hsa_signal_t) -> hsa_signal_value_t,
    pub signal_wait_scacquire: unsafe extern "C" fn(
        hsa_signal_t,
        hsa_signal_condition_t,
        hsa_signal_value_t,
        u64,
        hsa_wait_state_t,
    ) -> hsa_signal_value_t,
    pub memory_lock:
        unsafe extern "C" fn(*mut c_void, usize, *mut hsa_agent_t, i32, *mut *mut c_void) -> hsa_status_t,
    pub memory_unlock: unsafe extern "C" fn(*mut c_void) -> hsa_status_t,
}

#[derive(Clone, Copy)]
pub struct HsaDeviceMemory {
    pub agent: hsa_agent_t,
    pub ops: CopyOps,
}

// Raw fn pointers + the agent handle (a u64) are safe to share across threads.
unsafe impl Send for HsaDeviceMemory {}
unsafe impl Sync for HsaDeviceMemory {}

impl HsaDeviceMemory {
    /// Block until the dispatch that owns `signal` has completed (its value has
    /// dropped below the value observed now). Does not modify the signal.
    pub fn wait_completion(&self, signal: hsa_signal_t) {
        if signal.handle == 0 {
            return;
        }
        unsafe {
            let current = (self.ops.signal_load_relaxed)(signal);
            (self.ops.signal_wait_scacquire)(
                signal,
                hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
                current,
                u64::MAX,
                hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
            );
        }
    }
}

impl DeviceMemory for HsaDeviceMemory {
    fn read(&self, va: u64, out: &mut [u8]) -> Result<(), CaptureError> {
        if out.is_empty() {
            return Ok(());
        }
        unsafe {
            let host = out.as_mut_ptr() as *mut c_void;
            let mut agent = self.agent;
            let mut locked: *mut c_void = ptr::null_mut();
            let st = (self.ops.memory_lock)(host, out.len(), &mut agent as *mut _, 1, &mut locked);
            if st != hsa_status_t_HSA_STATUS_SUCCESS {
                return Err(CaptureError::Device(format!("memory_lock failed: {st}")));
            }

            let mut signal = hsa_signal_t { handle: 0 };
            let st = (self.ops.signal_create)(1, 0, ptr::null(), &mut signal);
            if st != hsa_status_t_HSA_STATUS_SUCCESS {
                let _ = (self.ops.memory_unlock)(host);
                return Err(CaptureError::Device(format!("signal_create failed: {st}")));
            }

            let st = (self.ops.async_copy)(
                locked,
                self.agent,
                va as *const c_void,
                self.agent,
                out.len(),
                0,
                ptr::null(),
                signal,
            );
            let copy_ok = st == hsa_status_t_HSA_STATUS_SUCCESS;
            if copy_ok {
                (self.ops.signal_wait_scacquire)(
                    signal,
                    hsa_signal_condition_t_HSA_SIGNAL_CONDITION_LT,
                    1,
                    u64::MAX,
                    hsa_wait_state_t_HSA_WAIT_STATE_BLOCKED,
                );
            }

            let _ = (self.ops.signal_destroy)(signal);
            let _ = (self.ops.memory_unlock)(host);

            if !copy_ok {
                return Err(CaptureError::Device(format!("async_copy failed: {st}")));
            }
        }
        Ok(())
    }
}
