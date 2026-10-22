//! Compiled programs.

use std::ptr;
use std::rc::Rc;

use tpu_pjrt_sys as sys;

use crate::buffer::Buffer;
use crate::client::ClientInner;
use crate::error::Result;
use crate::plugin::pjrt_call;

/// A program compiled and loaded on the client's devices.
pub struct LoadedExecutable {
    client: Rc<ClientInner>,
    raw: *mut sys::PJRT_LoadedExecutable,
}

impl LoadedExecutable {
    pub(crate) fn new(client: Rc<ClientInner>, raw: *mut sys::PJRT_LoadedExecutable) -> Self {
        Self { client, raw }
    }

    /// Number of outputs of the program.
    pub fn num_outputs(&self) -> Result<usize> {
        let plugin = &self.client.plugin.inner;
        let mut get_args = sys::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: sys::PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE as usize,
            loaded_executable: self.raw,
            ..Default::default()
        };
        pjrt_call!(plugin, PJRT_LoadedExecutable_GetExecutable, &mut get_args)?;
        let executable = get_args.executable;
        let mut num_args = sys::PJRT_Executable_NumOutputs_Args {
            struct_size: sys::PJRT_Executable_NumOutputs_Args_STRUCT_SIZE as usize,
            executable,
            ..Default::default()
        };
        let counted = pjrt_call!(plugin, PJRT_Executable_NumOutputs, &mut num_args);
        // The executable returned by `GetExecutable` is owned by the caller.
        let mut destroy_args = sys::PJRT_Executable_Destroy_Args {
            struct_size: sys::PJRT_Executable_Destroy_Args_STRUCT_SIZE as usize,
            executable,
            ..Default::default()
        };
        let destroyed = pjrt_call!(plugin, PJRT_Executable_Destroy, &mut destroy_args);
        counted.and(destroyed)?;
        Ok(num_args.num_outputs)
    }

    /// Runs the program on its single device and waits for completion.
    pub fn execute(&self, arguments: &[&Buffer]) -> Result<Vec<Buffer>> {
        let plugin = &self.client.plugin.inner;
        let num_outputs = self.num_outputs()?;
        let argument_ptrs: Vec<*mut sys::PJRT_Buffer> = arguments.iter().map(|b| b.raw).collect();
        let argument_lists: [*const *mut sys::PJRT_Buffer; 1] = [argument_ptrs.as_ptr()];
        let mut outputs: Vec<*mut sys::PJRT_Buffer> = vec![ptr::null_mut(); num_outputs];
        let output_lists: [*mut *mut sys::PJRT_Buffer; 1] = [outputs.as_mut_ptr()];
        let mut complete_events: [*mut sys::PJRT_Event; 1] = [ptr::null_mut()];
        let mut options = sys::PJRT_ExecuteOptions {
            struct_size: sys::PJRT_ExecuteOptions_STRUCT_SIZE as usize,
            ..Default::default()
        };
        let mut args = sys::PJRT_LoadedExecutable_Execute_Args {
            struct_size: sys::PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE as usize,
            executable: self.raw,
            options: &mut options,
            argument_lists: argument_lists.as_ptr(),
            num_devices: 1,
            num_args: arguments.len(),
            output_lists: output_lists.as_ptr(),
            device_complete_events: complete_events.as_mut_ptr(),
            ..Default::default()
        };
        pjrt_call!(plugin, PJRT_LoadedExecutable_Execute, &mut args)?;
        // Take ownership of the outputs first so they are freed even if the
        // execution reports an error.
        let outputs: Vec<Buffer> =
            outputs.into_iter().map(|raw| Buffer::new(self.client.clone(), raw)).collect();
        plugin.await_event(complete_events[0])?;
        Ok(outputs)
    }
}

impl Drop for LoadedExecutable {
    fn drop(&mut self) {
        let mut args = sys::PJRT_LoadedExecutable_Destroy_Args {
            struct_size: sys::PJRT_LoadedExecutable_Destroy_Args_STRUCT_SIZE as usize,
            executable: self.raw,
            ..Default::default()
        };
        // Errors cannot be reported from `drop`.
        let _ = (|| -> Result<()> {
            pjrt_call!(&self.client.plugin.inner, PJRT_LoadedExecutable_Destroy, &mut args)
        })();
    }
}
