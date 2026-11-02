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

    /// The compiled program as bytes, for [`crate::Client::deserialize`]
    /// (a compilation cache).
    pub fn serialize(&self) -> Result<Vec<u8>> {
        let plugin = &self.client.plugin.inner;
        let mut get_args = sys::PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: sys::PJRT_LoadedExecutable_GetExecutable_Args_STRUCT_SIZE as usize,
            loaded_executable: self.raw,
            ..Default::default()
        };
        pjrt_call!(plugin, PJRT_LoadedExecutable_GetExecutable, &mut get_args)?;
        let executable = get_args.executable;
        let mut args = sys::PJRT_Executable_Serialize_Args {
            struct_size: sys::PJRT_Executable_Serialize_Args_STRUCT_SIZE as usize,
            executable,
            ..Default::default()
        };
        let serialized = pjrt_call!(plugin, PJRT_Executable_Serialize, &mut args).map(|()| {
            if args.serialized_bytes.is_null() {
                return Vec::new();
            }
            // SAFETY: On success `serialized_bytes` points to
            // `serialized_bytes_size` bytes owned by `serialized_executable`,
            // which is only freed by its deleter below.
            unsafe {
                std::slice::from_raw_parts(
                    args.serialized_bytes.cast::<u8>(),
                    args.serialized_bytes_size,
                )
            }
            .to_vec()
        });
        if let Some(deleter) = args.serialized_executable_deleter {
            // SAFETY: The deleter is the plugin's own, called once on the
            // object it returned; the bytes were copied out above.
            unsafe { deleter(args.serialized_executable) };
        }
        // The executable returned by `GetExecutable` is owned by the caller.
        let mut destroy_args = sys::PJRT_Executable_Destroy_Args {
            struct_size: sys::PJRT_Executable_Destroy_Args_STRUCT_SIZE as usize,
            executable,
            ..Default::default()
        };
        let destroyed = pjrt_call!(plugin, PJRT_Executable_Destroy, &mut destroy_args);
        let serialized = serialized?;
        destroyed?;
        Ok(serialized)
    }

    /// Runs the program on its single device and waits for completion.
    pub fn execute(&self, arguments: &[&Buffer]) -> Result<Vec<Buffer>> {
        let mut outputs = self.execute_replicated(&[arguments.to_vec()])?;
        Ok(outputs.remove(0))
    }

    /// Runs the program on `arguments.len()` devices, one replica each:
    /// `arguments[r]` are the buffers of replica `r`, which must live on that
    /// replica's device. Returns the outputs of every replica, after all of
    /// them completed. No argument is donated: an output aliased to an input
    /// gets a copy of it.
    pub fn execute_replicated(&self, arguments: &[Vec<&Buffer>]) -> Result<Vec<Vec<Buffer>>> {
        self.execute_donating(arguments, &[])
    }

    /// Like [`Self::execute_replicated`], but the arguments at the positions
    /// in `donated` give their memory to the outputs aliased to them, which
    /// avoids a copy. A donated buffer is deleted by the execution: the
    /// caller must not use it afterwards (PJRT reports an error if it does).
    pub fn execute_donating(
        &self,
        arguments: &[Vec<&Buffer>],
        donated: &[usize],
    ) -> Result<Vec<Vec<Buffer>>> {
        let plugin = &self.client.plugin.inner;
        let num_outputs = self.num_outputs()?;
        let devices = arguments.len();
        let num_args = arguments.first().map_or(0, Vec::len);
        let argument_ptrs: Vec<Vec<*mut sys::PJRT_Buffer>> =
            arguments.iter().map(|list| list.iter().map(|b| b.raw).collect()).collect();
        let argument_lists: Vec<*const *mut sys::PJRT_Buffer> =
            argument_ptrs.iter().map(|list| list.as_ptr()).collect();
        let mut outputs: Vec<Vec<*mut sys::PJRT_Buffer>> =
            vec![vec![ptr::null_mut(); num_outputs]; devices];
        let output_lists: Vec<*mut *mut sys::PJRT_Buffer> =
            outputs.iter_mut().map(|list| list.as_mut_ptr()).collect();
        let mut complete_events: Vec<*mut sys::PJRT_Event> = vec![ptr::null_mut(); devices];
        // PJRT donates every aliased argument unless told otherwise.
        let kept: Vec<i64> =
            (0..num_args).filter(|i| !donated.contains(i)).map(|i| i as i64).collect();
        let mut options = sys::PJRT_ExecuteOptions {
            struct_size: sys::PJRT_ExecuteOptions_STRUCT_SIZE as usize,
            non_donatable_input_indices: kept.as_ptr(),
            num_non_donatable_input_indices: kept.len(),
            ..Default::default()
        };
        let mut args = sys::PJRT_LoadedExecutable_Execute_Args {
            struct_size: sys::PJRT_LoadedExecutable_Execute_Args_STRUCT_SIZE as usize,
            executable: self.raw,
            options: &mut options,
            argument_lists: argument_lists.as_ptr(),
            num_devices: devices,
            num_args,
            output_lists: output_lists.as_ptr(),
            device_complete_events: complete_events.as_mut_ptr(),
            ..Default::default()
        };
        pjrt_call!(plugin, PJRT_LoadedExecutable_Execute, &mut args)?;
        // Take ownership of the outputs first so they are freed even if the
        // execution reports an error.
        let outputs: Vec<Vec<Buffer>> = outputs
            .into_iter()
            .map(|list| list.into_iter().map(|raw| Buffer::new(self.client.clone(), raw)).collect())
            .collect();
        let mut result = Ok(());
        for event in complete_events {
            // Wait for every replica, even after a failure.
            let waited = plugin.await_event(event);
            result = result.and(waited);
        }
        result?;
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
