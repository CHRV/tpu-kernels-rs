//! Compiled programs.

use std::ptr;
use std::rc::Rc;

use tpu_pjrt_sys as sys;

use crate::buffer::Buffer;
use crate::client::ClientInner;
use crate::error::{Error, Result};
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
        let num_args = arguments
            .first()
            .ok_or_else(|| Error::InvalidArguments("at least one replica is required".into()))?
            .len();
        if arguments.iter().any(|list| list.len() != num_args) {
            return Err(Error::InvalidArguments("replicas must have equal argument counts".into()));
        }
        if donated.iter().any(|&i| i >= num_args) {
            return Err(Error::InvalidArguments("donated argument index is out of range".into()));
        }
        if arguments.iter().flatten().any(|b| !b.belongs_to(&self.client)) {
            return Err(Error::InvalidArguments("buffer belongs to another PJRT client".into()));
        }
        let plugin = &self.client.plugin.inner;
        let num_outputs = self.num_outputs()?;
        let devices = arguments.len();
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

#[cfg(all(test, unix))]
mod tests {
    use std::cell::RefCell;

    use super::*;
    use crate::plugin::{Plugin, PluginInner};

    #[derive(Default)]
    struct Calls {
        executed: usize,
        waited: Vec<usize>,
        events_destroyed: usize,
        buffers_destroyed: usize,
        errors_destroyed: usize,
        fail_first: bool,
    }
    thread_local! { static CALLS: RefCell<Calls> = RefCell::new(Calls::default()); }

    unsafe extern "C" fn get_executable(
        _: *mut sys::PJRT_LoadedExecutable_GetExecutable_Args,
    ) -> *mut sys::PJRT_Error {
        ptr::null_mut()
    }
    unsafe extern "C" fn num_outputs(
        args: *mut sys::PJRT_Executable_NumOutputs_Args,
    ) -> *mut sys::PJRT_Error {
        // SAFETY: The wrapper supplies a live, exclusive argument struct.
        unsafe {
            (*args).num_outputs = 1;
        }
        ptr::null_mut()
    }
    unsafe extern "C" fn destroy_executable(
        _: *mut sys::PJRT_Executable_Destroy_Args,
    ) -> *mut sys::PJRT_Error {
        ptr::null_mut()
    }
    unsafe extern "C" fn execute(
        args: *mut sys::PJRT_LoadedExecutable_Execute_Args,
    ) -> *mut sys::PJRT_Error {
        CALLS.with(|c| c.borrow_mut().executed += 1);
        // SAFETY: The wrapper allocates one output list and event per
        // replica. Mock handles are only compared or destroyed, never read.
        unsafe {
            let args = &mut *args;
            for r in 0..args.num_devices {
                *(*args.output_lists.add(r)) = ptr::without_provenance_mut(r + 1);
                *args.device_complete_events.add(r) = ptr::without_provenance_mut(r + 1);
            }
        }
        ptr::null_mut()
    }
    unsafe extern "C" fn wait(args: *mut sys::PJRT_Event_Await_Args) -> *mut sys::PJRT_Error {
        // SAFETY: The wrapper supplies a live argument struct.
        let event = unsafe { (*args).event.addr() };
        let fail = CALLS.with(|c| {
            let mut c = c.borrow_mut();
            c.waited.push(event);
            c.fail_first && event == 1
        });
        if fail { ptr::without_provenance_mut(1) } else { ptr::null_mut() }
    }
    unsafe extern "C" fn destroy_event(
        _: *mut sys::PJRT_Event_Destroy_Args,
    ) -> *mut sys::PJRT_Error {
        CALLS.with(|c| c.borrow_mut().events_destroyed += 1);
        ptr::null_mut()
    }
    unsafe extern "C" fn destroy_buffer(
        _: *mut sys::PJRT_Buffer_Destroy_Args,
    ) -> *mut sys::PJRT_Error {
        CALLS.with(|c| c.borrow_mut().buffers_destroyed += 1);
        ptr::null_mut()
    }
    unsafe extern "C" fn destroy_error(_: *mut sys::PJRT_Error_Destroy_Args) {
        CALLS.with(|c| c.borrow_mut().errors_destroyed += 1);
    }

    fn executable() -> LoadedExecutable {
        CALLS.with(|c| *c.borrow_mut() = Calls::default());
        let api = sys::PJRT_Api {
            PJRT_LoadedExecutable_GetExecutable: Some(get_executable),
            PJRT_Executable_NumOutputs: Some(num_outputs),
            PJRT_Executable_Destroy: Some(destroy_executable),
            PJRT_LoadedExecutable_Execute: Some(execute),
            PJRT_Event_Await: Some(wait),
            PJRT_Event_Destroy: Some(destroy_event),
            PJRT_Buffer_Destroy: Some(destroy_buffer),
            PJRT_Error_Destroy: Some(destroy_error),
            ..Default::default()
        };
        // The fake C API is Rust code in this process; this handle keeps
        // the containing process image loaded just as a real plugin does.
        let plugin = Plugin {
            inner: Rc::new(PluginInner {
                api,
                _library: libloading::os::unix::Library::this().into(),
            }),
        };
        LoadedExecutable::new(
            Rc::new(ClientInner { plugin, raw: ptr::null_mut() }),
            ptr::null_mut(),
        )
    }

    #[test]
    fn malformed_lists_are_rejected_before_any_native_execution() {
        let exe = executable();
        let buffer = Buffer::new(exe.client.clone(), ptr::null_mut());
        for lists in [vec![], vec![vec![&buffer], vec![]], vec![vec![], vec![&buffer]]] {
            assert!(matches!(exe.execute_replicated(&lists), Err(Error::InvalidArguments(_))));
        }
        assert!(matches!(
            exe.execute_donating(&[vec![&buffer]], &[1]),
            Err(Error::InvalidArguments(_))
        ));
        CALLS.with(|c| assert_eq!(c.borrow().executed, 0));
    }

    #[test]
    fn buffers_from_another_client_are_rejected() {
        let exe = executable();
        let other = executable();
        let buffer = Buffer::new(other.client.clone(), ptr::null_mut());
        assert!(matches!(exe.execute(&[&buffer]), Err(Error::InvalidArguments(_))));
        CALLS.with(|c| assert_eq!(c.borrow().executed, 0));
    }

    #[test]
    fn outputs_and_events_are_released_on_success_and_failure() {
        for fail in [false, true] {
            let exe = executable();
            CALLS.with(|c| c.borrow_mut().fail_first = fail);
            let result = exe.execute_replicated(&[vec![], vec![]]);
            assert_eq!(result.is_err(), fail);
            if fail {
                assert!(matches!(&result, Err(Error::Pjrt { function: "PJRT_Event_Await", .. })));
            }
            drop(result);
            CALLS.with(|c| {
                let c = c.borrow();
                assert_eq!(c.executed, 1);
                assert_eq!(c.waited, [1, 2]);
                assert_eq!(c.events_destroyed, 2);
                assert_eq!(c.buffers_destroyed, 2);
                assert_eq!(c.errors_destroyed, usize::from(fail));
            });
        }
    }
}
