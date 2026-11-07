//! Optional PJRT profiler extension. Output is a serialized XSpace protobuf.
use crate::{Error, Plugin, Result};
use std::mem::{offset_of, size_of};
use std::ptr::{self, NonNull};
use tpu_pjrt_sys as sys;

/// A running device trace. Wait for outstanding device work before calling `finish`.
/// Dropping a session stops and destroys it without saving the trace.
pub struct Profiler {
    _plugin: Plugin,
    api: sys::PLUGIN_Profiler_Api,
    handle: NonNull<sys::PLUGIN_Profiler>,
    running: bool,
}

impl Plugin {
    /// Start a TPU device trace using the plugin profiler extension, if present.
    /// `options` is a serialized tensorflow ProfileOptions protobuf. See
    /// [`Profiler::default_options`] for a device trace configuration.
    pub fn start_profiler(&self, options: &[u8]) -> Result<Profiler> {
        let mut current = self.inner.api().extension_start;
        let mut seen = std::collections::HashSet::new();
        while !current.is_null() {
            if !seen.insert(current as usize) {
                return Err(Error::IncompatibleApi("cycle in PJRT extension chain".into()));
            }
            // SAFETY: Extension chain pointers and their declared sizes are provided by
            // the live PJRT plugin; the plugin remains loaded through `self`.
            let base = unsafe { &*current };
            if base.struct_size < sys::PJRT_Extension_Base_STRUCT_SIZE as usize {
                return Err(Error::IncompatibleApi("truncated PJRT extension header".into()));
            }
            if base.type_ == sys::PJRT_Extension_Type::PJRT_Extension_Type_Profiler {
                let needed = offset_of!(sys::PJRT_Profiler_Extension, profiler_api)
                    + size_of::<*mut sys::PLUGIN_Profiler_Api>();
                if base.struct_size < needed {
                    return Err(Error::IncompatibleApi("truncated PJRT profiler extension".into()));
                }
                // SAFETY: The extension's size covers its profiler_api field.
                let raw = unsafe { (*current.cast::<sys::PJRT_Profiler_Extension>()).profiler_api };
                return Profiler::create(self.clone(), raw, options);
            }
            current = base.next;
        }
        Err(Error::MissingFunction("PJRT profiler extension"))
    }
}

impl Profiler {
    /// Serialized ProfileOptions: version 1, TPU device, host level 2 and
    /// device level 1. This is not a host TraceMe collector.
    pub fn default_options() -> &'static [u8] {
        &[0x10, 2, 0x18, 1, 0x28, 1, 0x30, 3]
    }

    /// Like the default, with `tpu_trace_mode = TRACE_COMPUTE_AND_SYNC`.
    /// This requests compute and synchronization events; plugin support and
    /// overhead depend on the libtpu version and TPU generation.
    pub fn compute_and_sync_options() -> Vec<u8> {
        let key = b"tpu_trace_mode";
        let value = b"TRACE_COMPUTE_AND_SYNC";
        // ProfileOptions.advanced_configuration (field 12) is a map. Its
        // entry contains key (1) and AdvancedConfigValue.string_value (2/1).
        let mut entry = vec![0x0a, key.len() as u8];
        entry.extend_from_slice(key);
        entry.extend_from_slice(&[0x12, (value.len() + 2) as u8, 0x0a, value.len() as u8]);
        entry.extend_from_slice(value);
        let mut result = Self::default_options().to_vec();
        result.extend_from_slice(&[0x62, entry.len() as u8]);
        result.extend_from_slice(&entry);
        result
    }

    fn create(plugin: Plugin, raw: *mut sys::PLUGIN_Profiler_Api, options: &[u8]) -> Result<Self> {
        if raw.is_null() {
            return Err(Error::MissingFunction("profiler API"));
        }
        // SAFETY: A non-null profiler table supplied by the plugin has a size field.
        let size = unsafe { raw.cast::<usize>().read() };
        let needed = offset_of!(sys::PLUGIN_Profiler_Api, collect_data)
            + size_of::<sys::PLUGIN_Profiler_CollectData>();
        if size < needed {
            return Err(Error::IncompatibleApi(format!(
                "profiler table has {size} bytes; needs {needed}"
            )));
        }
        let mut api = sys::PLUGIN_Profiler_Api::default();
        // SAFETY: Copy only the known complete prefix ending at collect_data.
        unsafe {
            ptr::copy_nonoverlapping(
                raw.cast::<u8>(),
                (&mut api as *mut sys::PLUGIN_Profiler_Api).cast(),
                needed,
            )
        };
        for (name, present) in [
            ("profiler.error_destroy", api.error_destroy.is_some()),
            ("profiler.error_message", api.error_message.is_some()),
            ("profiler.create", api.create.is_some()),
            ("profiler.destroy", api.destroy.is_some()),
            ("profiler.start", api.start.is_some()),
            ("profiler.stop", api.stop.is_some()),
            ("profiler.collect_data", api.collect_data.is_some()),
        ] {
            if !present {
                return Err(Error::MissingFunction(name));
            }
        }
        let mut args = sys::PLUGIN_Profiler_Create_Args {
            struct_size: sys::PLUGIN_Profiler_Create_Args_STRUCT_SIZE as usize,
            options: options.as_ptr().cast(),
            options_size: options.len(),
            ..Default::default()
        };
        // SAFETY: Function was validated; options and args live for the call.
        let create = api.create.ok_or(Error::MissingFunction("profiler.create"))?;
        // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
        let err = unsafe { create(&mut args) };
        check(&api, err, "profiler.create")?;
        let handle = NonNull::new(args.profiler)
            .ok_or_else(|| Error::IncompatibleApi("profiler create returned null".into()))?;
        let mut result = Self { _plugin: plugin, api, handle, running: false };
        let mut start = sys::PLUGIN_Profiler_Start_Args {
            struct_size: sys::PLUGIN_Profiler_Start_Args_STRUCT_SIZE as usize,
            profiler: handle.as_ptr(),
        };
        // SAFETY: The handle is live and the callback is validated.
        let start_fn = result.api.start.ok_or(Error::MissingFunction("profiler.start"))?;
        // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
        let err = unsafe { start_fn(&mut start) };
        check(&result.api, err, "profiler.start")?;
        result.running = true;
        Ok(result)
    }

    /// Stop tracing and return the serialized XSpace. All device work to be
    /// included must have completed before this call.
    pub fn finish(self) -> Result<Vec<u8>> {
        self.finish_with_libtpu_terminator(false)
    }

    /// Finish a trace from libtpu, whose plugin-owned buffer includes a NUL terminator.
    pub fn finish_libtpu(self) -> Result<Vec<u8>> {
        self.finish_with_libtpu_terminator(true)
    }

    fn finish_with_libtpu_terminator(mut self, strip_terminator: bool) -> Result<Vec<u8>> {
        self.stop()?;
        let mut args = sys::PLUGIN_Profiler_CollectData_Args {
            struct_size: sys::PLUGIN_Profiler_CollectData_Args_STRUCT_SIZE as usize,
            profiler: self.handle.as_ptr(),
            ..Default::default()
        };
        // SAFETY: The profiler is stopped and live; first call queries size.
        let collect =
            self.api.collect_data.ok_or(Error::MissingFunction("profiler.collect_data"))?;
        // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
        let err = unsafe { collect(&mut args) };
        check(&self.api, err, "profiler.collect_data")?;
        if args.buffer_size_in_bytes > isize::MAX as usize {
            return Err(Error::IncompatibleApi("profile is too large".into()));
        }
        // OpenXLA's implementation returns plugin-owned bytes on the first
        // call, despite the header also describing a two-call protocol. Its
        // buffer has a trailing NUL which is not part of the protobuf.
        if !args.buffer.is_null() {
            // SAFETY: The plugin returns this many readable bytes, valid until
            // the profiler is destroyed. Copy before dropping the handle.
            let mut bytes = unsafe {
                std::slice::from_raw_parts(args.buffer, args.buffer_size_in_bytes).to_vec()
            };
            if strip_terminator && bytes.last() == Some(&0) {
                bytes.pop();
            }
            return Ok(bytes);
        }
        let mut bytes = vec![0u8; args.buffer_size_in_bytes];
        if !bytes.is_empty() {
            args.buffer = bytes.as_mut_ptr();
            // SAFETY: Buffer is allocated to the size returned by the first call.
            // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
            let err = unsafe { collect(&mut args) };
            check(&self.api, err, "profiler.collect_data")?;
            if args.buffer_size_in_bytes > bytes.len() {
                return Err(Error::IncompatibleApi("profiler returned an oversized trace".into()));
            }
            bytes.truncate(args.buffer_size_in_bytes);
        }
        Ok(bytes)
    }
    fn stop(&mut self) -> Result<()> {
        if self.running {
            let mut args = sys::PLUGIN_Profiler_Stop_Args {
                struct_size: sys::PLUGIN_Profiler_Stop_Args_STRUCT_SIZE as usize,
                profiler: self.handle.as_ptr(),
            };
            // SAFETY: Profiler handle is live; stop is called at most once.
            let stop = self.api.stop.ok_or(Error::MissingFunction("profiler.stop"))?;
            // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
            let err = unsafe { stop(&mut args) };
            self.running = false;
            check(&self.api, err, "profiler.stop")?;
        }
        Ok(())
    }
}
impl Drop for Profiler {
    fn drop(&mut self) {
        let _ = self.stop();
        let mut args = sys::PLUGIN_Profiler_Destroy_Args {
            struct_size: sys::PLUGIN_Profiler_Destroy_Args_STRUCT_SIZE as usize,
            profiler: self.handle.as_ptr(),
        };
        // SAFETY: The owned handle is destroyed once, while the plugin is loaded.
        if let Some(destroy) = self.api.destroy {
            // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
            let err = unsafe { destroy(&mut args) };
            let _ = check(&self.api, err, "profiler.destroy");
        }
    }
}
fn check(
    api: &sys::PLUGIN_Profiler_Api,
    err: *mut sys::PLUGIN_Profiler_Error,
    function: &'static str,
) -> Result<()> {
    if err.is_null() {
        return Ok(());
    }
    let mut args = sys::PLUGIN_Profiler_Error_Message_Args {
        struct_size: sys::PLUGIN_Profiler_Error_Message_Args_STRUCT_SIZE as usize,
        error: err,
        ..Default::default()
    };
    // SAFETY: The plugin returned a live error and message callback exists.
    let message_fn = api.error_message.ok_or(Error::MissingFunction("profiler.error_message"))?;
    // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
    unsafe { message_fn(&mut args) };
    let message = if args.message.is_null() {
        String::new()
    } else {
        // SAFETY: Message remains valid until error_destroy, called below.
        String::from_utf8_lossy(unsafe {
            std::slice::from_raw_parts(args.message.cast::<u8>(), args.message_size)
        })
        .into_owned()
    };
    let mut destroy = sys::PLUGIN_Profiler_Error_Destroy_Args {
        struct_size: sys::PLUGIN_Profiler_Error_Destroy_Args_STRUCT_SIZE as usize,
        error: err,
        ..Default::default()
    };
    // SAFETY: This error is destroyed exactly once while the plugin is alive.
    let destroy_fn = api.error_destroy.ok_or(Error::MissingFunction("profiler.error_destroy"))?;
    // SAFETY: The validated callback receives live, initialized plugin-owned arguments.
    unsafe { destroy_fn(&mut destroy) };
    Err(Error::Profiler { function, message })
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::plugin::PluginInner;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static STOPS: AtomicUsize = AtomicUsize::new(0);
    static DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static OWNED_BUFFER: AtomicUsize = AtomicUsize::new(0);
    static TRACE: [u8; 3] = [0x0a, 0, 0];
    unsafe extern "C" fn error_destroy(_: *mut sys::PLUGIN_Profiler_Error_Destroy_Args) {}
    unsafe extern "C" fn error_message(_: *mut sys::PLUGIN_Profiler_Error_Message_Args) {}
    unsafe extern "C" fn create(
        a: *mut sys::PLUGIN_Profiler_Create_Args,
    ) -> *mut sys::PLUGIN_Profiler_Error {
        // SAFETY: The caller provides a writable initialized argument.
        unsafe {
            (*a).profiler = NonNull::<sys::PLUGIN_Profiler>::dangling().as_ptr();
        }
        ptr::null_mut()
    }
    unsafe extern "C" fn start(
        _: *mut sys::PLUGIN_Profiler_Start_Args,
    ) -> *mut sys::PLUGIN_Profiler_Error {
        ptr::null_mut()
    }
    unsafe extern "C" fn stop(
        _: *mut sys::PLUGIN_Profiler_Stop_Args,
    ) -> *mut sys::PLUGIN_Profiler_Error {
        STOPS.fetch_add(1, Ordering::SeqCst);
        ptr::null_mut()
    }
    unsafe extern "C" fn destroy(
        _: *mut sys::PLUGIN_Profiler_Destroy_Args,
    ) -> *mut sys::PLUGIN_Profiler_Error {
        DESTROYS.fetch_add(1, Ordering::SeqCst);
        ptr::null_mut()
    }
    unsafe extern "C" fn collect(
        a: *mut sys::PLUGIN_Profiler_CollectData_Args,
    ) -> *mut sys::PLUGIN_Profiler_Error {
        if OWNED_BUFFER.load(Ordering::SeqCst) == 1 {
            // SAFETY: The caller provides a writable argument; TRACE is static.
            unsafe {
                (*a).buffer = TRACE.as_ptr().cast_mut();
                (*a).buffer_size_in_bytes = TRACE.len();
            }
            return ptr::null_mut();
        }
        // SAFETY: The caller allocated two bytes after querying the size.
        unsafe {
            if !(*a).buffer.is_null() {
                (*a).buffer.write(0x0a);
                (*a).buffer.add(1).write(0);
            }
            (*a).buffer_size_in_bytes = 2;
        }
        ptr::null_mut()
    }
    fn plugin(extension: *mut sys::PJRT_Extension_Base) -> Plugin {
        Plugin {
            inner: Rc::new(PluginInner {
                api: sys::PJRT_Api { extension_start: extension, ..Default::default() },
                _library: libloading::os::unix::Library::this().into(),
            }),
        }
    }
    #[test]
    fn compute_options_encode_the_named_advanced_string() {
        let data = Profiler::compute_and_sync_options();
        assert!(data.starts_with(Profiler::default_options()));
        assert_eq!(&data[8..12], &[0x62, 0x2a, 0x0a, 0x0e]);
        assert!(
            data.windows(b"TRACE_COMPUTE_AND_SYNC".len()).any(|s| s == b"TRACE_COMPUTE_AND_SYNC")
        );
    }
    #[test]
    fn capture_runs_lifecycle_and_rejects_missing_or_short_extensions() {
        STOPS.store(0, Ordering::SeqCst);
        DESTROYS.store(0, Ordering::SeqCst);
        assert!(matches!(
            plugin(ptr::null_mut()).start_profiler(Profiler::default_options()),
            Err(Error::MissingFunction(_))
        ));
        let mut api = sys::PLUGIN_Profiler_Api {
            struct_size: offset_of!(sys::PLUGIN_Profiler_Api, collect_data),
            error_destroy: Some(error_destroy),
            error_message: Some(error_message),
            create: Some(create),
            destroy: Some(destroy),
            start: Some(start),
            stop: Some(stop),
            collect_data: Some(collect),
            ..Default::default()
        };
        let mut ext = sys::PJRT_Profiler_Extension {
            base: sys::PJRT_Extension_Base {
                struct_size: size_of::<sys::PJRT_Profiler_Extension>(),
                type_: sys::PJRT_Extension_Type::PJRT_Extension_Type_Profiler,
                next: ptr::null_mut(),
            },
            profiler_api: &mut api,
            traceme_context_id: 0,
        };
        let plugin = plugin(&mut ext.base);
        assert!(matches!(
            plugin.start_profiler(Profiler::default_options()),
            Err(Error::IncompatibleApi(_))
        ));
        api.struct_size = size_of::<sys::PLUGIN_Profiler_Api>();
        assert_eq!(
            plugin.start_profiler(Profiler::default_options()).unwrap().finish().unwrap(),
            [0x0a, 0]
        );
        assert_eq!(STOPS.load(Ordering::SeqCst), 1);
        assert_eq!(DESTROYS.load(Ordering::SeqCst), 1);
        drop(plugin.start_profiler(Profiler::default_options()).unwrap());
        assert_eq!(STOPS.load(Ordering::SeqCst), 2);
        assert_eq!(DESTROYS.load(Ordering::SeqCst), 2);
        OWNED_BUFFER.store(1, Ordering::SeqCst);
        assert_eq!(
            plugin.start_profiler(Profiler::default_options()).unwrap().finish().unwrap(),
            [0x0a, 0, 0]
        );
        assert_eq!(
            plugin.start_profiler(Profiler::default_options()).unwrap().finish_libtpu().unwrap(),
            [0x0a, 0]
        );
        OWNED_BUFFER.store(0, Ordering::SeqCst);
        std::hint::black_box(api.struct_size);
    }
}
