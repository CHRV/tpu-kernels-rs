//! Loading of a PJRT plugin and low-level call helpers.

use std::ffi::OsStr;
use std::rc::Rc;

use libloading::Library;
use tpu_pjrt_sys as sys;

use crate::client::Client;
use crate::error::{Error, Result};

/// Calls a function of the PJRT API table with a pointer to its argument
/// struct, and turns the returned `PJRT_Error*` into a [`Result`].
///
/// The argument struct must be fully initialized (including `struct_size`)
/// and every pointer it holds must stay valid for the duration of the call.
macro_rules! pjrt_call {
    ($plugin:expr, $name:ident, $args:expr) => {{
        let plugin: &$crate::plugin::PluginInner = $plugin;
        let f = plugin.api().$name.ok_or($crate::Error::MissingFunction(stringify!($name)))?;
        // SAFETY: `f` comes from the API table of the loaded plugin, which
        // stays loaded while `plugin` is alive. Call sites pass a properly
        // initialized argument struct, as required by the macro contract.
        let err = unsafe { f($args) };
        plugin.check(err, stringify!($name))
    }};
}
pub(crate) use pjrt_call;

/// A loaded PJRT plugin, such as `libtpu.so`.
///
/// Cloning is cheap; the library stays loaded until the last clone and every
/// object created from it are dropped.
#[derive(Clone)]
pub struct Plugin {
    pub(crate) inner: Rc<PluginInner>,
}

pub(crate) struct PluginInner {
    api: *const sys::PJRT_Api,
    // Must outlive `api`, which points into the library's memory.
    _library: Library,
}

impl Plugin {
    /// Opens the plugin library at `path`, fetches its API table and runs
    /// `PJRT_Plugin_Initialize`.
    pub fn load(path: impl AsRef<OsStr>) -> Result<Self> {
        // SAFETY: Loading a PJRT plugin runs its static initializers. libtpu
        // and other PJRT plugins are designed to be dlopen-ed this way.
        let library = unsafe { Library::new(path.as_ref()) }?;
        // SAFETY: Every PJRT plugin exports `GetPjrtApi` with this signature
        // (see pjrt_c_api.h).
        let get_api = unsafe { library.get::<sys::GetPjrtApiFn>(sys::GET_PJRT_API_SYMBOL) }?;
        // SAFETY: `GetPjrtApi` takes no arguments and returns a pointer to a
        // table that lives as long as the library.
        let api = unsafe { get_api() };
        if api.is_null() {
            return Err(Error::NullApi);
        }
        let inner = PluginInner { api, _library: library };
        let mut args = sys::PJRT_Plugin_Initialize_Args {
            struct_size: sys::PJRT_Plugin_Initialize_Args_STRUCT_SIZE as usize,
            ..Default::default()
        };
        pjrt_call!(&inner, PJRT_Plugin_Initialize, &mut args)?;
        Ok(Self { inner: Rc::new(inner) })
    }

    /// `(major, minor)` version of the PJRT C API implemented by the plugin.
    pub fn api_version(&self) -> (i32, i32) {
        let version = &self.inner.api().pjrt_api_version;
        (version.major_version, version.minor_version)
    }

    /// `(major, minor)` version of the header these bindings were built from.
    pub fn header_version() -> (u32, u32) {
        (sys::PJRT_API_MAJOR, sys::PJRT_API_MINOR)
    }

    /// Creates a client with default options.
    pub fn create_client(&self) -> Result<Client> {
        Client::create(self.clone())
    }
}

impl PluginInner {
    pub(crate) fn api(&self) -> &sys::PJRT_Api {
        // SAFETY: `api` was checked non-null in `Plugin::load` and points to
        // a table owned by `_library`, which lives as long as `self`.
        unsafe { &*self.api }
    }

    /// Converts a `PJRT_Error*` returned by `function` into a `Result`,
    /// destroying the error object.
    pub(crate) fn check(&self, err: *mut sys::PJRT_Error, function: &'static str) -> Result<()> {
        if err.is_null() {
            return Ok(());
        }
        let api = self.api();
        let mut message_args = sys::PJRT_Error_Message_Args {
            struct_size: sys::PJRT_Error_Message_Args_STRUCT_SIZE as usize,
            error: err,
            ..Default::default()
        };
        let message = match api.PJRT_Error_Message {
            Some(f) => {
                // SAFETY: `err` is a live error returned by the plugin and
                // `message_args` is initialized.
                unsafe { f(&mut message_args) };
                if message_args.message.is_null() {
                    String::new()
                } else {
                    // SAFETY: The plugin returns `message_size` bytes at
                    // `message`, valid until the error is destroyed below.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            message_args.message.cast::<u8>(),
                            message_args.message_size,
                        )
                    };
                    String::from_utf8_lossy(bytes).into_owned()
                }
            }
            None => String::from("<no PJRT_Error_Message>"),
        };
        let mut code_args = sys::PJRT_Error_GetCode_Args {
            struct_size: sys::PJRT_Error_GetCode_Args_STRUCT_SIZE as usize,
            error: err,
            ..Default::default()
        };
        let code = match api.PJRT_Error_GetCode {
            // SAFETY: `err` is live and `code_args` is initialized. The
            // returned error (for a failed lookup) is ignored on purpose.
            Some(f) => unsafe {
                f(&mut code_args);
                code_args.code.0
            },
            None => sys::PJRT_Error_Code::PJRT_Error_Code_UNKNOWN.0,
        };
        if let Some(destroy) = api.PJRT_Error_Destroy {
            let mut destroy_args = sys::PJRT_Error_Destroy_Args {
                struct_size: sys::PJRT_Error_Destroy_Args_STRUCT_SIZE as usize,
                error: err,
                ..Default::default()
            };
            // SAFETY: `err` is live and destroyed exactly once, here.
            unsafe { destroy(&mut destroy_args) };
        }
        Err(Error::Pjrt { function, code, message })
    }

    /// Blocks until `event` completes, then destroys it. A null event is
    /// treated as already complete.
    pub(crate) fn await_event(&self, event: *mut sys::PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let mut await_args = sys::PJRT_Event_Await_Args {
            struct_size: sys::PJRT_Event_Await_Args_STRUCT_SIZE as usize,
            event,
            ..Default::default()
        };
        let awaited = pjrt_call!(self, PJRT_Event_Await, &mut await_args);
        let mut destroy_args = sys::PJRT_Event_Destroy_Args {
            struct_size: sys::PJRT_Event_Destroy_Args_STRUCT_SIZE as usize,
            event,
            ..Default::default()
        };
        let destroyed = pjrt_call!(self, PJRT_Event_Destroy, &mut destroy_args);
        awaited.and(destroyed)
    }
}
