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
    pub(crate) api: sys::PJRT_Api,
    // Keeps the copied table's function pointers executable.
    pub(crate) _library: Library,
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
        // SAFETY: A PJRT plugin returns a live table whose first field
        // declares the readable prefix. Copy only complete known fields.
        let api = unsafe { copy_api(api) }?;
        require_lifecycle(&api)?;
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

    /// The plugin's attributes (`PJRT_Plugin_Attributes`): names and values
    /// it chooses itself, such as versions. Informational: nothing in this
    /// workspace depends on what libtpu reports there.
    pub fn attributes(&self) -> Result<Vec<(String, NamedValue)>> {
        let mut args = sys::PJRT_Plugin_Attributes_Args {
            struct_size: sys::PJRT_Plugin_Attributes_Args_STRUCT_SIZE as usize,
            ..Default::default()
        };
        pjrt_call!(&self.inner, PJRT_Plugin_Attributes, &mut args)?;
        // SAFETY: On success the plugin returns `num_attributes` values that
        // it owns and keeps alive as long as itself; `self` keeps it loaded.
        unsafe { named_values(args.attributes, args.num_attributes) }
    }
}

/// The value of a [`Plugin::attributes`] entry (`PJRT_NamedValue`).
#[derive(Clone, Debug, PartialEq)]
pub enum NamedValue {
    /// A string.
    String(String),
    /// An integer.
    Int64(i64),
    /// A list of integers.
    Int64List(Vec<i64>),
    /// A float.
    Float(f32),
    /// A boolean.
    Bool(bool),
    /// A type this build does not know, by its `PJRT_NamedValue_Type`.
    Unknown(u32),
}

/// Copies `count` named values out of the plugin's array.
///
/// # Safety
/// A non-null `values` must point to `count` initialized `PJRT_NamedValue`s
/// whose names and string or list values are readable for their sizes.
unsafe fn named_values(
    values: *const sys::PJRT_NamedValue,
    count: usize,
) -> Result<Vec<(String, NamedValue)>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if values.is_null() {
        return Err(Error::InvalidArguments("PJRT returned null attributes".into()));
    }
    // SAFETY: The caller guarantees `count` readable values.
    let values = unsafe { std::slice::from_raw_parts(values, count) };
    values
        .iter()
        .map(|value| {
            // SAFETY: The caller guarantees the name's bytes are readable.
            let name = unsafe { text(value.name, value.name_size) }?;
            let kind = value.type_;
            // SAFETY: `type_` says which member of the union is set, and the
            // caller guarantees that a string or list is readable for
            // `value_size` elements.
            let parsed = unsafe {
                let union = &value.__bindgen_anon_1;
                if kind == sys::PJRT_NamedValue_Type::PJRT_NamedValue_kString {
                    NamedValue::String(text(union.string_value, value.value_size)?)
                } else if kind == sys::PJRT_NamedValue_Type::PJRT_NamedValue_kInt64 {
                    NamedValue::Int64(union.int64_value)
                } else if kind == sys::PJRT_NamedValue_Type::PJRT_NamedValue_kInt64List {
                    let list = union.int64_array_value;
                    if value.value_size == 0 {
                        NamedValue::Int64List(Vec::new())
                    } else if list.is_null() {
                        return Err(Error::InvalidArguments(format!("null list for {name}")));
                    } else {
                        NamedValue::Int64List(
                            std::slice::from_raw_parts(list, value.value_size).to_vec(),
                        )
                    }
                } else if kind == sys::PJRT_NamedValue_Type::PJRT_NamedValue_kFloat {
                    NamedValue::Float(union.float_value)
                } else if kind == sys::PJRT_NamedValue_Type::PJRT_NamedValue_kBool {
                    NamedValue::Bool(union.bool_value)
                } else {
                    NamedValue::Unknown(kind.0)
                }
            };
            Ok((name, parsed))
        })
        .collect()
}

/// Copies `size` bytes of text owned by the plugin (lossily, as UTF-8).
///
/// # Safety
/// A non-null `bytes` must be readable for `size` bytes.
pub(crate) unsafe fn text(bytes: *const std::ffi::c_char, size: usize) -> Result<String> {
    if size == 0 {
        return Ok(String::new());
    }
    if bytes.is_null() {
        return Err(Error::InvalidArguments("PJRT returned a null string".into()));
    }
    // SAFETY: The caller guarantees `size` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), size) };
    Ok(String::from_utf8_lossy(bytes).into_owned())
}

impl PluginInner {
    pub(crate) fn api(&self) -> &sys::PJRT_Api {
        &self.api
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

// These must exist before starting any asynchronous work: returning early
// from a missing Await would otherwise release borrowed host memory too soon.
fn require_lifecycle(api: &sys::PJRT_Api) -> Result<()> {
    for (name, present) in [
        ("PJRT_Error_Destroy", api.PJRT_Error_Destroy.is_some()),
        ("PJRT_Event_Await", api.PJRT_Event_Await.is_some()),
        ("PJRT_Event_Destroy", api.PJRT_Event_Destroy.is_some()),
        ("PJRT_Buffer_Destroy", api.PJRT_Buffer_Destroy.is_some()),
        ("PJRT_Client_Destroy", api.PJRT_Client_Destroy.is_some()),
        ("PJRT_LoadedExecutable_Destroy", api.PJRT_LoadedExecutable_Destroy.is_some()),
        ("PJRT_Executable_Destroy", api.PJRT_Executable_Destroy.is_some()),
    ] {
        if !present {
            return Err(Error::MissingFunction(name));
        }
    }
    Ok(())
}

/// Copies an append-only PJRT table into a fully allocated Rust table.
///
/// # Safety
/// A non-null `raw` must point to an aligned PJRT table with a readable
/// `struct_size` field and at least that many readable bytes. Function
/// pointers in complete fields must have the signatures of the PJRT ABI.
unsafe fn copy_api(raw: *const sys::PJRT_Api) -> Result<sys::PJRT_Api> {
    if raw.is_null() {
        return Err(Error::NullApi);
    }
    // SAFETY: The caller guarantees the first size field is readable.
    let size = unsafe { raw.cast::<usize>().read() };
    let header = std::mem::offset_of!(sys::PJRT_Api, PJRT_Error_Destroy);
    if size < header {
        return Err(Error::IncompatibleApi(format!(
            "table has {size} bytes; header needs {header}"
        )));
    }
    // Every field after the header is an optional C function pointer. Do
    // not copy a partial final pointer from an older or malformed table.
    let pointer = size_of::<sys::PJRT_Error_Destroy>();
    let bytes = header + (size.min(size_of::<sys::PJRT_Api>()) - header) / pointer * pointer;
    let mut api = sys::PJRT_Api::default();
    // SAFETY: The source has `size` readable bytes; the destination is a
    // separate, fully initialized table. Unavailable functions stay None.
    unsafe {
        std::ptr::copy_nonoverlapping(
            raw.cast::<u8>(),
            (&mut api as *mut sys::PJRT_Api).cast(),
            bytes,
        );
    }
    let version = api.pjrt_api_version;
    if version.struct_size < sys::PJRT_Api_Version_STRUCT_SIZE as usize
        || version.major_version != sys::PJRT_API_MAJOR as i32
        || version.minor_version < 0
    {
        return Err(Error::IncompatibleApi(format!(
            "version {}.{} (version struct: {} bytes), expected major {}",
            version.major_version,
            version.minor_version,
            version.struct_size,
            sys::PJRT_API_MAJOR
        )));
    }
    Ok(api)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[repr(C)]
    struct Header {
        size: usize,
        extension: *mut sys::PJRT_Extension_Base,
        version: sys::PJRT_Api_Version,
    }

    fn header() -> Header {
        Header {
            size: size_of::<Header>(),
            extension: std::ptr::null_mut(),
            version: sys::PJRT_Api_Version {
                struct_size: sys::PJRT_Api_Version_STRUCT_SIZE as usize,
                major_version: sys::PJRT_API_MAJOR as i32,
                minor_version: 116,
                ..Default::default()
            },
        }
    }

    #[test]
    fn physically_short_tables_have_no_trailing_functions() {
        let header = header();
        // SAFETY: This is precisely the readable PJRT header; no storage
        // for trailing function pointers exists in this allocation.
        let api = unsafe { copy_api((&header as *const Header).cast()) }.unwrap();
        assert!(api.PJRT_Plugin_Initialize.is_none());
        assert!(api.PJRT_Executable_DeserializeAndLoad.is_none());
        assert_eq!(api.pjrt_api_version.minor_version, 116);
    }

    #[test]
    fn incompatible_or_incomplete_headers_are_rejected() {
        let mut header = header();
        header.version.major_version += 1;
        // SAFETY: The complete header is readable and correctly aligned.
        let result = unsafe { copy_api((&header as *const Header).cast()) };
        assert!(matches!(result, Err(Error::IncompatibleApi(_))));
        header.size = size_of::<usize>();
        // SAFETY: The first size field is readable; its short size is rejected.
        let result = unsafe { copy_api((&header as *const Header).cast()) };
        assert!(matches!(result, Err(Error::IncompatibleApi(_))));
        // SAFETY: Null is explicitly supported and rejected by copy_api.
        assert!(matches!(unsafe { copy_api(std::ptr::null()) }, Err(Error::NullApi)));
    }

    #[test]
    fn partial_function_fields_are_not_read() {
        let mut api = sys::PJRT_Api {
            struct_size: std::mem::offset_of!(sys::PJRT_Api, PJRT_Error_Destroy) + 1,
            pjrt_api_version: header().version,
            ..Default::default()
        };
        unsafe extern "C" fn destroy(_: *mut sys::PJRT_Error_Destroy_Args) {}
        api.PJRT_Error_Destroy = Some(destroy);
        // SAFETY: The allocation includes all declared bytes; the partial
        // pointer must stay None in the copied table.
        let copied = unsafe { copy_api(&api) }.unwrap();
        assert!(copied.PJRT_Error_Destroy.is_none());
    }

    #[test]
    fn required_lifecycle_functions_are_checked_before_async_work() {
        unsafe extern "C" fn destroy(_: *mut sys::PJRT_Error_Destroy_Args) {}
        let api = sys::PJRT_Api { PJRT_Error_Destroy: Some(destroy), ..Default::default() };
        assert!(matches!(require_lifecycle(&api), Err(Error::MissingFunction("PJRT_Event_Await"))));
    }

    /// A plugin whose table is `api`: Rust functions of this process.
    #[cfg(unix)]
    pub(crate) fn fake_plugin(api: sys::PJRT_Api) -> Plugin {
        Plugin {
            inner: Rc::new(PluginInner {
                api,
                _library: libloading::os::unix::Library::this().into(),
            }),
        }
    }

    fn named(name: &'static str, kind: sys::PJRT_NamedValue_Type) -> sys::PJRT_NamedValue {
        sys::PJRT_NamedValue {
            struct_size: sys::PJRT_NamedValue_STRUCT_SIZE as usize,
            name: name.as_ptr().cast(),
            name_size: name.len(),
            type_: kind,
            ..Default::default()
        }
    }

    unsafe extern "C" fn attributes(
        args: *mut sys::PJRT_Plugin_Attributes_Args,
    ) -> *mut sys::PJRT_Error {
        use sys::PJRT_NamedValue_Type as T;
        static LIST: [i64; 3] = [0, 116, 7];
        static VERSION: &str = "0.0.50";
        let mut values = vec![
            named("xla_version", T::PJRT_NamedValue_kInt64),
            named("stablehlo_current_version", T::PJRT_NamedValue_kInt64List),
            named("libtpu_version", T::PJRT_NamedValue_kString),
            named("supports_x", T::PJRT_NamedValue_kBool),
            named("ratio", T::PJRT_NamedValue_kFloat),
            named("future", sys::PJRT_NamedValue_Type(99)),
        ];
        values[0].__bindgen_anon_1.int64_value = 2;
        values[1].__bindgen_anon_1.int64_array_value = LIST.as_ptr();
        values[1].value_size = LIST.len();
        values[2].__bindgen_anon_1.string_value = VERSION.as_ptr().cast();
        values[2].value_size = VERSION.len();
        values[3].__bindgen_anon_1.bool_value = true;
        values[4].__bindgen_anon_1.float_value = 0.5;
        // The plugin owns its attributes for its lifetime; a test leaks them.
        let values = Box::leak(values.into_boxed_slice());
        // SAFETY: The wrapper supplies a live, exclusive argument struct.
        unsafe {
            (*args).attributes = values.as_ptr();
            (*args).num_attributes = values.len();
        }
        std::ptr::null_mut()
    }

    #[cfg(unix)]
    #[test]
    fn attributes_of_every_type_are_copied() {
        let plugin = fake_plugin(sys::PJRT_Api {
            PJRT_Plugin_Attributes: Some(attributes),
            ..Default::default()
        });
        let attributes = plugin.attributes().unwrap();
        assert_eq!(
            attributes,
            [
                ("xla_version".to_owned(), NamedValue::Int64(2)),
                ("stablehlo_current_version".to_owned(), NamedValue::Int64List(vec![0, 116, 7])),
                ("libtpu_version".to_owned(), NamedValue::String("0.0.50".to_owned())),
                ("supports_x".to_owned(), NamedValue::Bool(true)),
                ("ratio".to_owned(), NamedValue::Float(0.5)),
                ("future".to_owned(), NamedValue::Unknown(99)),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_plugin_without_attributes_says_so() {
        let plugin = fake_plugin(sys::PJRT_Api::default());
        assert!(matches!(
            plugin.attributes(),
            Err(Error::MissingFunction("PJRT_Plugin_Attributes"))
        ));
        // SAFETY: An empty array is never read.
        assert!(unsafe { named_values(std::ptr::null(), 0) }.unwrap().is_empty());
        // SAFETY: A null array with entries is rejected before reading.
        assert!(unsafe { named_values(std::ptr::null(), 1) }.is_err());
    }

    #[test]
    fn complete_functions_survive_older_and_newer_table_sizes() {
        unsafe extern "C" fn initialize(
            _: *mut sys::PJRT_Plugin_Initialize_Args,
        ) -> *mut sys::PJRT_Error {
            std::ptr::null_mut()
        }
        #[repr(C)]
        struct FutureTable {
            api: sys::PJRT_Api,
            unknown_function: usize,
        }
        let mut table = FutureTable {
            api: sys::PJRT_Api {
                pjrt_api_version: header().version,
                PJRT_Plugin_Initialize: Some(initialize),
                ..Default::default()
            },
            unknown_function: usize::MAX,
        };
        for (size, minor) in [
            (
                std::mem::offset_of!(sys::PJRT_Api, PJRT_Plugin_Initialize)
                    + size_of::<sys::PJRT_Plugin_Initialize>(),
                116,
            ),
            (size_of::<FutureTable>(), sys::PJRT_API_MINOR as i32 + 1),
        ] {
            table.api.struct_size = size;
            table.api.pjrt_api_version.minor_version = minor;
            // SAFETY: The enclosing allocation covers the declared prefix;
            // its known fields use the PJRT ABI, including initialize.
            let copied = unsafe { copy_api(&table.api) }.unwrap();
            let function = copied.PJRT_Plugin_Initialize.unwrap();
            let mut args = sys::PJRT_Plugin_Initialize_Args::default();
            // SAFETY: This is the mock callback above, with a live argument.
            assert!(unsafe { function(&mut args) }.is_null());
            assert_eq!(copied.pjrt_api_version.minor_version, minor);
        }
    }
}
