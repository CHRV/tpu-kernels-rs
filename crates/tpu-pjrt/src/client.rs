//! PJRT client and devices.

use std::ptr;
use std::rc::Rc;

use tpu_pjrt_sys as sys;
use tpu_types::{DType, TensorSpec};

use crate::buffer::{Buffer, NativeType, pjrt_type};
use crate::compile_options::CompileOptions;
use crate::error::{Error, Result};
use crate::executable::LoadedExecutable;
use crate::plugin::{Plugin, pjrt_call, text};

/// A PJRT client: owns the devices of the plugin and compiles programs.
#[derive(Clone)]
pub struct Client {
    pub(crate) inner: Rc<ClientInner>,
}

pub(crate) struct ClientInner {
    pub(crate) plugin: Plugin,
    pub(crate) raw: *mut sys::PJRT_Client,
}

/// A device addressable by a [`Client`] (one TPU core).
#[derive(Clone)]
pub struct Device {
    // Keeps the client, which owns the device, alive.
    client: Rc<ClientInner>,
    pub(crate) raw: *mut sys::PJRT_Device,
}

impl Device {
    /// Hardware kind reported by PJRT, used to separate compilation caches.
    pub fn kind(&self) -> Result<String> {
        let mut args = sys::PJRT_DeviceDescription_Kind_Args {
            struct_size: sys::PJRT_DeviceDescription_Kind_Args_STRUCT_SIZE as usize,
            device_description: self.description()?,
            ..Default::default()
        };
        pjrt_call!(&self.client.plugin.inner, PJRT_DeviceDescription_Kind, &mut args)?;
        if args.device_kind_size == 0 {
            return Ok(String::new());
        }
        if args.device_kind.is_null() {
            return Err(Error::InvalidArguments("PJRT returned a null device kind".into()));
        }
        // SAFETY: PJRT owns this description and its `device_kind_size`
        // bytes for the device lifetime, retained by this Device.
        let bytes = unsafe {
            std::slice::from_raw_parts(args.device_kind.cast::<u8>(), args.device_kind_size)
        };
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    /// The device's global id: what a device assignment names it by.
    pub fn id(&self) -> Result<i32> {
        let mut args = sys::PJRT_DeviceDescription_Id_Args {
            struct_size: sys::PJRT_DeviceDescription_Id_Args_STRUCT_SIZE as usize,
            device_description: self.description()?,
            ..Default::default()
        };
        pjrt_call!(&self.client.plugin.inner, PJRT_DeviceDescription_Id, &mut args)?;
        Ok(args.id)
    }

    /// The device's description, owned by the device and living as long as it.
    fn description(&self) -> Result<*mut sys::PJRT_DeviceDescription> {
        let mut args = sys::PJRT_Device_GetDescription_Args {
            struct_size: sys::PJRT_Device_GetDescription_Args_STRUCT_SIZE as usize,
            device: self.raw,
            ..Default::default()
        };
        pjrt_call!(&self.client.plugin.inner, PJRT_Device_GetDescription, &mut args)?;
        Ok(args.device_description)
    }
}

impl Client {
    /// Copies a buffer to another device of this client and waits until ready.
    /// PJRT rejects a copy whose source is already on the destination device.
    pub fn copy_buffer_to_device(&self, buffer: &Buffer, device: &Device) -> Result<Buffer> {
        if !buffer.belongs_to(&self.inner) || !Rc::ptr_eq(&device.client, &self.inner) {
            return Err(Error::InvalidArguments("device copy crosses PJRT clients".into()));
        }
        let mut args = sys::PJRT_Buffer_CopyToDevice_Args {
            struct_size: sys::PJRT_Buffer_CopyToDevice_Args_STRUCT_SIZE as usize,
            buffer: buffer.raw,
            dst_device: device.raw,
            ..Default::default()
        };
        let plugin = &self.inner.plugin.inner;
        pjrt_call!(plugin, PJRT_Buffer_CopyToDevice, &mut args)?;
        if args.dst_buffer.is_null() {
            return Err(Error::InvalidArguments("PJRT returned a null device copy".into()));
        }
        let result = Buffer::new(self.inner.clone(), args.dst_buffer);
        let mut ready = sys::PJRT_Buffer_ReadyEvent_Args {
            struct_size: sys::PJRT_Buffer_ReadyEvent_Args_STRUCT_SIZE as usize,
            buffer: result.raw,
            ..Default::default()
        };
        pjrt_call!(plugin, PJRT_Buffer_ReadyEvent, &mut ready)?;
        plugin.await_event(ready.event)?;
        Ok(result)
    }

    pub(crate) fn create(plugin: Plugin) -> Result<Self> {
        let mut args = sys::PJRT_Client_Create_Args {
            struct_size: sys::PJRT_Client_Create_Args_STRUCT_SIZE as usize,
            ..Default::default()
        };
        pjrt_call!(&plugin.inner, PJRT_Client_Create, &mut args)?;
        Ok(Self { inner: Rc::new(ClientInner { plugin, raw: args.client }) })
    }

    /// The platform version the plugin reports
    /// (`PJRT_Client_PlatformVersion`). Informational: its format is the
    /// plugin's.
    pub fn platform_version(&self) -> Result<String> {
        let mut args = sys::PJRT_Client_PlatformVersion_Args {
            struct_size: sys::PJRT_Client_PlatformVersion_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            ..Default::default()
        };
        pjrt_call!(&self.inner.plugin.inner, PJRT_Client_PlatformVersion, &mut args)?;
        // SAFETY: The client owns the returned bytes for its lifetime, and
        // `self` keeps it alive while they are copied.
        unsafe { text(args.platform_version, args.platform_version_size) }
    }

    /// Devices this process can run programs on.
    pub fn addressable_devices(&self) -> Result<Vec<Device>> {
        let mut args = sys::PJRT_Client_AddressableDevices_Args {
            struct_size: sys::PJRT_Client_AddressableDevices_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            ..Default::default()
        };
        pjrt_call!(&self.inner.plugin.inner, PJRT_Client_AddressableDevices, &mut args)?;
        if args.num_addressable_devices == 0 {
            return Ok(Vec::new());
        }
        // SAFETY: On success the client returns an array of
        // `num_addressable_devices` device pointers that it owns and keeps
        // alive for its whole lifetime.
        let raw = unsafe {
            std::slice::from_raw_parts(args.addressable_devices, args.num_addressable_devices)
        };
        Ok(raw.iter().map(|&raw| Device { client: self.inner.clone(), raw }).collect())
    }

    /// The ids of the devices PJRT runs `replicas` replicas on by default,
    /// replica by replica (one partition): an order that follows the chips'
    /// interconnect, not necessarily that of [`Client::addressable_devices`].
    pub fn default_device_assignment(&self, replicas: usize) -> Result<Vec<i32>> {
        let mut assignment = vec![0; replicas];
        let mut args = sys::PJRT_Client_DefaultDeviceAssignment_Args {
            struct_size: sys::PJRT_Client_DefaultDeviceAssignment_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            num_replicas: replicas as i32,
            num_partitions: 1,
            default_assignment_size: replicas,
            default_assignment: assignment.as_mut_ptr(),
            ..Default::default()
        };
        pjrt_call!(&self.inner.plugin.inner, PJRT_Client_DefaultDeviceAssignment, &mut args)?;
        Ok(assignment)
    }

    /// Compiles an MLIR program (StableHLO, as text or bytecode) for one
    /// device.
    pub fn compile_mlir(
        &self,
        program: impl AsRef<[u8]>,
        options: &CompileOptions,
    ) -> Result<LoadedExecutable> {
        const FORMAT: &str = "mlir";
        let code = program.as_ref();
        let options = options.encode();
        let program = sys::PJRT_Program {
            struct_size: sys::PJRT_Program_STRUCT_SIZE as usize,
            // PJRT only reads `code` during compilation; the `*mut` is an
            // artifact of the struct being shared with an output API.
            code: code.as_ptr().cast_mut().cast(),
            code_size: code.len(),
            format: FORMAT.as_ptr().cast(),
            format_size: FORMAT.len(),
            ..Default::default()
        };
        let mut args = sys::PJRT_Client_Compile_Args {
            struct_size: sys::PJRT_Client_Compile_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            program: &program,
            compile_options: options.as_ptr().cast(),
            compile_options_size: options.len(),
            ..Default::default()
        };
        pjrt_call!(&self.inner.plugin.inner, PJRT_Client_Compile, &mut args)?;
        Ok(LoadedExecutable::new(self.inner.clone(), args.executable))
    }

    /// Loads a program serialized by [`LoadedExecutable::serialize`] (with
    /// the same plugin), on the devices it was compiled for.
    pub fn deserialize(&self, serialized: &[u8]) -> Result<LoadedExecutable> {
        let mut args = sys::PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: sys::PJRT_Executable_DeserializeAndLoad_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            serialized_executable: serialized.as_ptr().cast(),
            serialized_executable_size: serialized.len(),
            ..Default::default()
        };
        pjrt_call!(&self.inner.plugin.inner, PJRT_Executable_DeserializeAndLoad, &mut args)?;
        Ok(LoadedExecutable::new(self.inner.clone(), args.loaded_executable))
    }

    /// Copies a dense row-major host array to `device` and waits until the
    /// host memory is no longer needed.
    pub fn buffer_from_host<T: NativeType>(
        &self,
        data: &[T],
        dims: &[i64],
        device: &Device,
    ) -> Result<Buffer> {
        if TensorSpec::new(T::DTYPE, dims).num_elements() != Some(data.len()) {
            return Err(Error::InvalidHostBuffer(format!(
                "{} elements given for dimensions {dims:?}",
                data.len()
            )));
        }
        // SAFETY: `data` is a live slice, and `NativeType` is sealed to
        // plain-old-data types without padding (primitives and the
        // `repr(transparent)` `Bf16`), so its memory is `size_of_val(data)`
        // initialized bytes.
        let bytes =
            unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), size_of_val(data)) };
        self.buffer_from_bytes(T::DTYPE, bytes, dims, device)
    }

    /// Copies dense row-major bytes holding a `dtype` array of shape `dims`
    /// to `device`, and waits until the host memory is no longer needed.
    pub fn buffer_from_bytes(
        &self,
        dtype: DType,
        data: &[u8],
        dims: &[i64],
        device: &Device,
    ) -> Result<Buffer> {
        if !Rc::ptr_eq(&self.inner, &device.client) {
            return Err(Error::InvalidArguments("device belongs to another PJRT client".into()));
        }
        if TensorSpec::new(dtype, dims).size_in_bytes() != Some(data.len()) {
            return Err(Error::InvalidHostBuffer(format!(
                "{} bytes given for a {dtype} array of dimensions {dims:?}",
                data.len()
            )));
        }
        let mut args = sys::PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: sys::PJRT_Client_BufferFromHostBuffer_Args_STRUCT_SIZE as usize,
            client: self.inner.raw,
            data: data.as_ptr().cast(),
            type_: pjrt_type(dtype),
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics:
                sys::PJRT_HostBufferSemantics::PJRT_HostBufferSemantics_kImmutableUntilTransferCompletes,
            device: device.raw,
            ..Default::default()
        };
        let plugin = &self.inner.plugin.inner;
        pjrt_call!(plugin, PJRT_Client_BufferFromHostBuffer, &mut args)?;
        let buffer = Buffer::new(self.inner.clone(), args.buffer);
        // `data` is borrowed only for this call: wait until PJRT is done
        // reading it.
        plugin.await_event(args.done_with_host_buffer)?;
        Ok(buffer)
    }

    /// The plugin this client was created from.
    pub fn plugin(&self) -> &Plugin {
        &self.inner.plugin
    }
}

impl Drop for ClientInner {
    fn drop(&mut self) {
        let mut args = sys::PJRT_Client_Destroy_Args {
            struct_size: sys::PJRT_Client_Destroy_Args_STRUCT_SIZE as usize,
            client: self.raw,
            ..Default::default()
        };
        // Errors cannot be reported from `drop`.
        let _ =
            (|| -> Result<()> { pjrt_call!(&self.plugin.inner, PJRT_Client_Destroy, &mut args) })();
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use crate::plugin::tests::fake_plugin;

    unsafe extern "C" fn platform_version(
        args: *mut sys::PJRT_Client_PlatformVersion_Args,
    ) -> *mut sys::PJRT_Error {
        static VERSION: &str = "PJRT C API\nTFRT TPU v5 lite\nBuilt on Nov 1 2026";
        // SAFETY: The wrapper supplies a live, exclusive argument struct.
        unsafe {
            (*args).platform_version = VERSION.as_ptr().cast();
            (*args).platform_version_size = VERSION.len();
        }
        ptr::null_mut()
    }

    fn client(api: sys::PJRT_Api) -> Client {
        Client { inner: Rc::new(ClientInner { plugin: fake_plugin(api), raw: ptr::null_mut() }) }
    }

    #[test]
    fn the_platform_version_is_copied() {
        let fake = client(sys::PJRT_Api {
            PJRT_Client_PlatformVersion: Some(platform_version),
            ..Default::default()
        });
        let version = fake.platform_version().unwrap();
        assert_eq!(version, "PJRT C API\nTFRT TPU v5 lite\nBuilt on Nov 1 2026");
        let older = client(sys::PJRT_Api::default());
        assert!(matches!(
            older.platform_version(),
            Err(Error::MissingFunction("PJRT_Client_PlatformVersion"))
        ));
    }
}
