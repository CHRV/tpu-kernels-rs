//! PJRT client and devices.

use std::ptr;
use std::rc::Rc;

use tpu_pjrt_sys as sys;
use tpu_types::DType;

use crate::buffer::{Buffer, NativeType, pjrt_type};
use crate::compile_options::CompileOptions;
use crate::error::{Error, Result};
use crate::executable::LoadedExecutable;
use crate::plugin::{Plugin, pjrt_call};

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
    _client: Rc<ClientInner>,
    pub(crate) raw: *mut sys::PJRT_Device,
}

impl Client {
    pub(crate) fn create(plugin: Plugin) -> Result<Self> {
        let mut args = sys::PJRT_Client_Create_Args {
            struct_size: sys::PJRT_Client_Create_Args_STRUCT_SIZE as usize,
            ..Default::default()
        };
        pjrt_call!(&plugin.inner, PJRT_Client_Create, &mut args)?;
        Ok(Self { inner: Rc::new(ClientInner { plugin, raw: args.client }) })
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
        Ok(raw.iter().map(|&raw| Device { _client: self.inner.clone(), raw }).collect())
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

    /// Copies a dense row-major host array to `device` and waits until the
    /// host memory is no longer needed.
    pub fn buffer_from_host<T: NativeType>(
        &self,
        data: &[T],
        dims: &[i64],
        device: &Device,
    ) -> Result<Buffer> {
        if num_elements(dims) != Some(data.len()) {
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
        let expected = num_elements(dims).and_then(|n| n.checked_mul(dtype.size_in_bytes()));
        if expected != Some(data.len()) {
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

fn num_elements(dims: &[i64]) -> Option<usize> {
    dims.iter().try_fold(1usize, |acc, &d| acc.checked_mul(usize::try_from(d).ok()?))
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
