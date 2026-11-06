//! Device buffers.

use std::ptr;
use std::rc::Rc;

use tpu_pjrt_sys as sys;
use tpu_types::{Bf16, DType, F16};

use crate::client::ClientInner;
use crate::error::{Error, Result};
use crate::plugin::pjrt_call;

/// A Rust scalar type with a PJRT buffer element type.
///
/// Sealed: implementors are plain old data without padding, which lets
/// slices of them be viewed as bytes.
pub trait NativeType: Copy + Default + 'static + private::Sealed {
    /// Matching element type.
    const DTYPE: DType;
}

mod private {
    pub trait Sealed {}
}

macro_rules! native_type {
    ($rust:ty, $dtype:ident) => {
        impl private::Sealed for $rust {}
        impl NativeType for $rust {
            const DTYPE: DType = DType::$dtype;
        }
    };
}

native_type!(f32, F32);
native_type!(i8, S8);
native_type!(i16, S16);
native_type!(i32, S32);
native_type!(i64, S64);
native_type!(u8, U8);
native_type!(u16, U16);
native_type!(u32, U32);
native_type!(u64, U64);
native_type!(F16, F16);
native_type!(Bf16, BF16);

/// The `PJRT_Buffer_Type` of an element type.
pub(crate) fn pjrt_type(dtype: DType) -> sys::PJRT_Buffer_Type {
    use sys::PJRT_Buffer_Type as T;
    match dtype {
        DType::Pred => T::PJRT_Buffer_Type_PRED,
        DType::S8 => T::PJRT_Buffer_Type_S8,
        DType::S16 => T::PJRT_Buffer_Type_S16,
        DType::S32 => T::PJRT_Buffer_Type_S32,
        DType::S64 => T::PJRT_Buffer_Type_S64,
        DType::U8 => T::PJRT_Buffer_Type_U8,
        DType::U16 => T::PJRT_Buffer_Type_U16,
        DType::U32 => T::PJRT_Buffer_Type_U32,
        DType::U64 => T::PJRT_Buffer_Type_U64,
        DType::F16 => T::PJRT_Buffer_Type_F16,
        DType::BF16 => T::PJRT_Buffer_Type_BF16,
        DType::F32 => T::PJRT_Buffer_Type_F32,
    }
}

/// An array stored in device memory.
pub struct Buffer {
    client: Rc<ClientInner>,
    pub(crate) raw: *mut sys::PJRT_Buffer,
}

impl Buffer {
    pub(crate) fn belongs_to(&self, client: &Rc<ClientInner>) -> bool {
        Rc::ptr_eq(&self.client, client)
    }
    pub(crate) fn new(client: Rc<ClientInner>, raw: *mut sys::PJRT_Buffer) -> Self {
        Self { client, raw }
    }

    /// Size in bytes of the dense host copy of this buffer.
    pub fn host_size_in_bytes(&self) -> Result<usize> {
        let mut args = sys::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: sys::PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE as usize,
            src: self.raw,
            dst: ptr::null_mut(),
            ..Default::default()
        };
        // A null `dst` only queries the size; no event is produced.
        pjrt_call!(&self.client.plugin.inner, PJRT_Buffer_ToHostBuffer, &mut args)?;
        Ok(args.dst_size)
    }

    /// Copies the buffer into `dst` and waits for the copy to finish.
    pub fn copy_to_host<T: NativeType>(&self, dst: &mut [T]) -> Result<()> {
        let needed = self.host_size_in_bytes()?;
        let given = size_of_val(dst);
        if needed != given {
            return Err(Error::InvalidHostBuffer(format!(
                "device buffer needs {needed} bytes, destination has {given}"
            )));
        }
        let mut args = sys::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: sys::PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE as usize,
            src: self.raw,
            dst: dst.as_mut_ptr().cast(),
            dst_size: given,
            ..Default::default()
        };
        let plugin = &self.client.plugin.inner;
        pjrt_call!(plugin, PJRT_Buffer_ToHostBuffer, &mut args)?;
        // `dst` is borrowed only for this call: wait for the copy.
        plugin.await_event(args.event)
    }

    /// Copies the buffer into a new byte vector (dense, row-major).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.host_size_in_bytes()?];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }

    /// Copies the buffer into a new vector.
    pub fn to_vec<T: NativeType>(&self) -> Result<Vec<T>> {
        let bytes = self.host_size_in_bytes()?;
        let elem = size_of::<T>();
        if bytes % elem != 0 {
            return Err(Error::InvalidHostBuffer(format!(
                "{bytes} bytes is not a multiple of the element size {elem}"
            )));
        }
        let mut out = vec![T::default(); bytes / elem];
        self.copy_to_host(&mut out)?;
        Ok(out)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let mut args = sys::PJRT_Buffer_Destroy_Args {
            struct_size: sys::PJRT_Buffer_Destroy_Args_STRUCT_SIZE as usize,
            buffer: self.raw,
            ..Default::default()
        };
        // Errors cannot be reported from `drop`.
        let _ = (|| -> Result<()> {
            pjrt_call!(&self.client.plugin.inner, PJRT_Buffer_Destroy, &mut args)
        })();
    }
}
