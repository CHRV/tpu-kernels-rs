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

    /// Number of dimensions of the buffer.
    fn rank(&self) -> Result<usize> {
        let mut args = sys::PJRT_Buffer_Dimensions_Args {
            struct_size: sys::PJRT_Buffer_Dimensions_Args_STRUCT_SIZE as usize,
            buffer: self.raw,
            ..Default::default()
        };
        pjrt_call!(&self.client.plugin.inner, PJRT_Buffer_Dimensions, &mut args)?;
        Ok(args.num_dims)
    }

    /// `PJRT_Buffer_ToHostBuffer` into `dst` (null: only the size), the host
    /// copy dense and row-major. Without a host layout PJRT copies in the
    /// buffer's own layout, which XLA chooses for a program's results (a
    /// transpose's result can come out column-major). Returns the size and
    /// the event of the copy.
    fn to_host_buffer(
        &self,
        dst: *mut std::ffi::c_void,
        dst_size: usize,
    ) -> Result<(usize, *mut sys::PJRT_Event)> {
        let rank = self.rank()?;
        let minor_to_major: Vec<i64> = (0..rank as i64).rev().collect();
        let tiled = sys::PJRT_Buffer_MemoryLayout_Tiled {
            struct_size: sys::PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE as usize,
            minor_to_major: minor_to_major.as_ptr(),
            minor_to_major_size: minor_to_major.len(),
            ..Default::default()
        };
        let mut layout = sys::PJRT_Buffer_MemoryLayout {
            struct_size: sys::PJRT_Buffer_MemoryLayout_STRUCT_SIZE as usize,
            extension_start: ptr::null_mut(),
            __bindgen_anon_1: sys::PJRT_Buffer_MemoryLayout__bindgen_ty_1 { tiled },
            type_: sys::PJRT_Buffer_MemoryLayout_Type::PJRT_Buffer_MemoryLayout_Type_Tiled,
        };
        let mut args = sys::PJRT_Buffer_ToHostBuffer_Args {
            struct_size: sys::PJRT_Buffer_ToHostBuffer_Args_STRUCT_SIZE as usize,
            src: self.raw,
            host_layout: &mut layout,
            dst,
            dst_size,
            ..Default::default()
        };
        // `layout` and `minor_to_major` outlive the call, as PJRT requires.
        pjrt_call!(&self.client.plugin.inner, PJRT_Buffer_ToHostBuffer, &mut args)?;
        Ok((args.dst_size, args.event))
    }

    /// Size in bytes of the dense host copy of this buffer.
    pub fn host_size_in_bytes(&self) -> Result<usize> {
        // A null `dst` only queries the size; no event is produced.
        Ok(self.to_host_buffer(ptr::null_mut(), 0)?.0)
    }

    /// Copies the buffer into `dst` (dense, row-major) and waits for the copy
    /// to finish.
    pub fn copy_to_host<T: NativeType>(&self, dst: &mut [T]) -> Result<()> {
        let needed = self.host_size_in_bytes()?;
        let given = size_of_val(dst);
        if needed != given {
            return Err(Error::InvalidHostBuffer(format!(
                "device buffer needs {needed} bytes, destination has {given}"
            )));
        }
        self.copy_into(dst.as_mut_ptr().cast(), given)
    }

    /// Copies the buffer into the `size` bytes at `dst`, its size as
    /// [`Buffer::host_size_in_bytes`] gave it, and waits for the copy.
    fn copy_into(&self, dst: *mut std::ffi::c_void, size: usize) -> Result<()> {
        let (_, event) = self.to_host_buffer(dst, size)?;
        // `dst` is borrowed only for this call: wait for the copy.
        self.client.plugin.inner.await_event(event)
    }

    /// Copies the buffer into a new byte vector (dense, row-major).
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.host_size_in_bytes()?];
        self.copy_into(out.as_mut_ptr().cast(), out.len())?;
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
