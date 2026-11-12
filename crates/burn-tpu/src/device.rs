//! The devices of the backend: a TPU core, or a device that only checks.

use burn_backend::{BoolStore, DType, DeviceId, DeviceOps, DeviceSettings};
use burn_std::device::Device;

/// The `DeviceId::type_id` of this backend's devices. Burn's own router
/// devices take 254 and 255; nothing in Burn checks the others.
const TYPE_ID: u16 = 200;

/// The bit of `DeviceId::index_id` that marks a [`TpuDevice::Check`]; TPU
/// cores use their index, below it.
const CHECK_BIT: u16 = 1 << 15;

/// Where a [`crate::Tpu`] tensor's programs run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TpuDevice {
    /// A TPU core, numbered like `tpu_runtime::Runtime` numbers them. The
    /// plugin is found through `TPU_LIBRARY_PATH` (and the compilation
    /// cache through `TPU_COMPILATION_CACHE_DIR`).
    Tpu(u16),
    /// No hardware: programs are built as for a TPU and kept
    /// ([`crate::take_checked_programs`]), and every result reads as zeros.
    /// For tests of the lowering without a TPU. Each number is a device of
    /// its own, with its own client: tests running side by side each take
    /// one, so that one test's sync does not run another's operations.
    ///
    /// With `BURN_TPU_CHECK_STAND_INS=1`, an operation the backend does not
    /// have yet gives zeros too, instead of an error, and its name is printed
    /// once on stderr: a whole model or training loop then runs through,
    /// listing everything it lacks.
    Check(u16),
}

impl Default for TpuDevice {
    fn default() -> Self {
        TpuDevice::Tpu(0)
    }
}

impl Device for TpuDevice {
    fn from_id(device_id: DeviceId) -> Self {
        // `Device::from_id` cannot fail: an id of another type is a bug of
        // the caller, as in Burn's own devices.
        assert_eq!(device_id.type_id, TYPE_ID, "not a burn-tpu device id");
        match device_id.index_id {
            index if index & CHECK_BIT != 0 => TpuDevice::Check(index & !CHECK_BIT),
            core => TpuDevice::Tpu(core),
        }
    }

    fn to_id(&self) -> DeviceId {
        let index_id = match self {
            TpuDevice::Tpu(core) => *core,
            TpuDevice::Check(number) => CHECK_BIT | number,
        };
        DeviceId { type_id: TYPE_ID, index_id }
    }
}

impl DeviceOps for TpuDevice {
    fn defaults(&self) -> DeviceSettings {
        // 32-bit integers: the TPU's kernels have no 64-bit ones.
        DeviceSettings::new(
            DType::F32,
            DType::I32,
            DType::Bool(BoolStore::Native),
            Default::default(),
        )
    }
}
