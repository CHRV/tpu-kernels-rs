//! Where programs run and arrays live: a TPU core through PJRT, or nowhere
//! ([`TpuDevice::Check`], which keeps the programs for tests).

mod check;
mod pjrt;

use std::sync::Arc;

use tpu_types::{HostArray, TensorSpec};

use crate::{Error, TpuDevice};

pub(crate) use check::note_stand_in;
pub use check::take_checked_programs;

/// An array an [`Engine`] holds, until [`Engine::free`].
pub(crate) type BufferId = u64;

/// A StableHLO module (a `tpu_hlo::Graph` printed) and the signature of its
/// `@main`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) struct Program {
    /// The module. Engines keep compiled programs by their text.
    pub(crate) text: String,
    /// Types of the arguments.
    pub(crate) inputs: Vec<TensorSpec>,
    /// Types of the results.
    pub(crate) outputs: Vec<TensorSpec>,
}

/// Runs programs on arrays it holds.
pub(crate) trait Engine: Send + Sync {
    /// Copies `array` into the engine.
    fn upload(&self, array: HostArray) -> Result<BufferId, Error>;
    /// Copies every array of `arrays` into the engine, one call for all of
    /// them (an engine across threads pays one round trip). On an error, none
    /// of them stays.
    fn upload_all(&self, arrays: Vec<HostArray>) -> Result<Vec<BufferId>, Error> {
        let mut ids = Vec::with_capacity(arrays.len());
        for array in arrays {
            match self.upload(array) {
                Ok(id) => ids.push(id),
                Err(error) => {
                    for id in ids {
                        self.free(id);
                    }
                    return Err(error);
                }
            }
        }
        Ok(ids)
    }
    /// Copies an array out of the engine.
    fn download(&self, buffer: BufferId) -> Result<HostArray, Error>;
    /// Forgets an array. Unknown ids are ignored.
    fn free(&self, buffer: BufferId);
    /// Runs `program` on `inputs` (one array per argument, which stay
    /// valid) and keeps its results, returned in order.
    fn run(&self, program: &Arc<Program>, inputs: &[BufferId]) -> Result<Vec<BufferId>, Error>;
    /// Whether operations the backend does not have give zeros instead of an
    /// error (`BURN_TPU_CHECK_STAND_INS`, check devices only).
    fn stands_in(&self) -> bool {
        false
    }
}

/// The engine of `device`.
pub(crate) fn open(device: TpuDevice) -> Result<Arc<dyn Engine>, Error> {
    Ok(match device {
        TpuDevice::Tpu(core) => Arc::new(pjrt::Pjrt::start(usize::from(core))?),
        TpuDevice::Check(_) => Arc::new(check::Check::new(
            std::env::var_os("BURN_TPU_CHECK_STAND_INS").is_some_and(|v| v == "1"),
        )),
    })
}
