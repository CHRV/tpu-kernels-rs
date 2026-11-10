//! An engine that runs nothing: it keeps every program it is given, for a
//! test to verify (`tools/mosaic/check_hlo.py`), and answers with zeros.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tpu_types::HostArray;

use super::{BufferId, Engine, Program};
use crate::Error;

/// Programs given to every [`Check`] engine since the last
/// [`take_checked_programs`].
static PROGRAMS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The StableHLO modules the [`crate::TpuDevice::Check`] device was asked
/// to run since the last call, in order (for every thread of the process).
pub fn take_checked_programs() -> Vec<String> {
    std::mem::take(&mut *lock(&PROGRAMS))
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The arrays of the check device.
#[derive(Default)]
pub(crate) struct Check {
    arrays: Mutex<HashMap<BufferId, HostArray>>,
    next: AtomicU64,
}

impl Check {
    fn keep(&self, array: HostArray) -> BufferId {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        lock(&self.arrays).insert(id, array);
        id
    }
}

impl Engine for Check {
    fn upload(&self, array: HostArray) -> Result<BufferId, Error> {
        Ok(self.keep(array))
    }

    fn download(&self, buffer: BufferId) -> Result<HostArray, Error> {
        lock(&self.arrays)
            .get(&buffer)
            .cloned()
            .ok_or_else(|| Error::Engine(format!("no array {buffer}")))
    }

    fn free(&self, buffer: BufferId) {
        lock(&self.arrays).remove(&buffer);
    }

    fn run(&self, program: &Arc<Program>, inputs: &[BufferId]) -> Result<Vec<BufferId>, Error> {
        {
            let arrays = lock(&self.arrays);
            for (index, (id, spec)) in inputs.iter().zip(&program.inputs).enumerate() {
                let given =
                    arrays.get(id).ok_or_else(|| Error::Engine(format!("no array {id}")))?;
                if given.spec() != spec {
                    return Err(Error::Engine(format!(
                        "argument {index} is {:?}, the program takes {spec:?}",
                        given.spec()
                    )));
                }
            }
        }
        lock(&PROGRAMS).push(program.text.clone());
        program
            .outputs
            .iter()
            .map(|spec| {
                let size = spec.size_in_bytes().unwrap_or(0);
                let zeros = HostArray::from_bytes(spec.clone(), vec![0; size])
                    .map_err(|e| Error::Data(e.0))?;
                Ok(self.keep(zeros))
            })
            .collect()
    }
}
