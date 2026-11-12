//! An engine that runs nothing: it keeps every program it is given, for a
//! test to verify (`tools/mosaic/check_hlo.py`), and answers with zeros.

use std::collections::{BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tpu_types::HostArray;

use super::{BufferId, Engine, Program};
use crate::{Error, lock};

/// The most text a thread keeps for [`take_checked_programs`]: a long run
/// that never takes its programs (a server, a training loop) keeps the last
/// ones only, which a model's programs, of megabytes each, would otherwise
/// fill the memory with.
const KEPT: usize = 256 << 20;

thread_local! {
    /// Programs this thread had a [`Check`] engine run since the last
    /// [`take_checked_programs`], at most [`KEPT`] bytes: the engine runs on the
    /// thread that reads or syncs, so tests running side by side keep their
    /// own.
    static PROGRAMS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The StableHLO modules the [`crate::TpuDevice::Check`] device was asked
/// to run, on this thread, since the last call, in order (the last 256 MiB
/// of them).
pub fn take_checked_programs() -> Vec<String> {
    PROGRAMS.with(|programs| std::mem::take(&mut *programs.borrow_mut()))
}

/// The operations that stood in as zeros, each printed the first time.
static STOOD_IN: Mutex<BTreeSet<String>> = Mutex::new(BTreeSet::new());

/// Prints `operation` on stderr, unless it stood in before.
pub(crate) fn note_stand_in(operation: &str) {
    if lock(&STOOD_IN).insert(operation.to_owned()) {
        eprintln!("burn-tpu check: {operation} stands in as zeros");
    }
}

/// The arrays of the check device.
pub(crate) struct Check {
    arrays: Mutex<HashMap<BufferId, HostArray>>,
    next: AtomicU64,
    stand_ins: bool,
}

impl Check {
    /// A check engine; with `stand_ins`, operations the backend does not
    /// have give zeros.
    pub(crate) fn new(stand_ins: bool) -> Self {
        Self { arrays: Mutex::default(), next: AtomicU64::new(0), stand_ins }
    }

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
        PROGRAMS.with(|programs| {
            let mut programs = programs.borrow_mut();
            programs.push(program.text.clone());
            let mut kept: usize = programs.iter().map(String::len).sum();
            while kept > KEPT && programs.len() > 1 {
                kept -= programs.remove(0).len();
            }
        });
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

    fn stands_in(&self) -> bool {
        self.stand_ins
    }
}
