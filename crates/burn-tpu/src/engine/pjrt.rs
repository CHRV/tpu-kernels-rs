//! TPU cores through PJRT, driven by a thread of their own.
//!
//! `tpu_runtime`'s arrays and programs are not `Send` (they share the client
//! through an `Rc`), while a Burn client must be; and libtpu takes one client
//! per process. So one thread owns the runtime, every array and every
//! compiled program, and the engine of each core sends it commands.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tpu_runtime::{CompiledProgram, DeviceArray, Runtime};
use tpu_types::HostArray;

use super::{BufferId, Engine, Program};
use crate::Error;
use crate::lru::{Lru, Stats};

enum Command {
    Upload(BufferId, usize, HostArray, Sender<Result<(), Error>>),
    UploadAll(usize, Vec<(BufferId, HostArray)>, Sender<Result<(), Error>>),
    Download(BufferId, Sender<Result<HostArray, Error>>),
    Free(BufferId),
    Run(usize, Arc<Program>, Vec<BufferId>, Vec<BufferId>, Sender<Result<(), Error>>),
}

/// The thread that owns the runtime.
struct Thread {
    commands: Sender<Command>,
    /// Ids of arrays, shared by every core so that they never collide.
    next: AtomicU64,
    cores: usize,
}

/// The thread, started by the first engine.
static THREAD: OnceLock<Result<Arc<Thread>, String>> = OnceLock::new();

/// The engine of one core.
pub(crate) struct Pjrt {
    thread: Arc<Thread>,
    core: usize,
}

impl Pjrt {
    /// The engine of core `core` of the plugin of `TPU_LIBRARY_PATH`.
    pub(crate) fn start(core: usize) -> Result<Self, Error> {
        let thread = THREAD.get_or_init(|| spawn().map(Arc::new)).clone().map_err(Error::Engine)?;
        if core >= thread.cores {
            return Err(Error::Engine(format!(
                "there is no TPU core {core}: the plugin has {}",
                thread.cores
            )));
        }
        Ok(Self { thread, core })
    }

    fn send<T>(
        &self,
        command: impl FnOnce(Sender<Result<T, Error>>) -> Command,
    ) -> Result<T, Error> {
        let (reply, answer) = channel();
        self.thread.commands.send(command(reply)).map_err(|_| stopped())?;
        answer.recv().map_err(|_| stopped())?
    }

    fn fresh(&self) -> BufferId {
        self.thread.next.fetch_add(1, Ordering::Relaxed)
    }
}

fn stopped() -> Error {
    Error::Engine("the PJRT thread stopped".to_owned())
}

/// Starts the thread and waits until it has opened the runtime.
fn spawn() -> Result<Thread, String> {
    let (commands, receiver) = channel();
    let (ready, started) = channel();
    std::thread::Builder::new()
        .name("burn-tpu".to_owned())
        .spawn(move || serve(&receiver, &ready))
        .map_err(|e| format!("cannot start the PJRT thread: {e}"))?;
    let cores = started.recv().map_err(|_| "the PJRT thread stopped".to_owned())??;
    Ok(Thread { commands, next: AtomicU64::new(0), cores })
}

impl Engine for Pjrt {
    fn upload(&self, array: HostArray) -> Result<BufferId, Error> {
        let id = self.fresh();
        self.send(|reply| Command::Upload(id, self.core, array, reply))?;
        Ok(id)
    }

    fn upload_all(&self, arrays: Vec<HostArray>) -> Result<Vec<BufferId>, Error> {
        let ids: Vec<BufferId> = arrays.iter().map(|_| self.fresh()).collect();
        let uploads = ids.iter().copied().zip(arrays).collect();
        self.send(|reply| Command::UploadAll(self.core, uploads, reply))?;
        Ok(ids)
    }

    fn download(&self, buffer: BufferId) -> Result<HostArray, Error> {
        self.send(|reply| Command::Download(buffer, reply))
    }

    fn free(&self, buffer: BufferId) {
        // A stopped thread has freed everything already.
        let _ = self.thread.commands.send(Command::Free(buffer));
    }

    fn run(&self, program: &Arc<Program>, inputs: &[BufferId]) -> Result<Vec<BufferId>, Error> {
        let outputs: Vec<BufferId> = program.outputs.iter().map(|_| self.fresh()).collect();
        let (program, inputs, ids) = (program.clone(), inputs.to_vec(), outputs.clone());
        self.send(|reply| Command::Run(self.core, program, inputs, ids, reply))?;
        Ok(outputs)
    }
}

/// The thread's loop: opens the runtime, then answers commands as long as
/// the process runs.
fn serve(commands: &Receiver<Command>, ready: &Sender<Result<usize, String>>) {
    let opened = Runtime::from_env().and_then(|runtime| {
        (0..runtime.num_devices())
            .map(|core| runtime.for_device(core))
            .collect::<Result<Vec<_>, _>>()
    });
    let cores = match opened {
        Ok(cores) => cores,
        Err(e) => {
            let _ = ready.send(Err(format!("cannot open the TPU: {e}")));
            return;
        }
    };
    let _ = ready.send(Ok(cores.len()));
    let mut arrays: HashMap<BufferId, DeviceArray> = HashMap::new();
    // Unlike the structural cache, these entries own loaded PJRT executables.
    let capacity = std::env::var("BURN_TPU_EXECUTABLE_CACHE_SIZE")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(32);
    let diagnostics = crate::diagnostics();
    let mut programs: Vec<Lru<String, CompiledProgram>> =
        cores.iter().map(|_| Lru::new(capacity)).collect();
    let (mut runs, mut compile_ms) = (0u64, 0u128);
    let missing = |id: BufferId| Error::Engine(format!("no array {id}"));
    while let Ok(command) = commands.recv() {
        match command {
            Command::Upload(id, core, array, reply) => {
                let result = cores[core].upload(&array).map(|a| {
                    arrays.insert(id, a);
                });
                let _ = reply.send(result.map_err(Error::from));
            }
            Command::UploadAll(core, uploads, reply) => {
                // All or none: the arrays of a failed upload are dropped with
                // the partial results.
                let devices = uploads
                    .iter()
                    .map(|(_, array)| cores[core].upload(array))
                    .collect::<Result<Vec<_>, _>>();
                let result = devices.map(|devices| {
                    arrays.extend(uploads.iter().map(|(id, _)| *id).zip(devices));
                });
                let _ = reply.send(result.map_err(Error::from));
            }
            Command::Download(id, reply) => {
                let result =
                    arrays.get(&id).ok_or_else(|| missing(id)).and_then(|a| Ok(a.to_host()?));
                let _ = reply.send(result);
            }
            Command::Free(id) => {
                arrays.remove(&id);
            }
            Command::Run(core, program, inputs, outputs, reply) => {
                let mut run = || -> Result<(), Error> {
                    let compiled = &mut programs[core];
                    let executable = match compiled.get(program.text.as_str()) {
                        Some(executable) => executable,
                        None => {
                            let start = Instant::now();
                            let executable = cores[core].compile_stablehlo(
                                program.text.clone(),
                                program.inputs.clone(),
                                program.outputs.clone(),
                                Vec::new(),
                            )?;
                            let elapsed = start.elapsed().as_millis();
                            compile_ms += elapsed;
                            if diagnostics {
                                let mut hash = DefaultHasher::new();
                                program.text.hash(&mut hash);
                                eprintln!(
                                    "burn-tpu compile core={core} hash={:016x} text_bytes={} inputs={} outputs={} ms={elapsed}",
                                    hash.finish(),
                                    program.text.len(),
                                    program.inputs.len(),
                                    program.outputs.len()
                                );
                            }
                            compiled.insert(program.text.clone(), executable)
                        }
                    };
                    let args = inputs
                        .iter()
                        .map(|id| arrays.get(id).ok_or_else(|| missing(*id)))
                        .collect::<Result<Vec<_>, _>>()?;
                    let results = executable.run_device(&args)?;
                    for (id, array) in outputs.iter().zip(results) {
                        arrays.insert(*id, array);
                    }
                    Ok(())
                };
                let result = run();
                runs += 1;
                if diagnostics && runs.is_multiple_of(50) {
                    let bytes: usize =
                        arrays.values().filter_map(|a| a.spec().size_in_bytes()).sum();
                    let cache: Stats = programs.iter().map(Lru::stats).sum();
                    let text_bytes: usize =
                        programs.iter().flat_map(Lru::keys).map(String::len).sum();
                    eprintln!(
                        "burn-tpu engine runs={runs} hits={} misses={} evictions={} compile_ms={compile_ms} entries={} text_bytes={text_bytes} buffers={} logical_bytes={bytes}",
                        cache.hits,
                        cache.misses,
                        cache.evictions,
                        cache.entries,
                        arrays.len()
                    );
                }
                let _ = reply.send(result);
            }
        }
    }
}
