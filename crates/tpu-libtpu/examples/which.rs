//! Prints the `libtpu.so` that `Runtime::from_env` would load, how it was
//! identified and what the policy says, without loading it (no TPU needed):
//!
//! ```sh
//! cargo run -p tpu-libtpu --example which
//! TPU_LIBTPU_VERSION=0.0.53.1 cargo run -p tpu-libtpu --example which
//! ```

use std::process::ExitCode;

use tpu_libtpu::{Lock, Policy, Probe, resolve};

fn main() -> ExitCode {
    let probe = Probe::from_env();
    let result = Lock::embedded().and_then(|lock| {
        let libtpu = resolve(&probe, lock)?;
        println!("{}", libtpu.describe());
        println!("sha256 {} ({:?})", tpu_libtpu::hex(&libtpu.sha256), libtpu.hashed_by);
        let verdict = Policy::from_env(&probe.env)?.check(&libtpu, lock)?;
        println!("{}", verdict.unwrap_or_else(|| "policy: load".to_owned()));
        Ok(())
    });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
