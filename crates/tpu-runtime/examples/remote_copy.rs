//! A barrier with a peer, then a remote DMA of the whole array to it, as in
//! `reference/mosaic/remote_copy.*`.
//!
//! The peer is device 0 by default, this device itself, which a single chip
//! can run: the barrier and the DMA then loop back. `--peer=N` names another
//! logical device; that needs a multi-device program, which the runtime does
//! not run yet, so use it with `--emit-mosaic`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

fn build_kernel(peer: i32) -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("remote_copy")
        .collective_id(0)
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |k, args| {
            let (x, out) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let barrier = k.barrier_semaphore()?;
            k.signal_remote(barrier, 1, peer);
            k.wait_signal(barrier, 1);
            let copy = k.copy_remote(x, out, send, receive, peer)?;
            let _ = k.wait_remote(copy);
            Ok(())
        })
}

fn main() -> ExitCode {
    let peer = std::env::args()
        .find_map(|a| a.strip_prefix("--peer=").and_then(|n| n.parse().ok()))
        .unwrap_or(0);
    let kernel = match build_kernel(peer) {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let x: Vec<f32> = (0..8 * 128).map(|i| i as f32 * 0.5 - 3.0).collect();
    match HostArray::f32([8, 128], &x) {
        Ok(input) => common::drive(&kernel, &[input], &[(&x, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
