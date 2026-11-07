//! Memory-checked matmul: A[128,512] times B[512,128], with B streamed
//! through two VMEM slots. Checking interprets four loop iterations; the
//! generated TPU program retains its loop and overlaps DMA with compute.
mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const M: i64 = 128;
const K: i64 = 512;
const N: i64 = 128;
const BLOCK: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("checked_matmul")
        .checked_memory()
        .input(OperandSpec::vmem(spec::f32([M, K])))
        .input(OperandSpec::hbm(spec::f32([K, N])))
        .output(OperandSpec::vmem(spec::f32([M, N])))
        .scratch(ScratchSpec::Vmem(spec::f32([2, BLOCK, N])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, a| {
            let (lhs, rhs, output) = (a.input(0)?, a.hbm_input(1)?, a.output(0)?);
            let slots = a.take_vmem(0)?;
            let semaphores = a.take_semaphores(1)?;
            let zero = k.zeros_like(&output)?;
            let (sum, _, _) = k.stream_in(rhs, slots, semaphores, zero, |k, i, block, sum| {
                let start = k.imul(i, BLOCK as i32);
                let start = k.multiple_of(start, BLOCK as i32);
                let x = k.load(&lhs.at([Ix::All, Ix::ds(start, BLOCK)]))?;
                let y = k.load(block)?;
                let product = k.dot(x, y)?;
                k.add(sum, product)
            })?;
            k.store(&output, sum)
        })
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let (m, inner, n) = (M as usize, K as usize, N as usize);
    let a: Vec<f32> = (0..m * inner).map(|i| ((i * 7 + 3) % 5) as f32 - 2.0).collect();
    let b: Vec<f32> = (0..inner * n).map(|i| ((i * 3 + 1) % 5) as f32 - 2.0).collect();
    let mut expected = vec![0.0; m * n];
    for row in 0..m {
        for k in 0..inner {
            for col in 0..n {
                expected[row * n + col] += a[row * inner + k] * b[k * n + col];
            }
        }
    }
    match (HostArray::f32([M, K], &a), HostArray::f32([K, N], &b)) {
        (Ok(a), Ok(b)) => common::drive(&kernel, &[a, b], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
