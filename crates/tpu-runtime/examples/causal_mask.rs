//! Causal mask of `f32[128, 128]`: elements above the diagonal become
//! `-inf` (as in `reference/mosaic/causal_mask.*`), with `iota`, an integer
//! tile comparison and a select.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const N: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([N, N]);
    Kernel::builder("causal_mask")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let x = k.load(&x_ref)?;
            let dims = k.dims(x);
            let row = k.iota(&dims, 0)?;
            let col = k.iota(&dims, 1)?;
            let visible = k.compare_tiles(col, Comparison::Le, row)?;
            let hidden = k.splat(f64::NEG_INFINITY, x)?;
            let result = k.select_tiles(visible, x, hidden)?;
            k.store(&out, result)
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
    let n = N as usize;
    let x: Vec<f32> = (0..n * n).map(|i| (i % 1000) as f32 - 500.0).collect();
    let expected: Vec<f32> = x
        .iter()
        .enumerate()
        .map(|(i, &v)| if i % n <= i / n { v } else { f32::NEG_INFINITY })
        .collect();
    match HostArray::f32([N, N], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
