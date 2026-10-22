//! `pl.when` with and without else, `lax.cond` with a result and a loop with
//! a step, as in `reference/mosaic/when_else.*`, on a grid of 2.
//!
//! Iteration 0 leaves `2x + 6`, iteration 1 leaves `1 - x + 6`, which is
//! what the whole-array output holds at the end.

mod common;

use std::process::ExitCode;

use tpu_kernel::{DimensionSemantics, Grid, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([8, 128]);
    Kernel::builder("control_flow")
        .grid(Grid::new([2]).semantics([DimensionSemantics::Arbitrary]))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.output(0)?);
            let step = k.program_id(0)?;

            let first = k.eq(step, 0);
            k.when_else(
                first,
                |k| {
                    let x = k.load(&x_ref)?;
                    k.store(&out, x)
                },
                |k| {
                    let x = k.load(&x_ref)?;
                    let zeros = k.splat(0.0, x)?;
                    let negated = k.sub(zeros, x)?;
                    k.store(&out, negated)
                },
            )?;

            // `lax.cond(step == 1, c + 1, c * 2)(out)`.
            let current = k.load(&out)?;
            let second = k.eq(step, 1);
            let value = k.cond(
                second,
                current,
                |k| {
                    let one = k.splat(1.0, current)?;
                    k.add(current, one)
                },
                |k| {
                    let two = k.splat(2.0, current)?;
                    k.mul(current, two)
                },
            )?;

            // Adds 0 + 2 + 4.
            let total = k.fori_loop_step(0, 6, 2, value, |k, j, acc| {
                let j = k.broadcast(j, acc)?;
                k.add(acc, j)
            })?;
            k.store(&out, total)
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
    let x: Vec<f32> = (0..8 * 128).map(|i| (i % 64) as f32 - 20.0).collect();
    let expected: Vec<f32> = x.iter().map(|v| 7.0 - v).collect();
    match HostArray::f32([8, 128], &x) {
        Ok(x) => common::drive(&kernel, &[x], &[(&expected, 0.0)]),
        Err(_) => ExitCode::FAILURE,
    }
}
