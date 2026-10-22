//! Scalar prefetch, as in `reference/mosaic/scalar_prefetch.*`: a table in
//! SMEM drives the multiplier of each block, the input blocks are fetched in
//! reverse order, and an SMEM scratch holds the multiplier.
//!
//! `out[block i] = x[block 3 - i] * table[i]`.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Grid, IndexMap, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const BLOCK: usize = 8 * 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = spec::f32([32, 128]);
    Kernel::builder("scalar_prefetch")
        .grid(Grid::new([4]))
        .scalar_prefetch(spec::s32([4]))
        .input(OperandSpec::blocked(
            array.clone(),
            [8, 128],
            IndexMap::new(|b, grid| Ok(vec![b.isub(3, grid[0]), b.constant(0)])),
        ))
        .output(OperandSpec::blocked(
            array,
            [8, 128],
            IndexMap::new(|b, grid| Ok(vec![grid[0], b.constant(0)])),
        ))
        .scratch(ScratchSpec::Smem(spec::s32([1])))
        .build(|k, args| {
            let (table, x_ref, out) = (args.prefetch(0)?, args.input(0)?, args.output(0)?);
            let multiplier = args.take_smem(0)?;
            let step = k.program_id(0)?;
            let value = k.smem_load(&table, &[step.into()])?;
            k.smem_store(&multiplier, &[0.into()], value)?;

            let x = k.load(&x_ref)?;
            let scale = k.smem_load(&multiplier, &[0.into()])?;
            let scale = k.to_float(scale);
            let scale = k.broadcast_float(scale, x)?;
            let product = k.mul(x, scale)?;
            k.store(&out, product)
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
    let table = [3, -1, 2, 5];
    let x: Vec<f32> = (0..4 * BLOCK).map(|i| (i % 100) as f32 - 30.0).collect();
    let expected: Vec<f32> = (0..4 * BLOCK)
        .map(|i| x[(3 - i / BLOCK) * BLOCK + i % BLOCK] * table[i / BLOCK] as f32)
        .collect();
    match (HostArray::s32([4], &table), HostArray::f32([32, 128], &x)) {
        (Ok(table), Ok(x)) => common::drive(&kernel, &[table, x], &[(&expected, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
