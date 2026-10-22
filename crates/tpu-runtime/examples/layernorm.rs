//! Layer norm of `bf16[32, 256]` rows, 16 rows per grid step, computed in
//! `f32` with `f32[1, 256]` scale and bias that stay in VMEM (as in
//! `reference/mosaic/layernorm.*`).

mod common;

use std::process::ExitCode;

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{DType, Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_types::{Bf16, HostArray, spec};

const ROWS: i64 = 32;
const COLS: i64 = 256;
const BLOCK_ROWS: i64 = 16;
const EPS: f32 = 1e-5;

fn build_kernel() -> Result<Kernel, KernelError> {
    let rows = || IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]));
    let array = spec::bf16([ROWS, COLS]);
    let param = spec::f32([1, COLS]);
    Kernel::builder("layernorm")
        .grid(Grid::new([ROWS / BLOCK_ROWS]).semantics([Parallel]))
        .input(OperandSpec::blocked(array.clone(), [BLOCK_ROWS, COLS], rows()))
        .input(OperandSpec::vmem(param.clone()))
        .input(OperandSpec::vmem(param))
        .output(OperandSpec::blocked(array, [BLOCK_ROWS, COLS], rows()))
        .build(|k, args| {
            let (x_ref, scale_ref, bias_ref) = (args.input(0)?, args.input(1)?, args.input(2)?);
            let out = args.output(0)?;
            let x = k.load(&x_ref)?;
            let x = k.cast(x, DType::F32)?;
            let dims = k.dims(x);
            let count = COLS as f64;

            let sum = k.reduce_sum(x, 1)?;
            let n = k.splat(count, sum)?;
            let mean = k.div(sum, n)?;
            let mean = k.broadcast_to(mean, &dims)?;
            let centered = k.sub(x, mean)?;
            let squares = k.mul(centered, centered)?;
            let sum = k.reduce_sum(squares, 1)?;
            let variance = k.div(sum, n)?;
            let eps = k.splat(f64::from(EPS), variance)?;
            let variance = k.add(variance, eps)?;
            let inv_std = k.rsqrt(variance)?;
            let inv_std = k.broadcast_to(inv_std, &dims)?;
            let normalized = k.mul(centered, inv_std)?;

            let scale = k.load(&scale_ref)?;
            let scale = k.broadcast_to(scale, &dims)?;
            let bias = k.load(&bias_ref)?;
            let bias = k.broadcast_to(bias, &dims)?;
            let y = k.mul(normalized, scale)?;
            let y = k.add(y, bias)?;
            let y = k.cast(y, DType::BF16)?;
            k.store(&out, y)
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
    let (rows, cols) = (ROWS as usize, COLS as usize);
    let x: Vec<f32> =
        (0..rows * cols).map(|i| ((i * 29) % 83) as f32 / 8.0 - 5.0 + (i / cols) as f32).collect();
    let scale: Vec<f32> = (0..cols).map(|j| 0.5 + (j % 7) as f32 / 4.0).collect();
    let bias: Vec<f32> = (0..cols).map(|j| (j % 5) as f32 / 2.0 - 1.0).collect();

    // Reference in f64 on the bf16-rounded input, rounded to bf16 at the end.
    let mut expected = Vec::with_capacity(x.len());
    for row in x.chunks(cols) {
        let row: Vec<f64> = row.iter().map(|&v| f64::from(Bf16::from_f32(v).to_f32())).collect();
        let mean = row.iter().sum::<f64>() / cols as f64;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / cols as f64;
        let inv_std = 1.0 / (variance + f64::from(EPS)).sqrt();
        for (j, v) in row.iter().enumerate() {
            let y = (v - mean) * inv_std * f64::from(scale[j]) + f64::from(bias[j]);
            expected.push(Bf16::from_f32(y as f32).to_f32());
        }
    }
    let inputs = (
        HostArray::bf16([ROWS, COLS], &x),
        HostArray::f32([1, COLS], &scale),
        HostArray::f32([1, COLS], &bias),
    );
    match inputs {
        // One bf16 ulp is 2^-8 relative; f32 rounding differences may flip
        // the last bit.
        (Ok(x), Ok(s), Ok(b)) => common::drive(&kernel, &[x, s, b], &[(&expected, 1e-2)]),
        _ => ExitCode::FAILURE,
    }
}
