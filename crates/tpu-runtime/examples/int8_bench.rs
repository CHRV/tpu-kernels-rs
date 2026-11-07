//! Compare resident INT8 and BF16 projections on one TPU, with host-side
//! symmetric quantization and an output-error check. `--emit-mosaic` verifies
//! the INT8 kernel without hardware.
use std::time::Instant;

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{DType, DotOptions, Grid, IndexMap, Kernel, KernelError, OperandSpec};
use tpu_runtime::{ExportOptions, Runtime, lower};
use tpu_types::{HostArray, spec};

const K: i64 = 2048;
const N: i64 = 2048;
const BLOCK: i64 = 128;

fn projection(rows: i64, int8: bool) -> Result<Kernel, KernelError> {
    let input = |shape| if int8 { spec::s8(shape) } else { spec::bf16(shape) };
    let x_map = IndexMap::new(|b, _| Ok(vec![b.constant(0), b.constant(0)]));
    let w_map = IndexMap::new(|b, g| Ok(vec![g[0], b.constant(0)]));
    let out_map = IndexMap::new(|b, g| Ok(vec![b.constant(0), g[0]]));
    let mut builder = Kernel::builder(if int8 { "int8_projection" } else { "bf16_projection" })
        .grid(Grid::new([N / BLOCK]).semantics([Parallel]))
        .input(OperandSpec::blocked(input([rows, K]), [rows, K], x_map))
        .input(OperandSpec::blocked(input([N, K]), [BLOCK, K], w_map));
    if int8 {
        builder = builder.input(OperandSpec::vmem(spec::f32([1, BLOCK])));
    }
    builder.output(OperandSpec::blocked(spec::f32([rows, N]), [rows, BLOCK], out_map)).build(
        move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let w = b.load(&args.input(1)?)?;
            let out = b.dot_with(x, w, DotOptions { transpose_rhs: true, ..Default::default() })?;
            let mut out = if int8 { b.cast(out, DType::F32)? } else { out };
            if int8 {
                let scale = b.load(&args.input(2)?)?;
                let scale = b.broadcast_to(scale, &[rows, BLOCK])?;
                out = b.mul(out, scale)?;
            }
            b.store(&args.output(0)?, out)
        },
    )
}

fn quantize(values: &[f32]) -> (Vec<i8>, f32) {
    let max = values.iter().fold(0f32, |a, &x| a.max(x.abs()));
    let scale = if max == 0. { 1. } else { max / 127. };
    (values.iter().map(|&x| (x / scale).round().clamp(-127., 127.) as i8).collect(), scale)
}

fn values(count: usize, mut state: u32) -> Vec<f32> {
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / 8_388_608. - 1.) * 0.1
        })
        .collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--emit-mosaic") {
        let int8 = !std::env::args().any(|a| a == "--bf16");
        let rows = if std::env::args().any(|a| a == "--rows128") { 128 } else { 16 };
        print!("{}", lower(&projection(rows, int8)?, ExportOptions::default())?.mosaic);
        return Ok(());
    }
    let runtime = Runtime::from_env()?;
    let weights = values((N * K) as usize, 17);
    let start = Instant::now();
    let (qw, sw) = quantize(&weights);
    println!(
        "weight quantization on host: {:.3} ms (one-time for this matrix)",
        start.elapsed().as_secs_f64() * 1e3
    );
    let w_bf = runtime.upload(&HostArray::bf16([N, K], &weights)?)?;
    let w_i8 = runtime.upload(&HostArray::s8([N, K], &qw)?)?;
    for rows in [16i64, 128] {
        let x = values((rows * K) as usize, 7919);
        let start = Instant::now();
        let (qx, sx) = quantize(&x);
        let quant_ms = start.elapsed().as_secs_f64() * 1e3;
        let x_bf = runtime.upload(&HostArray::bf16([rows, K], &x)?)?;
        let x_i8 = runtime.upload(&HostArray::s8([rows, K], &qx)?)?;
        let scale = runtime.upload(&HostArray::f32([1, BLOCK], &[sx * sw; BLOCK as usize])?)?;
        let bf = runtime.compile(&projection(rows, false)?)?;
        let i8 = runtime.compile(&projection(rows, true)?)?;
        for _ in 0..3 {
            bf.run_device(&[&x_bf, &w_bf])?;
            i8.run_device(&[&x_i8, &w_i8, &scale])?;
        }
        let bf_out = bf.run_device(&[&x_bf, &w_bf])?.remove(0).to_host()?.to_f32()?;
        let i8_out = i8.run_device(&[&x_i8, &w_i8, &scale])?.remove(0).to_host()?.to_f32()?;
        let (mut error, mut reference, mut max_abs) = (0f64, 0f64, 0f32);
        for (&a, &b) in bf_out.iter().zip(&i8_out) {
            let d = f64::from(a - b);
            error += d * d;
            reference += f64::from(a) * f64::from(a);
            max_abs = max_abs.max((a - b).abs());
        }
        for (row, col) in [(0usize, 0usize), (0, 127), (rows as usize - 1, N as usize - 1)] {
            let exact: i32 = (0..K as usize)
                .map(|k| i32::from(qx[row * K as usize + k]) * i32::from(qw[col * K as usize + k]))
                .sum();
            let expected = exact as f32 * (sx * sw);
            let got = i8_out[row * N as usize + col];
            if !got.is_finite() || (got - expected).abs() > 1e-4 {
                return Err(
                    format!("INT8 output mismatch at ({row}, {col}): {got} vs {expected}").into()
                );
            }
        }
        if !error.is_finite() || reference <= 0. || (error / reference).sqrt() > 0.03 {
            return Err("INT8 projection differs unexpectedly from BF16".into());
        }
        for (label, compiled, args) in
            [("bf16", &bf, vec![&x_bf, &w_bf]), ("int8", &i8, vec![&x_i8, &w_i8, &scale])]
        {
            let start = Instant::now();
            for _ in 0..30 {
                compiled.run_device(&args)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1000. / 30.;
            let tops = 2. * rows as f64 * K as f64 * N as f64 / (ms * 1e9);
            println!(
                "rows={rows} {label}: {ms:.4} ms/call, {tops:.3} TOPS (host elapsed, weights resident)"
            );
        }
        println!(
            "rows={rows}: host activation quantization {quant_ms:.4} ms; INT8 vs BF16 normalized RMSE {:.6}, max abs error {max_abs:.6}",
            (error / reference).sqrt()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::quantize;

    #[test]
    fn symmetric_quantization_handles_zero_and_signed_values() {
        let (zero, scale) = quantize(&[0., 0.]);
        assert_eq!(zero, [0, 0]);
        assert_eq!(scale, 1.);
        let (q, scale) = quantize(&[-2., 0., 1., 2.]);
        assert_eq!(q, [-127, 0, 64, 127]);
        assert!((scale - 2. / 127.).abs() < f32::EPSILON);
    }
}
