//! Two runs of `out = x * y + 2` where the second takes the first's output
//! and the weights `y` without a trip through the host: the arrays stay in
//! TPU memory (`Runtime::upload`, `CompiledKernel::run_device`).

use std::process::ExitCode;

use mosaic_export::ExportOptions;
use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_runtime::{Runtime, lower};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("mul_add")
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (x, y, out) = (args.input(0)?, args.input(1)?, args.output(0)?);
            let (x, y) = (k.load(&x)?, k.load(&y)?);
            let xy = k.mul(x, y)?;
            let two = k.splat(2.0, xy)?;
            let result = k.add(xy, two)?;
            k.store(&out, result)
        })
}

fn run() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let kernel = build_kernel()?;
    if std::env::args().any(|f| f == "--emit-mosaic") {
        print!("{}", lower(&kernel, ExportOptions::default())?.mosaic);
        return Ok(ExitCode::SUCCESS);
    }
    let n = (ROWS * COLS) as usize;
    let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.01).collect();
    let y: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.25 - 0.5).collect();
    let step = |v: f32, w: f32| v * w + 2.0;
    let expected: Vec<f32> = x.iter().zip(&y).map(|(&a, &b)| step(step(a, b), b)).collect();

    let runtime = Runtime::from_env()?;
    let compiled = runtime.compile(&kernel)?;
    let x = runtime.upload(&HostArray::f32([ROWS, COLS], &x)?)?;
    let y = runtime.upload(&HostArray::f32([ROWS, COLS], &y)?)?;
    let first = compiled.run_device(&[&x, &y])?;
    let second = compiled.run_device(&[&first[0], &y])?;
    let got = second[0].to_host()?.to_f32()?;
    let max_error = got.iter().zip(&expected).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
    println!("device_chain: [0..4] = {:?}, max error = {max_error}", &got[..4]);
    Ok(if max_error <= 1e-5 { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

fn main() -> ExitCode {
    run().unwrap_or_else(|e| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    })
}
