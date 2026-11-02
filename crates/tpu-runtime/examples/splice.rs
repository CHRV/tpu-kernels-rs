//! StableHLO spliced into a kernel body (Kiln's e2e
//! `SpliceStablehloIntoKernelBody` and `SpliceStablehloLegalizesChlo`):
//! `out0 = (a + b) * a`, computed in `f64` by the module (demoted to `f32`,
//! which the TPU has), and `out1 = 2 a` from a CHLO broadcast of a scalar
//! constant (legalized, the broadcast folded). The kernel needs libtpu's HLO
//! passes, so its custom call says `"needs_hlo_passes": true`.
//!
//! ```text
//! cargo run -p tpu-runtime --example splice -- --emit
//! ```

mod common;

use std::process::ExitCode;

use tpu_kernel::{Grid, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

const SUM_TIMES_A: &str = r#"
    module {
      func.func @main(%a: tensor<8x128xf32>, %b: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %a64 = stablehlo.convert %a : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %b64 = stablehlo.convert %b : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %sum64 = stablehlo.add %a64, %b64 : tensor<8x128xf64>
        %sum = stablehlo.convert %sum64 : (tensor<8x128xf64>) -> tensor<8x128xf32>
        %out = stablehlo.multiply %sum, %a : tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    }"#;

const TWICE: &str = r#"
    module {
      func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %two = stablehlo.constant dense<2.0> : tensor<f32>
        %out = chlo.broadcast_multiply %a, %two : (tensor<8x128xf32>, tensor<f32>) -> tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    }"#;

fn build_kernel() -> Result<Kernel, KernelError> {
    let t = spec::f32([ROWS, COLS]);
    Kernel::builder("splice")
        .grid(Grid::new([1]))
        .input(OperandSpec::vmem(t.clone()))
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let (a, b) = (k.load(&args.input(0)?)?, k.load(&args.input(1)?)?);
            let product = k.splice_stablehlo(SUM_TIMES_A, &[a, b])?;
            k.store(&args.output(0)?, product)?;
            let twice = k.splice_stablehlo(TWICE, &[a])?;
            k.store(&args.output(1)?, twice)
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
    // Small exact values of both signs, so that the results are exact.
    let n = ROWS * COLS;
    let a: Vec<f32> = (0..n).map(|i| (i / COLS - 4) as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| (i % COLS % 8) as f32 * 0.25).collect();
    let product: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x + y) * x).collect();
    let twice: Vec<f32> = a.iter().map(|x| 2.0 * x).collect();
    match (HostArray::f32([ROWS, COLS], &a), HostArray::f32([ROWS, COLS], &b)) {
        (Ok(a), Ok(b)) => common::drive(&kernel, &[a, b], &[(&product, 0.0), (&twice, 0.0)]),
        _ => ExitCode::FAILURE,
    }
}
