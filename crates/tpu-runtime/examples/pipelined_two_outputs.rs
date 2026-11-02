//! Two outputs computed from one input, band by band (Kiln's e2e
//! `PipelinedTwo2dOutputs`): `out0 = 2 x`, `out1 = x + 1` on matrices of
//! any height, every operand streamed by one `emit_pipeline` through its own
//! two VMEM slots.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_two_outputs -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let band = TensorSpec::new(DType::F32, [DYNAMIC, COLS]);
    Kernel::builder("pipelined_two_outputs")
        .input(OperandSpec::hbm(band.clone()))
        .output(OperandSpec::hbm(band.clone()))
        .output(OperandSpec::hbm(band))
        .build(|k, args| {
            let src = args.hbm_input(0)?;
            let (doubled, shifted) = (args.hbm_output(0)?, args.hbm_output(1)?);
            let rows = k.dim(&src.at([]), 0)?;
            let bands = k.idiv(rows, ROWS as i32);
            let input = PipelineOperand::rows(src, [ROWS, COLS]);
            let outputs = [
                PipelineOperand::rows(doubled, [ROWS, COLS]),
                PipelineOperand::rows(shifted, [ROWS, COLS]),
            ];
            k.emit_pipeline(0, bands, &[input], &outputs, |k, step| {
                let x = k.load(&step.inputs[0])?;
                let two = k.splat(2.0, x)?;
                let y = k.mul(x, two)?;
                k.store(&step.outputs[0], y)?;
                let x = k.load(&step.inputs[0])?;
                let one = k.splat(1.0, x)?;
                let z = k.add(x, one)?;
                k.store(&step.outputs[1], z)
            })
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
    let mut cases = Vec::new();
    for bands in [1i64, 5] {
        let rows = bands * ROWS;
        let x: Vec<f32> =
            (0..rows * COLS).map(|i| ((i / COLS + i % COLS) % 7 - 3) as f32).collect();
        let doubled: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        let shifted: Vec<f32> = x.iter().map(|v| v + 1.0).collect();
        let Ok(input) = HostArray::f32([rows, COLS], &x) else {
            return ExitCode::FAILURE;
        };
        let out = TensorSpec::new(DType::F32, [rows, COLS]);
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![out.clone(), out],
            expected: vec![(doubled, 0.0), (shifted, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
