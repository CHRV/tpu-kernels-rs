//! An input streamed through more than two VMEM slots (Kiln's e2e
//! `PipelinedMultiSlotInput`): `out = 3 x + 1` on matrices of any height,
//! the input's copies running `slots - 1` 8-row bands ahead of the band the
//! body works on (`PipelineOperand::num_slots`), for step counts below, at
//! and above the slot count.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_multi_slot -- --emit
//! cargo run -p tpu-runtime --example pipelined_multi_slot -- --slots 4
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel(slots: i32) -> Result<Kernel, KernelError> {
    let band = TensorSpec::new(DType::F32, [DYNAMIC, COLS]);
    Kernel::builder(format!("pipelined_multi_slot_{slots}"))
        .input(OperandSpec::hbm(band.clone()))
        .output(OperandSpec::hbm(band))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let rows = k.dim(&src.at([]), 0)?;
            let bands = k.idiv(rows, ROWS as i32);
            let input = PipelineOperand::rows(src, [ROWS, COLS]).num_slots(slots);
            let output = PipelineOperand::rows(dst, [ROWS, COLS]);
            k.emit_pipeline(0, bands, &[input], &[output], |k, step| {
                let x = k.load(&step.inputs[0])?;
                let (three, one) = (k.splat(3.0, x)?, k.splat(1.0, x)?);
                let y = k.mul(x, three)?;
                let y = k.add(y, one)?;
                k.store(&step.outputs[0], y)
            })
        })
}

fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().collect();
    let slots = match flags.iter().position(|f| f == "--slots") {
        Some(i) => match flags.get(i + 1).and_then(|n| n.parse().ok()) {
            Some(slots) => slots,
            None => {
                eprintln!("error: --slots takes a number");
                return ExitCode::FAILURE;
            }
        },
        None => 3,
    };
    let kernel = match build_kernel(slots) {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    let mut cases = Vec::new();
    for bands in [1i64, 2, 3, 4, 7] {
        let rows = bands * ROWS;
        let x: Vec<f32> =
            (0..rows * COLS).map(|i| ((i / COLS * 7 + i % COLS) % 19 - 9) as f32).collect();
        let y: Vec<f32> = x.iter().map(|v| v * 3.0 + 1.0).collect();
        let Ok(input) = HostArray::f32([rows, COLS], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![TensorSpec::new(DType::F32, [rows, COLS])],
            expected: vec![(y, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
