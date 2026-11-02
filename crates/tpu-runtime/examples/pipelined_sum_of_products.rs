//! Sums the elementwise products of the 8-row bands of two matrices of any
//! height (Kiln's e2e `PipelinedSumOfProducts`): one `emit_pipeline` streams
//! both inputs, each through its own two VMEM slots, and both copies of a
//! step are waited for before the step runs.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_sum_of_products -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand, ScratchSpec};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const ROWS: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let band = TensorSpec::new(DType::F32, [DYNAMIC, COLS]);
    let block = TensorSpec::new(DType::F32, [ROWS, COLS]);
    Kernel::builder("pipelined_sum_of_products")
        .input(OperandSpec::hbm(band.clone()))
        .input(OperandSpec::hbm(band))
        .output(OperandSpec::hbm(block.clone()))
        .scratch(ScratchSpec::Vmem(block))
        .build(|k, args| {
            let (a, b, dst) = (args.hbm_input(0)?, args.hbm_input(1)?, args.hbm_output(0)?);
            let acc = args.take_vmem(0)?;
            let zeros = k.zeros_like(&acc)?;
            k.store(&acc, zeros)?;
            let rows = k.dim(&a.at([]), 0)?;
            let bands = k.idiv(rows, ROWS as i32);
            let inputs =
                [PipelineOperand::rows(a, [ROWS, COLS]), PipelineOperand::rows(b, [ROWS, COLS])];
            k.emit_pipeline(0, bands, &inputs, &[], |k, step| {
                let (x, y) = (k.load(&step.inputs[0])?, k.load(&step.inputs[1])?);
                let product = k.mul(x, y)?;
                let sum = k.load(&acc)?;
                let sum = k.add(sum, product)?;
                k.store(&acc, sum)
            })?;
            k.sync_copy_out(&acc, dst)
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
        let at = |f: fn(i64, i64) -> f32| -> Vec<f32> {
            (0..rows * COLS).map(|i| f(i / COLS, i % COLS)).collect()
        };
        let a = at(|r, c| ((r + c) % 7 - 3) as f32);
        let b = at(|r, c| ((3 * r + c) % 5 - 2) as f32);
        let expected: Vec<f32> = (0..ROWS * COLS)
            .map(|i| {
                (0..bands)
                    .map(|band| {
                        let j = (band * ROWS * COLS + i) as usize;
                        a[j] * b[j]
                    })
                    .sum::<f32>()
            })
            .collect();
        let (Ok(a), Ok(b)) = (HostArray::f32([rows, COLS], &a), HostArray::f32([rows, COLS], &b))
        else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![a, b],
            outputs: vec![TensorSpec::new(DType::F32, [ROWS, COLS])],
            expected: vec![(expected, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
