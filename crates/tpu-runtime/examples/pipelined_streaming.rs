//! Doubles a vector of any length chunk by chunk (Kiln's e2e
//! `PipelinedInputOutputStreaming`): `emit_pipeline` streams the input in
//! and the output out, each through two VMEM slots. An output slot is
//! reused two steps later, once its copy out has finished.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_streaming -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const CHUNK: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let vector = TensorSpec::new(DType::F32, [DYNAMIC]);
    Kernel::builder("pipelined_streaming")
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let n = k.dim(&src.at([]), 0)?;
            let chunks = k.idiv(n, CHUNK as i32);
            let input = PipelineOperand::rows(src, [CHUNK]);
            let output = PipelineOperand::rows(dst, [CHUNK]);
            k.emit_pipeline(0, chunks, &[input], &[output], |k, step| {
                let x = k.load(&step.inputs[0])?;
                let two = k.splat(2.0, x)?;
                let doubled = k.mul(x, two)?;
                k.store(&step.outputs[0], doubled)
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
    // A single chunk never waits for a slot to be copied out before reusing
    // it; five reuse each slot twice.
    for chunks in [1i64, 5] {
        let n = chunks * CHUNK;
        let x: Vec<f32> = (0..n).map(|i| (i % 17 - 8) as f32).collect();
        let expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        let Ok(input) = HostArray::f32([n], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![TensorSpec::new(DType::F32, [n])],
            expected: vec![(expected, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
