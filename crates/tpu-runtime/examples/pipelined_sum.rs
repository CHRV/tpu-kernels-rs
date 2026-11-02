//! Sums the 128-element chunks of a vector of any length (Kiln's e2e
//! `PipelinedSum`): `emit_pipeline` streams the chunks through two VMEM
//! slots, copying chunk `i + 1` while chunk `i` is added to an accumulator,
//! which is then copied out. One Mosaic body serves every length; each
//! length is compiled with `compile_for`.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_sum -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand, ScratchSpec};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const CHUNK: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    Kernel::builder("pipelined_sum")
        .input(OperandSpec::hbm(TensorSpec::new(DType::F32, [DYNAMIC])))
        .output(OperandSpec::hbm(TensorSpec::new(DType::F32, [CHUNK])))
        .scratch(ScratchSpec::Vmem(TensorSpec::new(DType::F32, [CHUNK])))
        .build(|k, args| {
            let (src, dst, acc) = (args.hbm_input(0)?, args.hbm_output(0)?, args.take_vmem(0)?);
            let zeros = k.zeros_like(&acc)?;
            k.store(&acc, zeros)?;
            let n = k.dim(&src.at([]), 0)?;
            let chunks = k.idiv(n, CHUNK as i32);
            let input = PipelineOperand::rows(src, [CHUNK]);
            k.emit_pipeline(0, chunks, &[input], &[], |k, step| {
                let (sum, chunk) = (k.load(&acc)?, k.load(&step.inputs[0])?);
                let sum = k.add(sum, chunk)?;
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
    // A single chunk never prefetches.
    for chunks in [1i64, 5] {
        let n = chunks * CHUNK;
        let x: Vec<f32> = (0..n).map(|i| (i % 17 - 8) as f32).collect();
        let expected: Vec<f32> = (0..CHUNK)
            .map(|i| (0..chunks).map(|c| x[(c * CHUNK + i) as usize]).sum::<f32>())
            .collect();
        let Ok(input) = HostArray::f32([n], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![TensorSpec::new(DType::F32, [CHUNK])],
            expected: vec![(expected, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
