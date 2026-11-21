//! Output blocks that span several pipeline steps, in any order (Kiln's e2e
//! `PipelinedBlockPairSums` and `PipelinedBlocksInAnyOrder`): one
//! `emit_pipeline` streams 128-element chunks of a vector and sums them into
//! three outputs whose block of step `s` is `s / 2` (pairs), `last - s / 2`
//! (pairs from the last to the first) and `(s + 1) / 2` (a one-step first and
//! last block, the others straddling the pairs).
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_blocks_any_order -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Kernel, KernelError, OperandSpec, PipelineOperand};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const CHUNK: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let vector = TensorSpec::new(DType::F32, [DYNAMIC]);
    Kernel::builder("pipelined_blocks_any_order")
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let src = args.hbm_input(0)?;
            let (pairs, reversed, uneven) =
                (args.hbm_output(0)?, args.hbm_output(1)?, args.hbm_output(2)?);
            let n = k.dim(&src.at([]), 0)?;
            let steps = k.idiv(n, CHUNK as i32);
            let pair_count = k.idiv(steps, 2);
            let last_pair = k.isub(pair_count, 1);
            let input = PipelineOperand::rows(src, [CHUNK]);
            let outputs = [
                PipelineOperand::rows(pairs, [CHUNK]).block_index(|k, step| Ok(k.idiv(step, 2))),
                PipelineOperand::rows(reversed, [CHUNK]).block_index(move |k, step| {
                    let pair = k.idiv(step, 2);
                    Ok(k.isub(last_pair, pair))
                }),
                PipelineOperand::rows(uneven, [CHUNK]).block_index(|k, step| {
                    let next = k.iadd(step, 1);
                    Ok(k.idiv(next, 2))
                }),
            ];
            k.emit_pipeline(0, steps, &[input], &outputs, |k, step| {
                for acc in &step.outputs {
                    let first = acc.is_first_step.ok_or_else(|| {
                        KernelError::Operand("an output with a block index has flags".to_owned())
                    })?;
                    k.when(first, |k| {
                        let zeros = k.zeros_like(acc)?;
                        k.store(acc, zeros)
                    })?;
                    let (sum, x) = (k.load(acc)?, k.load(&step.inputs[0])?);
                    let sum = k.add(sum, x)?;
                    k.store(acc, sum)?;
                }
                Ok(())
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
    for pairs in [1i64, 3] {
        let steps = 2 * pairs;
        let x: Vec<f32> = (0..steps * CHUNK).map(|i| (i % 17 - 8) as f32).collect();
        // Element `lane` of chunk `c`, or 0 outside the input.
        let at = |c: i64, lane: i64| {
            if (0..steps).contains(&c) { x[(c * CHUNK + lane) as usize] } else { 0.0 }
        };
        let pair_sums = |pair: i64, lane: i64| at(2 * pair, lane) + at(2 * pair + 1, lane);
        let by_pair: Vec<f32> =
            (0..pairs * CHUNK).map(|i| pair_sums(i / CHUNK, i % CHUNK)).collect();
        let reversed: Vec<f32> =
            (0..pairs * CHUNK).map(|i| pair_sums(pairs - 1 - i / CHUNK, i % CHUNK)).collect();
        let uneven: Vec<f32> = (0..(pairs + 1) * CHUNK)
            .map(|i| at(2 * (i / CHUNK) - 1, i % CHUNK) + at(2 * (i / CHUNK), i % CHUNK))
            .collect();
        let Ok(input) = HostArray::f32([steps * CHUNK], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![
                TensorSpec::new(DType::F32, [pairs * CHUNK]),
                TensorSpec::new(DType::F32, [pairs * CHUNK]),
                TensorSpec::new(DType::F32, [(pairs + 1) * CHUNK]),
            ],
            expected: vec![(by_pair, 0.0), (reversed, 0.0), (uneven, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
