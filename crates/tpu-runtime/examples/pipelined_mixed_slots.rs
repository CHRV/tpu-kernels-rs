//! Inputs of two and three VMEM slots in one pipeline that starts at step 1,
//! a run-time value (Kiln's e2e `PipelinedMixedSlots1dWithNonZeroBegin`): `out = a + 2 b`
//! over the 128-element chunks of two vectors but the first, the output's
//! block of step `s` being `s - 1` (`PipelineOperand::block_index`). Each
//! slot count has its own prefetch guard, and 1-D slots sit side by side in
//! one flat buffer.
//!
//! ```text
//! cargo run -p tpu-runtime --example pipelined_mixed_slots -- --emit
//! ```

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{
    BlockRegion, DType, Kernel, KernelBuilder, KernelError, OperandSpec, PipelineOperand, Scalar,
    ScalarArg,
};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const CHUNK: i64 = 128;
const BEGIN: i32 = 1;

/// Chunk `index` of a vector.
fn chunk(k: &mut KernelBuilder<'_>, index: Scalar) -> Result<BlockRegion, KernelError> {
    let first = k.imul(index, CHUNK as i32);
    let first = k.multiple_of(first, CHUNK as i32);
    Ok(BlockRegion::new(vec![first.into()], vec![ScalarArg::Const(CHUNK as i32)]))
}

fn build_kernel() -> Result<Kernel, KernelError> {
    let vector = TensorSpec::new(DType::F32, [DYNAMIC]);
    Kernel::builder("pipelined_mixed_slots")
        .input(OperandSpec::hbm(vector.clone()))
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let (a, b, out) = (args.hbm_input(0)?, args.hbm_input(1)?, args.hbm_output(0)?);
            let n = k.dim(&a.at([]), 0)?;
            let end = k.idiv(n, CHUNK as i32);
            // A value of the kernel, as Kiln's `I32(1)`: the slots are then
            // `(step - begin) % n` for both slot counts.
            let begin = k.constant(BEGIN);
            let inputs = [
                PipelineOperand::new(a, [CHUNK], chunk).num_slots(2),
                PipelineOperand::new(b, [CHUNK], chunk).num_slots(3),
            ];
            let output = PipelineOperand::new(out, [CHUNK], chunk)
                .block_index(move |k, step| Ok(k.isub(step, begin)));
            k.emit_pipeline(begin, end, &inputs, &[output], |k, step| {
                let (x, y) = (k.load(&step.inputs[0])?, k.load(&step.inputs[1])?);
                let two = k.splat(2.0, y)?;
                let y = k.mul(y, two)?;
                let sum = k.add(x, y)?;
                k.store(&step.outputs[0], sum)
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
    for chunks in [2i64, 3, 4, 6] {
        let a: Vec<f32> = (0..chunks * CHUNK).map(|i| ((i * 5) % 17 - 8) as f32).collect();
        let b: Vec<f32> = (0..chunks * CHUNK).map(|i| ((i * 3) % 13 - 6) as f32).collect();
        let skip = CHUNK as usize;
        let out: Vec<f32> = a[skip..].iter().zip(&b[skip..]).map(|(x, y)| x + 2.0 * y).collect();
        let (Ok(a), Ok(b)) =
            (HostArray::f32([chunks * CHUNK], &a), HostArray::f32([chunks * CHUNK], &b))
        else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![a, b],
            outputs: vec![TensorSpec::new(DType::F32, [(chunks - 1) * CHUNK])],
            expected: vec![(out, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
