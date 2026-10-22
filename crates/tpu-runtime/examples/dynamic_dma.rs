//! DMAs of parts whose size is only known at run time (Kiln's
//! `Slice(offset, Scalar)`): a split point `n` read from SMEM cuts the array
//! into `x[0:n]` and `x[n:64]`, each copied through VMEM to the output, and
//! the sizes of the two views come back through SMEM.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{HostArray, spec};

const ROWS: usize = 64;
const COLS: usize = 128;
const SPLIT: i32 = 24;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = spec::f32([ROWS as i64, COLS as i64]);
    Kernel::builder("dynamic_dma")
        .input(OperandSpec::smem(spec::s32([1])))
        .input(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::smem(spec::s32([3])))
        .scratch(ScratchSpec::Vmem(array))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let split = args.smem_input(0)?;
            let (x, out) = (args.hbm_input(1)?, args.hbm_output(0)?);
            let (mut buffer, mut semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);

            let head = k.smem_load(&split, &[0.into()])?;
            let head = k.multiple_of(head, 8);
            let tail = k.isub(ROWS as i32, head);
            let tail = k.multiple_of(tail, 8);
            let parts = [(Ix::ds_dynamic(0, head), head), (Ix::ds_dynamic(head, tail), tail)];
            for (rows, _) in parts {
                let source = x.at([rows, Ix::All]);
                let target = out.at([rows, Ix::All]);
                let copy = k.copy_in(source, buffer, semaphore)?;
                (buffer, semaphore) = k.wait(copy);
                let copy = k.copy_out(buffer, target, semaphore)?;
                (buffer, semaphore) = k.wait(copy);
            }

            let view = x.at([Ix::ds_dynamic(head, tail), Ix::All]);
            let sizes = args.smem_output(1)?;
            let rows = k.dim(&view, 0)?;
            k.smem_store(&sizes, &[0.into()], rows)?;
            let rows = k.dim(&x.at([Ix::ds_dynamic(0, head), Ix::All]), 0)?;
            k.smem_store(&sizes, &[1.into()], rows)?;
            let cols = k.dim(&view, 1)?;
            k.smem_store(&sizes, &[2.into()], cols)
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
    let x: Vec<f32> = (0..ROWS * COLS).map(|i| (i % 211) as f32 - 100.0).collect();
    let sizes = [(ROWS as i32 - SPLIT) as f32, SPLIT as f32, COLS as f32];
    match (HostArray::s32([1], &[SPLIT]), HostArray::f32([ROWS as i64, COLS as i64], &x)) {
        (Ok(split), Ok(array)) => {
            common::drive(&kernel, &[split, array], &[(&x, 0.0), (&sizes, 0.0)])
        }
        _ => ExitCode::FAILURE,
    }
}
