//! A kernel whose array has a dynamic number of rows (Kiln's `kDynamic`):
//! it reads the size with `memref.dim` and doubles the array 8 rows at a
//! time through one VMEM tile. One Mosaic body serves every row count; each
//! shape is compiled with `compile_for`.

mod common;

use std::process::ExitCode;

use common::Case;
use tpu_kernel::{DType, Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_types::{DYNAMIC, HostArray, TensorSpec};

const TILE: i64 = 8;
const COLS: i64 = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let array = TensorSpec::new(DType::F32, [DYNAMIC, COLS]);
    Kernel::builder("dynamic_scale")
        .input(OperandSpec::hbm(array.clone()))
        .output(OperandSpec::hbm(array))
        .scratch(ScratchSpec::Vmem(TensorSpec::new(DType::F32, [TILE, COLS])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);
            let rows = k.dim(&src.at([]), 0)?;
            k.fori_loop_dynamic(0, rows, TILE as i32, (), move |k, row, ()| {
                let row = k.multiple_of(row, TILE as i32);
                let tile = [Ix::ds(row, TILE), Ix::All];
                let incoming = k.copy_in(src.at(tile), buffer, semaphore)?;
                let (buffer, semaphore) = k.wait(incoming);
                let value = k.load(&buffer)?;
                let two = k.splat(2.0, value)?;
                let doubled = k.mul(value, two)?;
                k.store(&buffer, doubled)?;
                let outgoing = k.copy_out(buffer, dst.at(tile), semaphore)?;
                let _ = k.wait(outgoing);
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
    for rows in [8i64, 16, 32] {
        let x: Vec<f32> = (0..rows * COLS).map(|i| (i % 23 - 11) as f32).collect();
        let expected: Vec<f32> = x.iter().map(|v| v * 2.0).collect();
        let Ok(input) = HostArray::f32([rows, COLS], &x) else {
            return ExitCode::FAILURE;
        };
        cases.push(Case {
            inputs: vec![input],
            outputs: vec![TensorSpec::new(DType::F32, [rows, COLS])],
            expected: vec![(expected, 0.0)],
        });
    }
    common::drive_cases(&kernel, &cases)
}
