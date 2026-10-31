//! An HBM cache updated in place: the output is aliased to the input
//! (`KernelDef::alias`), so the kernel only writes the row at `position`,
//! with one DMA, and every other row keeps the input's contents. Run twice:
//! once keeping the input (XLA copies it into the output first), once
//! donating it (no copy).

mod common;

use std::process::ExitCode;

use tpu_kernel::{Ix, Kernel, KernelError, OperandSpec, ScratchSpec};
use tpu_runtime::{Arg, Runtime};
use tpu_types::{HostArray, spec};

const ROWS: i64 = 64;
const COLS: i64 = 128;
/// Not a multiple of 8: the DMA writes one row inside a tile.
const POSITION: i32 = 5;

fn build_kernel() -> Result<Kernel, KernelError> {
    let cache = spec::f32([ROWS, COLS]);
    Kernel::builder("cache_update")
        .scalar_prefetch(spec::s32([1]))
        .input(OperandSpec::vmem(spec::f32([8, COLS])))
        .input(OperandSpec::hbm(cache.clone()))
        .output(OperandSpec::hbm(cache))
        .alias(1, 0)
        .scratch(ScratchSpec::Vmem(spec::f32([1, COLS])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let position = args.prefetch(0)?;
            let position = k.smem_load(&position, &[0.into()])?;
            let row = k.load(&args.input(0)?)?;
            let row = k.slice(row, &[0, 0], &[1, COLS])?;
            let buffer = args.take_vmem(0)?;
            k.store(&buffer, row)?;
            let semaphore = args.take_semaphore(1)?;
            let out = args.hbm_output(0)?;
            let dma = k.copy_out(buffer, out.at([Ix::ds(position, 1), Ix::All]), semaphore)?;
            let _ = k.wait(dma);
            Ok(())
        })
}

fn run(kernel: &Kernel) -> Result<bool, Box<dyn std::error::Error>> {
    let runtime = Runtime::from_env()?;
    let compiled = runtime.compile(kernel)?;
    let cache: Vec<f32> = (0..ROWS * COLS).map(|i| i as f32).collect();
    let new_row: Vec<f32> = (0..8 * COLS).map(|i| -1.0 - (i % COLS) as f32).collect();
    let mut expected = cache.clone();
    let at = (POSITION as i64 * COLS) as usize;
    expected[at..at + COLS as usize].copy_from_slice(&new_row[..COLS as usize]);

    let position = runtime.upload(&HostArray::s32([1], &[POSITION])?)?;
    let row = runtime.upload(&HostArray::f32([8, COLS], &new_row)?)?;
    let mut passed = true;
    for donate in [false, true] {
        let input = runtime.upload(&HostArray::f32([ROWS, COLS], &cache)?)?;
        let outputs = if donate {
            compiled.call(vec![(&position).into(), (&row).into(), Arg::Donate(input)])?
        } else {
            let outputs =
                compiled.call(vec![(&position).into(), (&row).into(), Arg::Keep(&input)])?;
            // The kept input is untouched.
            let kept = input.to_host()?.to_f32()?;
            let untouched = kept == cache;
            println!("cache_update keep: input unchanged: {untouched}");
            passed &= untouched;
            outputs
        };
        let got = outputs[0].to_host()?.to_f32()?;
        let ok = got == expected;
        println!("cache_update donate={donate}: row {POSITION} written, others kept: {ok}");
        passed &= ok;
    }
    Ok(passed)
}

fn main() -> ExitCode {
    let kernel = match build_kernel() {
        Ok(kernel) => kernel,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    if std::env::args().any(|a| a == "--emit-mosaic" || a == "--emit") {
        return common::drive(&kernel, &[], &[]);
    }
    match run(&kernel) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
