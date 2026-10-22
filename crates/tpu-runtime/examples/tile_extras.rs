//! The remaining Kiln tile operations: `concatenate` (`reference/mosaic/
//! tile_extras.*`), `lanes`, `squeeze`, `to_shape`, `gather` along the
//! sublanes or the lanes, `neg_inf`, and `select` with literals and
//! scalars, on `f32[8, 128]` inputs.

mod common;

use std::process::ExitCode;

use tpu_kernel::{Comparison, DType, Kernel, KernelError, OperandSpec};
use tpu_types::{HostArray, spec};

const ROWS: usize = 8;
const COLS: usize = 128;

fn build_kernel() -> Result<Kernel, KernelError> {
    let narrow = || OperandSpec::vmem(spec::f32([8, 128]));
    Kernel::builder("tile_extras")
        .input(narrow())
        .input(narrow())
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 256]))) // concatenate, lanes
        .output(OperandSpec::vmem(spec::f32([8, 256])))
        .output(OperandSpec::vmem(spec::f32([16, 128]))) // concatenate along rows
        .output(OperandSpec::vmem(spec::f32([8, 64]))) // lanes (slice)
        .output(narrow()) // lanes (broadcast)
        .output(narrow()) // select_or_literal
        .output(narrow()) // select_literal_or
        .output(narrow()) // neg_inf
        .output(narrow()) // squeeze
        .output(OperandSpec::vmem(spec::f32([1, 8, 128]))) // to_shape (reshape)
        .output(narrow()) // to_shape (broadcast)
        .output(narrow()) // gather along sublanes
        .output(narrow()) // gather along lanes
        .output(OperandSpec::vmem(spec::s32([8, 128]))) // select_scalars
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let y = k.load(&args.input(1)?)?;
            let rows_idx = k.load(&args.input(2)?)?;
            let lanes_idx = k.load(&args.input(3)?)?;

            let joined = k.concatenate(&[x, y], 1)?;
            k.store(&args.output(0)?, joined)?;
            let tiled = k.lanes(x, 256)?;
            k.store(&args.output(1)?, tiled)?;
            let stacked = k.concatenate(&[x, y], 0)?;
            k.store(&args.output(2)?, stacked)?;
            let half = k.lanes(x, 64)?;
            k.store(&args.output(3)?, half)?;
            let row_sum = k.reduce_sum(x, 1)?;
            let spread = k.lanes(row_sum, 128)?;
            k.store(&args.output(4)?, spread)?;

            let greater = k.compare_tiles(x, Comparison::Gt, y)?;
            let kept = k.select_or_literal(greater, x, 0.0)?;
            k.store(&args.output(5)?, kept)?;
            let picked = k.select_literal_or(greater, 1.0, y)?;
            k.store(&args.output(6)?, picked)?;
            let floor = k.neg_inf(&[8, 128], DType::F32)?;
            k.store(&args.output(7)?, floor)?;

            let cube = k.reshape(x, &[1, 8, 128])?;
            let flat = k.squeeze(cube)?;
            k.store(&args.output(8)?, flat)?;
            let cube = k.to_shape(y, &[1, 8, 128])?;
            k.store(&args.output(9)?, cube)?;
            let column = k.slice(x, &[0, 0], &[8, 1])?;
            let column = k.to_shape(column, &[8, 128])?;
            k.store(&args.output(10)?, column)?;

            let rows = k.gather(x, rows_idx, &[0])?;
            k.store(&args.output(11)?, rows)?;
            let lanes = k.gather(y, lanes_idx, &[1])?;
            k.store(&args.output(12)?, lanes)?;

            let (three, five) = (k.constant(3), k.constant(5));
            let chosen = k.select_scalars(greater, three, five)?;
            k.store(&args.output(13)?, chosen)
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
    let at = |r: usize, c: usize| r * COLS + c;
    let grid = || (0..ROWS).flat_map(|r| (0..COLS).map(move |c| (r, c)));
    let x: Vec<f32> = grid().map(|(r, c)| (r * 7 + c * 3) as f32 % 17.0 - 8.0).collect();
    let y: Vec<f32> = grid().map(|(r, c)| (r * 5 + c * 11) as f32 % 13.0 - 6.0).collect();
    // Indices into the rows for the first gather, into the lanes for the second.
    let rows_idx: Vec<i32> = grid().map(|(r, c)| ((r * 3 + c * 5) % ROWS) as i32).collect();
    let lanes_idx: Vec<i32> = grid().map(|(r, c)| ((r * 3 + c * 5) % COLS) as i32).collect();

    let joined: Vec<f32> = (0..ROWS)
        .flat_map(|r| (0..2 * COLS).map(move |c| (r, c)))
        .map(|(r, c)| if c < COLS { x[at(r, c)] } else { y[at(r, c - COLS)] })
        .collect();
    let tiled: Vec<f32> = (0..ROWS)
        .flat_map(|r| (0..2 * COLS).map(move |c| (r, c)))
        .map(|(r, c)| x[at(r, c % COLS)])
        .collect();
    let stacked: Vec<f32> = x.iter().chain(&y).copied().collect();
    let half: Vec<f32> =
        (0..ROWS).flat_map(|r| (0..64).map(move |c| (r, c))).map(|(r, c)| x[at(r, c)]).collect();
    let spread: Vec<f32> =
        grid().map(|(r, _)| (0..COLS).map(|c| x[at(r, c)]).sum::<f32>()).collect();
    let kept: Vec<f32> =
        grid().map(|(r, c)| if x[at(r, c)] > y[at(r, c)] { x[at(r, c)] } else { 0.0 }).collect();
    let picked: Vec<f32> =
        grid().map(|(r, c)| if x[at(r, c)] > y[at(r, c)] { 1.0 } else { y[at(r, c)] }).collect();
    let floor = vec![f32::NEG_INFINITY; ROWS * COLS];
    let column: Vec<f32> = grid().map(|(r, _)| x[at(r, 0)]).collect();
    let rows: Vec<f32> = grid().map(|(r, c)| x[at(rows_idx[at(r, c)] as usize, c)]).collect();
    let lanes: Vec<f32> = grid().map(|(r, c)| y[at(r, lanes_idx[at(r, c)] as usize)]).collect();
    let chosen: Vec<f32> =
        grid().map(|(r, c)| if x[at(r, c)] > y[at(r, c)] { 3.0 } else { 5.0 }).collect();

    let dims = [ROWS as i64, COLS as i64];
    let inputs = (
        HostArray::f32(dims, &x),
        HostArray::f32(dims, &y),
        HostArray::s32(dims, &rows_idx),
        HostArray::s32(dims, &lanes_idx),
    );
    match inputs {
        (Ok(hx), Ok(hy), Ok(hr), Ok(hl)) => common::drive(
            &kernel,
            &[hx, hy, hr, hl],
            &[
                (&joined, 0.0),
                (&tiled, 0.0),
                (&stacked, 0.0),
                (&half, 0.0),
                (&spread, 1e-3),
                (&kept, 0.0),
                (&picked, 0.0),
                (&floor, 0.0),
                (&x, 0.0),
                (&y, 0.0),
                (&column, 0.0),
                (&rows, 0.0),
                (&lanes, 0.0),
                (&chosen, 0.0),
            ],
        ),
        _ => ExitCode::FAILURE,
    }
}
