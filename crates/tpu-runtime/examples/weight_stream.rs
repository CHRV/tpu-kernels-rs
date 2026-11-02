//! Four HBM arrays streamed through VMEM one after the other
//! (`chunk_stream` / `stream_next`): two pairs of slots, chunks of
//! different heights, a source whose chunks fill half a slot, and work
//! between two sources while the next chunk is in flight. Each output row
//! `j` is `sum_i (i + 1) * (sum of the rows of chunk i of source j)`, which
//! checks that every chunk arrives once, in order.
//!
//! ```text
//! cargo run -p tpu-runtime --example weight_stream -- --emit
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example weight_stream
//! ```

mod common;

use std::process::ExitCode;

use tpu_kernel::{DType, Ix, Kernel, KernelError, OperandSpec, ScratchSpec, StreamSource};
use tpu_types::{HostArray, spec};

/// `(rows, columns, rows per chunk, pair)` of each source.
const SOURCES: [(i64, i64, i64, usize); 4] =
    [(1024, 256, 256, 0), (128, 256, 128, 0), (512, 512, 128, 1), (512, 256, 256, 0)];

fn build_kernel() -> Result<Kernel, KernelError> {
    let mut def = Kernel::builder("weight_stream");
    for (rows, columns, _, _) in SOURCES {
        def = def.input(OperandSpec::hbm(spec::f32([rows, columns])));
    }
    def.output(OperandSpec::vmem(spec::f32([8, 512])))
        .scratch(ScratchSpec::Vmem(spec::f32([2, 256, 256])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .scratch(ScratchSpec::Vmem(spec::f32([2, 128, 512])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let pairs = vec![
                (args.take_vmem(0)?, args.take_semaphores(1)?),
                (args.take_vmem(2)?, args.take_semaphores(3)?),
            ];
            let sources = SOURCES
                .iter()
                .enumerate()
                .map(|(j, &(_, _, rows, pair))| {
                    Ok(StreamSource::new(args.hbm_input(j)?, pair, rows))
                })
                .collect::<Result<Vec<_>, KernelError>>()?;
            let mut stream = k.chunk_stream(pairs, sources)?;
            let out = args.output(0)?;
            let zeros = k.zeros_like(&out)?;
            k.store(&out, zeros)?;
            let rows = k.iota(&[8, 512], 0)?;
            for (j, &(_, columns, _, _)) in SOURCES.iter().enumerate() {
                let target = out.at([Ix::All, Ix::ds(0, columns)]);
                k.stream_next(&mut stream, |k, i, chunk| {
                    let x = k.load(chunk)?;
                    let sum = k.reduce_sum(x, 0)?;
                    let weight = k.iadd(i, 1);
                    let weight = k.to_float(weight);
                    let weight = k.broadcast_float(weight, sum)?;
                    let sum = k.mul(sum, weight)?;
                    let sum = k.broadcast_to(sum, &[8, columns])?;
                    let picked = k.slice(rows, &[0, 0], &[8, columns])?;
                    let row = k.splat(j as f64, picked)?;
                    let own = k.compare_tiles(picked, tpu_kernel::Comparison::Eq, row)?;
                    let zero = k.splat(0.0, sum)?;
                    let sum = k.select_tiles(own, sum, zero)?;
                    let old = k.load(&target)?;
                    let new = k.add(old, sum)?;
                    k.store(&target, new)
                })?;
                // Work between two sources, while the next chunk is copied.
                let old = k.load(&out)?;
                let nothing = k.full(&[8, 512], DType::F32, 0.0)?;
                let same = k.add(old, nothing)?;
                k.store(&out, same)?;
            }
            let _ = k.finish_stream(stream)?;
            Ok(())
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
    let mut inputs = Vec::new();
    let mut expected = vec![0.0f32; 8 * 512];
    for (j, &(rows, columns, chunk, _)) in SOURCES.iter().enumerate() {
        // Small integers: every sum is exact in f32.
        let values: Vec<f32> =
            (0..rows * columns).map(|n| ((n * 7 + j as i64 * 3) % 11) as f32 - 5.0).collect();
        for c in 0..columns {
            let mut total = 0.0f32;
            for r in 0..rows {
                total += (r / chunk + 1) as f32 * values[(r * columns + c) as usize];
            }
            expected[j * 512 + c as usize] = total;
        }
        match HostArray::f32([rows, columns], &values) {
            Ok(array) => inputs.push(array),
            Err(e) => {
                eprintln!("error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }
    common::drive(&kernel, &inputs, &[(&expected, 0.0)])
}
