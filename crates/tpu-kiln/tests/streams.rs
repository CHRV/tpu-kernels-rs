//! M5: streams and pipelines. Each typed kernel records the Mosaic of the same kernel written
//! with raw `tpu-kernel` calls (the kernels of `tpu-runtime/examples/{double_buffer, stream_out,
//! pipelined_sum, weight_stream}`), byte for byte.

use tpu_kernel::{
    Comparison, DType, Ix, Kernel, OperandSpec, PipelineOperand, ScratchSpec, StreamSource,
};
use tpu_kiln::{
    Dim, Float, FloatDType, Hbm, Kx, Piped, Signature, Slots, Source, Spec, UIntDType, Vmem,
};
use tpu_types::{TensorSpec, spec};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

/// The first line where two modules differ, for a readable failure.
fn same(raw: &Kernel, typed: &Kernel) -> Result {
    let (raw, typed) = (mosaic(raw)?, mosaic(typed)?);
    for (n, (a, b)) in raw.lines().zip(typed.lines()).enumerate() {
        assert_eq!(a, b, "line {n}");
    }
    assert_eq!(raw.lines().count(), typed.lines().count(), "lengths");
    Ok(())
}

const ROWS: i64 = 64;
const COLS: i64 = 128;
const CHUNK: i64 = 8;

#[test]
fn stream_in_records_what_the_raw_stream_in_records() -> Result {
    let raw = Kernel::builder("double_buffer")
        .checked_memory()
        .input(OperandSpec::hbm(spec::f32([ROWS, COLS])))
        .output(OperandSpec::vmem(spec::f32([ROWS, COLS])))
        .output(OperandSpec::vmem(spec::f32([CHUNK, COLS])))
        .scratch(ScratchSpec::Vmem(spec::f32([2, CHUNK, COLS])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let (x, doubled, total) = (args.hbm_input(0)?, args.output(0)?, args.output(1)?);
            let (slots, semaphores) = (args.take_vmem(0)?, args.take_semaphores(1)?);
            let zeros = k.zeros_like(&total)?;
            let (sum, _, _) = k.stream_in(x, slots, semaphores, zeros, |k, i, chunk, sum| {
                let value = k.load(chunk)?;
                let two = k.splat(2.0, value)?;
                let twice = k.mul(value, two)?;
                let start = k.imul(i, CHUNK as i32);
                let start = k.multiple_of(start, CHUNK as i32);
                k.store(&doubled.at([Ix::ds(start, CHUNK)]), twice)?;
                k.add(sum, value)
            })?;
            k.store(&total, sum)
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("double_buffer");
    signature.configure(|def| def.checked_memory());
    let x = signature.input_hbm(Spec::new(f32s, [ROWS, COLS]));
    let doubled = signature.output(Spec::new(f32s, [ROWS, COLS]));
    let total = signature.output(Spec::new(f32s, [CHUNK, COLS]));
    let slots = signature.scratch_slots(Spec::new(f32s, [2, CHUNK, COLS]));
    let typed = signature.build(|kx, args| {
        let x = kx.open_hbm_in(args, x)?;
        let (doubled, total) = (kx.open_out(args, doubled)?, kx.open_out(args, total)?);
        let mut slots = kx.open_slots(args, slots)?;
        let zeros = total.zeros();
        let sum = kx.stream_in(&x.all(), &mut slots, zeros, |i, chunk, sum| {
            let value = chunk.load();
            let twice = value * value.splat(2.0);
            let start = (i * CHUNK as i32).multiple_of(CHUNK as i32);
            doubled.store_at([Dim::ds(start, CHUNK)], twice);
            sum + value
        });
        total.store(sum);
        Ok(())
    })?;
    same(&raw, &typed)?;

    // The same with `#[tpu_kiln::kernel]`: the slots are a scratch parameter.
    #[tpu_kiln::kernel(configure = |s| s.checked_memory())]
    fn double_buffer(
        kx: Kx,
        #[hbm(FloatDType::F32, [ROWS, COLS])] x: &Hbm<2, Float>,
        #[vmem(FloatDType::F32, [ROWS, COLS])] doubled: &mut Vmem<2, Float>,
        #[vmem(FloatDType::F32, [CHUNK, COLS])] total: &mut Vmem<2, Float>,
        #[scratch(FloatDType::F32, [2, CHUNK, COLS])] mut slots: Slots<3, Float>,
    ) {
        let zeros = total.zeros();
        let sum = kx.stream_in(&x.all(), &mut slots, zeros, |i, chunk, sum| {
            let value = chunk.load();
            let twice = value * value.splat(2.0);
            let start = (i * CHUNK as i32).multiple_of(CHUNK as i32);
            doubled.store_at([Dim::ds(start, CHUNK)], twice);
            sum + value
        });
        total.store(sum);
    }
    same(&raw, &double_buffer()?)
}

#[test]
fn stream_out_records_what_the_raw_stream_out_records() -> Result {
    let table = spec::f32([32, 128]);
    let raw = Kernel::builder("stream_out")
        .input(OperandSpec::vmem(table.clone()))
        .output(OperandSpec::hbm(table))
        .scratch(ScratchSpec::Vmem(spec::f32([2, CHUNK, 128])))
        .scratch(ScratchSpec::DmaSemaphores(2))
        .build(|k, args| {
            let (x_ref, out) = (args.input(0)?, args.hbm_output(0)?);
            let (slots, semaphores) = (args.take_vmem(0)?, args.take_semaphores(1)?);
            k.stream_out(out, slots, semaphores, |k, i, chunk| {
                let start = k.imul(i, CHUNK as i32);
                let start = k.multiple_of(start, CHUNK as i32);
                let rows = k.load(&x_ref.at([Ix::ds(start, CHUNK)]))?;
                let one = k.splat(1.0, rows)?;
                let sum = k.add(rows, one)?;
                k.store(chunk, sum)
            })?;
            Ok(())
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("stream_out");
    let x = signature.input(Spec::new(f32s, [32, 128]));
    let out = signature.output_hbm(Spec::new(f32s, [32, 128]));
    let slots = signature.scratch_slots(Spec::new(f32s, [2, CHUNK, 128]));
    let typed = signature.build(|kx, args| {
        let x = kx.open_in(args, x)?;
        let out = kx.open_hbm_out(args, out)?;
        let mut slots = kx.open_slots(args, slots)?;
        kx.stream_out(&out.all(), &mut slots, |i, chunk| {
            let start = (i * CHUNK as i32).multiple_of(CHUNK as i32);
            let rows = x.load_at([Dim::ds(start, CHUNK)]);
            chunk.store(rows + rows.splat(1.0));
        });
        Ok(())
    })?;
    same(&raw, &typed)
}

#[test]
fn emit_pipeline_records_what_the_raw_emit_pipeline_records() -> Result {
    const WIDTH: i64 = 128;
    let raw = Kernel::builder("pipelined_sum")
        .input(OperandSpec::hbm(TensorSpec::new(DType::F32, [5 * WIDTH])))
        .output(OperandSpec::hbm(TensorSpec::new(DType::F32, [WIDTH])))
        .scratch(ScratchSpec::Vmem(TensorSpec::new(DType::F32, [WIDTH])))
        .build(|k, args| {
            let (src, dst, acc) = (args.hbm_input(0)?, args.hbm_output(0)?, args.take_vmem(0)?);
            let zeros = k.zeros_like(&acc)?;
            k.store(&acc, zeros)?;
            let n = k.dim(&src.at([]), 0)?;
            let chunks = k.idiv(n, WIDTH as i32);
            let input = PipelineOperand::rows(src, [WIDTH]);
            k.emit_pipeline(0, chunks, &[input], &[], |k, step| {
                let (sum, chunk) = (k.load(&acc)?, k.load(&step.inputs[0])?);
                let sum = k.add(sum, chunk)?;
                k.store(&acc, sum)
            })?;
            k.sync_copy_out(&acc, dst)
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("pipelined_sum");
    let src = signature.input_hbm(Spec::new(f32s, [5 * WIDTH]));
    let dst = signature.output_hbm(Spec::new(f32s, [WIDTH]));
    let acc = signature.scratch_vmem(Spec::new(f32s, [WIDTH]));
    let typed = signature.build(|kx, args| {
        let (src, dst) = (kx.open_hbm_in(args, src)?, kx.open_hbm_out(args, dst)?);
        let acc = kx.open_scratch_vmem(args, acc)?;
        acc.store(acc.zeros());
        let chunks = src.dim(0) / WIDTH as i32;
        let input = Piped::rows(&src.all(), [WIDTH]);
        kx.emit_pipeline(0, chunks, &[input], &[], |_, inputs, _| {
            acc.store(acc.load() + inputs[0].load());
        });
        acc.sync_copy_out(&dst.all());
        Ok(())
    })?;
    same(&raw, &typed)
}

#[test]
fn an_unsigned_pipeline_shifts_logically() -> Result {
    const WIDTH: i64 = 128;
    let vector = TensorSpec::new(DType::U32, [4 * WIDTH]);
    let raw = Kernel::builder("pipelined_shift")
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let input = PipelineOperand::rows(src, [WIDTH]);
            let output = PipelineOperand::rows(dst, [WIDTH]);
            k.emit_pipeline(0, 4, &[input], &[output], |k, step| {
                let x = k.load(&step.inputs[0])?;
                let y = k.shift_right(x, x)?;
                k.store(&step.outputs[0], y)
            })
        })?;

    let u32s = UIntDType::U32;
    let mut signature = Signature::new("pipelined_shift");
    let src = signature.input_hbm(Spec::new(u32s, [4 * WIDTH]));
    let dst = signature.output_hbm(Spec::new(u32s, [4 * WIDTH]));
    let typed = signature.build(|kx, args| {
        let (src, dst) = (kx.open_hbm_in(args, src)?, kx.open_hbm_out(args, dst)?);
        let (input, output) = (Piped::rows(&src.all(), [WIDTH]), Piped::rows(&dst.all(), [WIDTH]));
        kx.emit_pipeline(0, 4, &[input], &[output], |_, inputs, outputs| {
            let x = inputs[0].load();
            outputs[0].store(x >> x);
        });
        Ok(())
    })?;
    // A `UInt` chunk holds a u32 tile, so `>>` is logical, as on the raw u32 block.
    let text = mosaic(&typed)?;
    assert!(text.contains("arith.shrui") && !text.contains("arith.shrsi"));
    same(&raw, &typed)
}

/// `(rows, columns, rows per chunk, pair)` of each source.
const SOURCES: [(i64, i64, i64, usize); 4] =
    [(1024, 256, 256, 0), (128, 256, 128, 0), (512, 512, 128, 1), (512, 256, 256, 0)];

#[test]
fn chunk_stream_records_what_the_raw_chunk_stream_records() -> Result {
    let mut def = Kernel::builder("weight_stream");
    for (rows, columns, _, _) in SOURCES {
        def = def.input(OperandSpec::hbm(spec::f32([rows, columns])));
    }
    let raw = def
        .output(OperandSpec::vmem(spec::f32([8, 512])))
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
                .collect::<std::result::Result<Vec<_>, tpu_kernel::KernelError>>()?;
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
                    let own = k.compare_tiles(picked, Comparison::Eq, row)?;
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
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("weight_stream");
    let inputs: Vec<_> = SOURCES
        .iter()
        .map(|&(rows, columns, _, _)| signature.input_hbm(Spec::new(f32s, [rows, columns])))
        .collect();
    let out = signature.output(Spec::new(f32s, [8, 512]));
    let wide = signature.scratch_slots(Spec::new(f32s, [2, 256, 256]));
    let deep = signature.scratch_slots(Spec::new(f32s, [2, 128, 512]));
    let typed = signature.build(|kx, args| {
        let pairs = vec![kx.open_slots(args, wide)?, kx.open_slots(args, deep)?];
        let mut sources = Vec::new();
        for (input, &(_, _, rows, pair)) in inputs.iter().zip(&SOURCES) {
            sources.push(Source::new(&kx.open_hbm_in(args, *input)?.all(), pair, rows));
        }
        let mut stream = kx.chunk_stream(pairs, sources);
        let out = kx.open_out(args, out)?;
        out.store(out.zeros());
        let rows = kx.iota([8, 512], 0);
        for (j, &(_, columns, _, _)) in SOURCES.iter().enumerate() {
            let target = [Dim::All, Dim::ds(0, columns)];
            stream.next(|i, chunk| {
                let sum = chunk.load().sum(0);
                let weight = (i + 1).to_float().broadcast_like(sum);
                let sum = (sum * weight).broadcast_to([8, columns]);
                let picked = rows.slice([0, 0], [8, columns]);
                let own = picked.eq_tile(picked.splat(j as f64));
                let sum = own.select(sum, sum.splat(0.0));
                out.store_at(target, out.load_at(target) + sum);
            });
            // Work between two sources, while the next chunk is copied.
            let old = out.load();
            out.store(old + kx.full([8, 512], f32s, 0.0));
        }
        stream.finish();
        Ok(())
    })?;
    same(&raw, &typed)?;

    // The same with `#[tpu_kiln::kernel]`: two slot pairs as scratch parameters.
    #[tpu_kiln::kernel]
    fn weight_stream(
        kx: Kx,
        #[hbm(FloatDType::F32, [1024, 256])] a: &Hbm<2, Float>,
        #[hbm(FloatDType::F32, [128, 256])] b: &Hbm<2, Float>,
        #[hbm(FloatDType::F32, [512, 512])] c: &Hbm<2, Float>,
        #[hbm(FloatDType::F32, [512, 256])] d: &Hbm<2, Float>,
        #[vmem(FloatDType::F32, [8, 512])] out: &mut Vmem<2, Float>,
        #[scratch(FloatDType::F32, [2, 256, 256])] wide: Slots<3, Float>,
        #[scratch(FloatDType::F32, [2, 128, 512])] deep: Slots<3, Float>,
    ) {
        let sources = [a, b, c, d]
            .iter()
            .zip(&SOURCES)
            .map(|(input, &(_, _, rows, pair))| Source::new(&input.all(), pair, rows))
            .collect();
        let mut stream = kx.chunk_stream(vec![wide, deep], sources);
        out.store(out.zeros());
        let rows = kx.iota([8, 512], 0);
        for (j, &(_, columns, _, _)) in SOURCES.iter().enumerate() {
            let target = [Dim::All, Dim::ds(0, columns)];
            stream.next(|i, chunk| {
                let sum = chunk.load().sum(0);
                let weight = (i + 1).to_float().broadcast_like(sum);
                let sum = (sum * weight).broadcast_to([8, columns]);
                let picked = rows.slice([0, 0], [8, columns]);
                let own = picked.eq_tile(picked.splat(j as f64));
                let sum = own.select(sum, sum.splat(0.0));
                out.store_at(target, out.load_at(target) + sum);
            });
            let old = out.load();
            out.store(old + kx.full([8, 512], FloatDType::F32, 0.0));
        }
        stream.finish();
    }
    same(&raw, &weight_stream()?)
}
