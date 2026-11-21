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

/// The block of an output step in the raw pipeline below: `step / 2`, from the last pair down
/// (`last_pair - step / 2`), or always block 0.
#[derive(Clone, Copy)]
enum Blocks {
    Pairs,
    Reversed,
    One,
}

/// Pairs of 128-element chunks summed into the output blocks given by `blocks`: the first
/// step of a block stores its chunk, the next ones add theirs (Kiln's e2e
/// `PipelinedBlockPairSums` / `PipelinedBlocksInAnyOrder`), raw and typed.
fn pair_sums(blocks: Blocks) -> Result<(Kernel, Kernel)> {
    const WIDTH: i64 = 128;
    let (input, output) = (spec::f32([6 * WIDTH]), spec::f32([3 * WIDTH]));
    let raw = Kernel::builder("pipelined_pairs")
        .input(OperandSpec::hbm(input.clone()))
        .output(OperandSpec::hbm(output.clone()))
        .build(|k, args| {
            let (src, dst) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let n = k.dim(&src.at([]), 0)?;
            let steps = k.idiv(n, WIDTH as i32);
            let pairs = k.idiv(steps, 2);
            let last_pair = k.isub(pairs, 1);
            let input = PipelineOperand::rows(src, [WIDTH]);
            let output = PipelineOperand::rows(dst, [WIDTH]).block_index(move |k, step| {
                Ok(match blocks {
                    Blocks::Pairs => k.idiv(step, 2),
                    Blocks::Reversed => {
                        let pair = k.idiv(step, 2);
                        k.isub(last_pair, pair)
                    }
                    Blocks::One => k.constant(0),
                })
            });
            k.emit_pipeline(0, steps, &[input], &[output], |k, step| {
                let (x, acc) = (k.load(&step.inputs[0])?, &step.outputs[0]);
                let first = step.outputs[0]
                    .is_first_step
                    .ok_or("no flag")
                    .map_err(|e| tpu_kernel::KernelError::Operand(e.to_owned()))?;
                k.when_else(
                    first,
                    |k| k.store(acc, x),
                    |k| {
                        let sum = k.load(acc)?;
                        let sum = k.add(sum, x)?;
                        k.store(acc, sum)
                    },
                )
            })
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("pipelined_pairs");
    let src = signature.input_hbm(Spec::new(f32s, [6 * WIDTH]));
    let dst = signature.output_hbm(Spec::new(f32s, [3 * WIDTH]));
    let typed = signature.build(|kx, args| {
        let (src, dst) = (kx.open_hbm_in(args, src)?, kx.open_hbm_out(args, dst)?);
        let steps = src.dim(0) / WIDTH as i32;
        let last_pair = steps / 2 - 1;
        let input = Piped::rows(&src.all(), [WIDTH]);
        let output = Piped::rows(&dst.all(), [WIDTH]);
        let output = match blocks {
            Blocks::Pairs => output.block_index(|step| step / 2),
            Blocks::Reversed => output.block_index(move |step| last_pair - step / 2),
            Blocks::One => output.block_index(move |_| kx.int(0)),
        };
        kx.emit_pipeline(0, steps, &[input], &[output], |_, inputs, outputs| {
            let (x, acc) = (inputs[0].load(), &outputs[0]);
            // Every step of an input is the first of its block: nothing is recorded for it.
            assert_eq!(inputs[0].is_first_step().known(), Some(true));
            assert_eq!(acc.is_first_step().known(), None);
            kx.when_else(acc.is_first_step(), || acc.store(x), || acc.store(acc.load() + x));
        });
        Ok(())
    })?;
    Ok((raw, typed))
}

#[test]
fn an_accumulating_pipeline_records_what_the_raw_one_records() -> Result {
    for blocks in [Blocks::Pairs, Blocks::Reversed, Blocks::One] {
        let (raw, typed) = pair_sums(blocks)?;
        same(&raw, &typed)?;
        // Five carries (block, slot, next block, previous block, whether there is one).
        let text = mosaic(&typed)?;
        assert!(text.contains("-> (i32, i32, i32, i32, i32)"), "{text}");
    }
    Ok(())
}

#[test]
fn a_multi_slot_pipeline_records_what_the_raw_one_records() -> Result {
    const WIDTH: i64 = 128;
    let vector = spec::f32([7 * WIDTH]);
    let raw = Kernel::builder("pipelined_slots")
        .input(OperandSpec::hbm(vector.clone()))
        .input(OperandSpec::hbm(vector.clone()))
        .output(OperandSpec::hbm(vector.clone()))
        .build(|k, args| {
            let (a, b, dst) = (args.hbm_input(0)?, args.hbm_input(1)?, args.hbm_output(0)?);
            let inputs =
                [PipelineOperand::rows(a, [WIDTH]).num_slots(3), PipelineOperand::rows(b, [WIDTH])];
            let output = PipelineOperand::rows(dst, [WIDTH]);
            k.emit_pipeline(0, 7, &inputs, &[output], |k, step| {
                let (x, y) = (k.load(&step.inputs[0])?, k.load(&step.inputs[1])?);
                let sum = k.add(x, y)?;
                k.store(&step.outputs[0], sum)
            })
        })?;

    let f32s = FloatDType::F32;
    let mut signature = Signature::new("pipelined_slots");
    let a = signature.input_hbm(Spec::new(f32s, [7 * WIDTH]));
    let b = signature.input_hbm(Spec::new(f32s, [7 * WIDTH]));
    let dst = signature.output_hbm(Spec::new(f32s, [7 * WIDTH]));
    let typed = signature.build(|kx, args| {
        let (a, b) = (kx.open_hbm_in(args, a)?, kx.open_hbm_in(args, b)?);
        let dst = kx.open_hbm_out(args, dst)?;
        let inputs = [Piped::rows(&a.all(), [WIDTH]).num_slots(3), Piped::rows(&b.all(), [WIDTH])];
        let output = Piped::rows(&dst.all(), [WIDTH]);
        kx.emit_pipeline(0, 7, &inputs, &[output], |_, inputs, outputs| {
            outputs[0].store(inputs[0].load() + inputs[1].load());
        });
        Ok(())
    })?;
    // Three slots of 128 elements side by side.
    assert!(mosaic(&typed)?.contains("memref<384xf32"));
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
