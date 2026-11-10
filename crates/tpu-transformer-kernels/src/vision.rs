//! The kernels of the vision tower, and the one that puts its output among
//! the token embeddings.
//!
//! Patches are rows: `f32[rows, width]`, `rows` a multiple of 128 (an image
//! is padded with rows that attention ignores).

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    Comparison, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelError, OperandSpec,
    ScratchSpec,
};
use tpu_kiln::{Dim, Float, FloatDType, Int, KilnError, with_builder};
use tpu_types::spec;

use super::Numerics;
use super::attention::Rope;

/// Rows of a block of patches.
pub const PATCH_BLOCK: i64 = 128;
/// Lanes of a tile.
const LANES: i64 = 128;
/// Width of a vision attention head: two heads per lane tile.
pub const VISION_HEAD_DIM: i64 = 64;

fn check_rows(rows: i64) -> Result<(), KernelError> {
    if rows <= 0 || rows % PATCH_BLOCK != 0 {
        return Err(KernelError::Shape(format!("{rows} patch rows: need a multiple of 128")));
    }
    Ok(())
}

fn row_block() -> IndexMap {
    IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
}

fn whole() -> IndexMap {
    IndexMap::new(|ib, _| Ok(vec![ib.constant(0), ib.constant(0)]))
}

/// `nn.LayerNorm(width, eps)` on each row of `[rows, width]`: `(x - mean)
/// / sqrt(var + eps) * weight + bias`, the variance biased.
///
/// Inputs: `x`, `weight` and `bias` (`f32[1, width]`). Output: `[rows,
/// width]`; activations of the `numerics` type.
pub fn layernorm(
    rows: i64,
    width: i64,
    eps: f32,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    let block =
        || OperandSpec::blocked(numerics.spec([rows, width]), [PATCH_BLOCK, width], row_block());
    let vector = || OperandSpec::blocked(spec::f32([1, width]), [1, width], whole());
    Kernel::builder("layernorm")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(block())
        .input(vector())
        .input(vector())
        .output(block())
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let x = b.cast(x, DType::F32)?;
            let weight = b.load(&args.input(1)?)?;
            let bias = b.load(&args.input(2)?)?;
            let dims = [PATCH_BLOCK, width];
            let sum = b.reduce_sum(x, 1)?;
            let count = b.splat(width as f64, sum)?;
            let mean = b.div(sum, count)?;
            let mean = b.broadcast_to(mean, &dims)?;
            let centered = b.sub(x, mean)?;
            let squares = b.mul(centered, centered)?;
            let variance = b.reduce_sum(squares, 1)?;
            let variance = b.div(variance, count)?;
            let eps = b.splat(f64::from(eps), variance)?;
            let variance = b.add(variance, eps)?;
            let inverse = b.rsqrt(variance)?;
            let inverse = b.broadcast_to(inverse, &dims)?;
            let normalized = b.mul(centered, inverse)?;
            let weight = b.broadcast_to(weight, &dims)?;
            let bias = b.broadcast_to(bias, &dims)?;
            let scaled = b.mul(normalized, weight)?;
            let y = b.add(scaled, bias)?;
            let y = b.cast(y, numerics.dtype())?;
            b.store(&args.output(0)?, y)
        })
}

/// The rotary embedding of the queries and keys of the vision attention.
///
/// Inputs: `qkv` (`f32[rows, 3 * width]`, the output of `attn.qkv`: queries,
/// keys, values), and `cos`, `sin_lo`, `sin_hi` (`f32[rows, 128]`, the
/// rotation of each patch on a lane tile, which holds two heads; with `θ`
/// the angle of lane `i % 64`, lanes with `i % 64 < 32` hold `cos θ` and
/// `-sin θ`, the others `cos θ` and, in `sin_hi`, `sin θ`). Outputs: the
/// rotated queries and keys, `f32[rows, width]` each.
pub fn vision_rope(rows: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    let table =
        || OperandSpec::blocked(spec::f32([rows, LANES]), [PATCH_BLOCK, LANES], row_block());
    let half =
        || OperandSpec::blocked(numerics.spec([rows, width]), [PATCH_BLOCK, width], row_block());
    Kernel::builder("vision_rope")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(OperandSpec::blocked(
            numerics.spec([rows, 3 * width]),
            [PATCH_BLOCK, 3 * width],
            row_block(),
        ))
        .input(table())
        .input(table())
        .input(table())
        .output(half())
        .output(half())
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let dtype = numerics.float_dtype();
                let qkv = kx.input::<2, Float>(args, 0)?;
                let rope = Rope {
                    cos: kx.input::<2, Float>(args, 1)?.load(),
                    sin_lo: kx.input::<2, Float>(args, 2)?.load(),
                    sin_hi: kx.input::<2, Float>(args, 3)?.load(),
                };
                for (which, out) in
                    [(0, kx.output::<2, Float>(args, 0)?), (1, kx.output::<2, Float>(args, 1)?)]
                {
                    for tile in 0..width / LANES {
                        let column = which * width + tile * LANES;
                        let x = qkv
                            .load_at([Dim::All, Dim::ds(column as i32, LANES)])
                            .cast(FloatDType::F32);
                        let rotated = rope.apply(kx, x).cast(dtype);
                        out.store_at([Dim::All, Dim::ds((tile * LANES) as i32, LANES)], rotated);
                    }
                }
                Ok(())
            })??)
        })
}

/// Full (non-causal) attention between the patches of one image, or of one
/// pair of video frames, heads of [`VISION_HEAD_DIM`] lanes, two per lane
/// tile.
///
/// The scalar-prefetch input is `s32[2] = [count, segment]`: rows at and
/// beyond `count` are padding, which no row attends to, and a row attends
/// only to the rows of its own `segment` rows (an image is one segment; a
/// video has one per pair of frames). Inputs: the rotated queries
/// and keys (`f32[rows, width]`, from [`vision_rope`]) and `qkv` (for the
/// values, columns `2 * width..`). Output: `f32[rows, width]`, each head's
/// output in its lanes. The grid is (query block, pair of heads); each step
/// reads all the keys of its pair, [`PATCH_BLOCK`] at a time, with a
/// running softmax.
pub fn vision_attention(rows: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    let pairs = width / LANES;
    let tile = |column: i64| {
        IndexMap::new(move |ib, grid| {
            let at = ib.iadd(grid[1], column as i32);
            Ok(vec![grid[0], at])
        })
    };
    let column = |offset: i64| {
        IndexMap::new(move |ib, grid| {
            let at = ib.iadd(grid[1], offset as i32);
            Ok(vec![ib.constant(0), at])
        })
    };
    Kernel::builder("vision_attention")
        .grid(Grid::new([rows / PATCH_BLOCK, pairs]).semantics([Parallel, Parallel]))
        .scalar_prefetch(spec::s32([2]))
        .input(OperandSpec::blocked(numerics.spec([rows, width]), [PATCH_BLOCK, LANES], tile(0)))
        .input(OperandSpec::blocked(numerics.spec([rows, width]), [rows, LANES], column(0)))
        .input(OperandSpec::blocked(
            numerics.spec([rows, 3 * width]),
            [rows, LANES],
            column(2 * pairs),
        ))
        .output(OperandSpec::blocked(numerics.spec([rows, width]), [PATCH_BLOCK, LANES], tile(0)))
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let dtype = numerics.float_dtype();
                let prefetch = kx.prefetch::<1, Int>(args, 0)?;
                let count = prefetch.load([0.into()]);
                let segment = prefetch.load([1.into()]);
                let q = kx.input::<2, Float>(args, 0)?.load();
                let keys = kx.input::<2, Float>(args, 1)?;
                let values = kx.input::<2, Float>(args, 2)?;
                // The segment of each query row.
                let query_rows = kx.iota([PATCH_BLOCK, LANES], 0);
                let first_query = kx.program_id(0) * PATCH_BLOCK as i32;
                let first_query = first_query.broadcast_like(query_rows);
                let query_index = query_rows + first_query;
                let segments = segment.broadcast_like(query_rows);
                let query_segment = query_index / segments;
                let lanes = kx.iota([PATCH_BLOCK, LANES], 1);
                let half = lanes.splat(VISION_HEAD_DIM as f64);
                let first_head = lanes.lt(half);
                let zero = kx.full([PATCH_BLOCK, LANES], FloatDType::F32, 0.0);
                let q = q.cast(FloatDType::F32);
                let qa = first_head.select(q, zero);
                let qb = first_head.select(zero, q);
                let (qa, qb) = (qa.cast(dtype), qb.cast(dtype));
                let columns = kx.iota([PATCH_BLOCK, LANES], 1);
                let counts = count.broadcast_like(columns);
                let floor = kx.full([PATCH_BLOCK, LANES], FloatDType::F32, -1e30);
                let scores_options = DotOptions {
                    transpose_rhs: true,
                    precision: numerics.precision(),
                    ..DotOptions::default()
                };
                let plain = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
                let scale = zero.splat(1.0 / (VISION_HEAD_DIM as f64).sqrt());
                let init = ((floor, zero), (floor, zero), zero);
                let blocks = (rows / PATCH_BLOCK) as i32;
                let ((_, sum_a), (_, sum_b), acc) =
                    kx.for_range(0, blocks, init, |i, ((max_a, sum_a), (max_b, sum_b), acc)| {
                        let first = (i * PATCH_BLOCK as i32).multiple_of(PATCH_BLOCK as i32);
                        let window = [Dim::ds(first, PATCH_BLOCK), Dim::All];
                        let k = keys.load_at(window);
                        let v = values.load_at(window);
                        let offset = first.broadcast_like(columns);
                        let key_index = columns + offset;
                        let padding = key_index.ge(counts);
                        let key_segment = key_index / segments;
                        let elsewhere = key_segment.ne_tile(query_segment);
                        let padding = padding | elsewhere;
                        let mut heads = Vec::new();
                        for (query, max, sum) in [(qa, max_a, sum_a), (qb, max_b, sum_b)] {
                            let scores = query.dot_with(k, scores_options) * scale;
                            let scores = padding.select(floor, scores);
                            let row_max = scores.reduce_max(1).broadcast_to([PATCH_BLOCK, LANES]);
                            let new_max = max.max(row_max);
                            let p = (scores - new_max).exp();
                            let correction = (max - new_max).exp();
                            let row_sum = p.sum(1).broadcast_to([PATCH_BLOCK, LANES]);
                            let new_sum = sum * correction + row_sum;
                            let weighted = p.cast(dtype).dot_with(v, plain);
                            heads.push((new_max, new_sum, correction, weighted));
                        }
                        let (a, c) = (heads[0], heads[1]);
                        let correction = first_head.select(a.2, c.2);
                        let weighted = first_head.select(a.3, c.3);
                        let acc = acc * correction + weighted;
                        ((a.0, a.1), (c.0, c.1), acc)
                    });
                let sum = first_head.select(sum_a, sum_b);
                let out = (acc / sum).cast(dtype);
                kx.output::<2, Float>(args, 0)?.store(out);
                Ok(())
            })??)
        })
}

/// Rows of an output block of [`merge_rows`].
const MERGED_BLOCK: i64 = PATCH_BLOCK / 4;

/// Groups of four consecutive rows side by side: `[rows, width]` to
/// `[rows / 4, 4 * width]` (`x.view(-1, 4 * width)` in the patch merger,
/// whose patches come in 2x2 blocks).
///
/// Row `r` of the output part `j` is row `4r + j` of the input, picked with
/// a product by a 0/1 matrix: exact at `f32` precision, or in one pass on
/// `bf16` values.
pub fn merge_rows(rows: i64, width: i64, numerics: Numerics) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    Kernel::builder("merge_rows")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(OperandSpec::blocked(
            numerics.spec([rows, width]),
            [PATCH_BLOCK, width],
            row_block(),
        ))
        .output(OperandSpec::blocked(
            numerics.spec([rows / 4, 4 * width]),
            [MERGED_BLOCK, 4 * width],
            row_block(),
        ))
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
            let out = args.output(0)?;
            let rows = b.iota(&[MERGED_BLOCK, PATCH_BLOCK], 0)?;
            let columns = b.iota(&[MERGED_BLOCK, PATCH_BLOCK], 1)?;
            let four = b.splat(4.0, rows)?;
            let base = b.mul(rows, four)?;
            let one = b.full(&[MERGED_BLOCK, PATCH_BLOCK], numerics.dtype(), 1.0)?;
            let zero = b.full(&[MERGED_BLOCK, PATCH_BLOCK], numerics.dtype(), 0.0)?;
            let exact = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
            for j in 0..4 {
                let offset = b.splat(j as f64, base)?;
                let source = b.add(base, offset)?;
                let picks = b.compare_tiles(columns, Comparison::Eq, source)?;
                let selection = b.select_tiles(picks, one, zero)?;
                let part = b.dot_with(selection, x, exact)?;
                let part = b.cast(part, numerics.dtype())?;
                let at = [Ix::All, Ix::ds((j * width) as i32, width)];
                b.store(&out.at(at), part)?;
            }
            Ok(())
        })
}

/// Rows of `features` read at a time by [`insert_rows`]: one `bf16` tile.
const FEATURE_BLOCK: i64 = 16;

/// Copies rows of `features` (`[feature_rows, width]`, in HBM) into a chunk
/// of embeddings (`[chunk, width]`): with the scalar-prefetch input `s32[3]
/// = [to, from, count]`, rows `from..from + count` replace rows `to..to +
/// count`. This is how the image features take the place of the image's
/// placeholder tokens. The features are read [`FEATURE_BLOCK`] rows at a
/// time and placed by a product with a 0/1 matrix (exact), so that no lone
/// `bf16` row is moved.
pub fn insert_rows(
    chunk: i64,
    width: i64,
    feature_rows: i64,
    numerics: Numerics,
) -> Result<Kernel, KernelError> {
    if feature_rows % FEATURE_BLOCK != 0 {
        return Err(KernelError::Shape(format!(
            "{feature_rows} feature rows: need a multiple of 16"
        )));
    }
    Kernel::builder("insert_rows")
        .scalar_prefetch(spec::s32([3]))
        .input(OperandSpec::vmem(numerics.spec([chunk, width])))
        .input(OperandSpec::hbm(numerics.spec([feature_rows, width])))
        .output(OperandSpec::vmem(numerics.spec([chunk, width])))
        .scratch(ScratchSpec::Vmem(numerics.spec([FEATURE_BLOCK, width])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |b, args| {
            Ok(with_builder(b, |kx| -> Result<(), KilnError> {
                let dtype = numerics.float_dtype();
                let prefetch = kx.prefetch::<1, Int>(args, 0)?;
                let to = prefetch.load([0.into()]);
                let from = prefetch.load([1.into()]);
                let count = prefetch.load([2.into()]);
                let x = kx.input::<2, Float>(args, 0)?.load().cast(FloatDType::F32);
                let features = kx.hbm_input::<2, Float>(args, 1)?;
                let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
                let mut semaphore = kx.dma_semaphore(args, 1)?;
                // For each row of the chunk, the feature row it receives.
                let rows = kx.iota([chunk, width], 0);
                let shift = from - to;
                let shifts = shift.broadcast_like(rows);
                let source = rows + shifts;
                let tos = to.broadcast_like(rows);
                let end = to + count;
                let ends = end.broadcast_like(rows);
                let after_start = rows.ge(tos);
                let before_end = rows.lt(ends);
                let receiving = after_start & before_end;
                let pick_rows = kx.iota([chunk, FEATURE_BLOCK], 0);
                let pick_columns = kx.iota([chunk, FEATURE_BLOCK], 1);
                let pick_shifts = shift.broadcast_like(pick_rows);
                let wanted = pick_rows + pick_shifts;
                let one = kx.full([chunk, FEATURE_BLOCK], dtype, 1.0);
                let zero = kx.full([chunk, FEATURE_BLOCK], dtype, 0.0);
                let exact = DotOptions { precision: numerics.precision(), ..DotOptions::default() };
                let first = from / FEATURE_BLOCK as i32;
                let last = from + count;
                let last = last - 1;
                let last = last / FEATURE_BLOCK as i32;
                let last = last + 1;
                let x = kx.for_range(first, last, x, |i, x| {
                    let block_start = (i * FEATURE_BLOCK as i32).multiple_of(FEATURE_BLOCK as i32);
                    let rows_of_block =
                        features.view::<2, _>([Dim::ds(block_start, FEATURE_BLOCK), Dim::All]);
                    buffer.copy_in(&rows_of_block, &mut semaphore).wait();
                    let block = buffer.load();
                    // Row r takes feature row `r + from - to`, if it is in the block.
                    let starts = block_start.broadcast_like(pick_columns);
                    let feature = pick_columns + starts;
                    let picks = feature.eq_tile(wanted);
                    let selection = picks.select(one, zero);
                    let placed = selection.dot_with(block, exact);
                    let block_starts = block_start.broadcast_like(rows);
                    let in_block = source.ge(block_starts);
                    let block_end = block_start + FEATURE_BLOCK as i32;
                    let block_ends = block_end.broadcast_like(rows);
                    let below_end = source.lt(block_ends);
                    let in_block = in_block & below_end;
                    let taken = in_block & receiving;
                    taken.select(placed, x)
                });
                kx.output::<2, Float>(args, 0)?.store(x.cast(dtype));
                Ok(())
            })??)
        })
}
