//! The kernels of the vision tower, and the one that puts its output among
//! the token embeddings.
//!
//! Patches are rows: `f32[rows, width]`, `rows` a multiple of 128 (an image
//! is padded with rows that attention ignores).

use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::{
    Comparison, ContractPrecision, DType, DotOptions, Grid, IndexMap, Ix, Kernel, KernelError,
    OperandSpec, ScratchSpec,
};
use tpu_types::spec;

use super::attention::Rotation;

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

/// `nn.LayerNorm(width, eps)` on each row of `f32[rows, width]`: `(x -
/// mean) / sqrt(var + eps) * weight + bias`, the variance biased.
///
/// Inputs: `x`, `weight` and `bias` (`f32[1, width]`). Output: `f32[rows,
/// width]`.
pub fn layernorm(rows: i64, width: i64, eps: f32) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    let block =
        || OperandSpec::blocked(spec::f32([rows, width]), [PATCH_BLOCK, width], row_block());
    let vector = || OperandSpec::blocked(spec::f32([1, width]), [1, width], whole());
    Kernel::builder("layernorm")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(block())
        .input(vector())
        .input(vector())
        .output(block())
        .build(move |b, args| {
            let x = b.load(&args.input(0)?)?;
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
pub fn vision_rope(rows: i64, width: i64) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    let table =
        || OperandSpec::blocked(spec::f32([rows, LANES]), [PATCH_BLOCK, LANES], row_block());
    let half = || OperandSpec::blocked(spec::f32([rows, width]), [PATCH_BLOCK, width], row_block());
    Kernel::builder("vision_rope")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(OperandSpec::blocked(
            spec::f32([rows, 3 * width]),
            [PATCH_BLOCK, 3 * width],
            row_block(),
        ))
        .input(table())
        .input(table())
        .input(table())
        .output(half())
        .output(half())
        .build(move |b, args| {
            let qkv = args.input(0)?;
            let rope = Rotation {
                cos: b.load(&args.input(1)?)?,
                sin_lo: b.load(&args.input(2)?)?,
                sin_hi: b.load(&args.input(3)?)?,
            };
            for (which, out) in [(0, args.output(0)?), (1, args.output(1)?)] {
                for tile in 0..width / LANES {
                    let column = which * width + tile * LANES;
                    let x = b.load(&qkv.at([Ix::All, Ix::ds(column as i32, LANES)]))?;
                    let rotated = rope.apply(b, x)?;
                    let at = [Ix::All, Ix::ds((tile * LANES) as i32, LANES)];
                    b.store(&out.at(at), rotated)?;
                }
            }
            Ok(())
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
pub fn vision_attention(rows: i64, width: i64) -> Result<Kernel, KernelError> {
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
        .input(OperandSpec::blocked(spec::f32([rows, width]), [PATCH_BLOCK, LANES], tile(0)))
        .input(OperandSpec::blocked(spec::f32([rows, width]), [rows, LANES], column(0)))
        .input(OperandSpec::blocked(spec::f32([rows, 3 * width]), [rows, LANES], column(2 * pairs)))
        .output(OperandSpec::blocked(spec::f32([rows, width]), [PATCH_BLOCK, LANES], tile(0)))
        .build(move |b, args| {
            let prefetch = args.prefetch(0)?;
            let count = b.smem_load(&prefetch, &[0.into()])?;
            let segment = b.smem_load(&prefetch, &[1.into()])?;
            let q = b.load(&args.input(0)?)?;
            let (keys, values) = (args.input(1)?, args.input(2)?);
            // The segment of each query row.
            let query_rows = b.iota(&[PATCH_BLOCK, LANES], 0)?;
            let first_query = b.program_id(0)?;
            let first_query = b.imul(first_query, PATCH_BLOCK as i32);
            let first_query = b.broadcast(first_query, query_rows)?;
            let query_index = b.add(query_rows, first_query)?;
            let segments = b.broadcast(segment, query_rows)?;
            let query_segment = b.div(query_index, segments)?;
            let lanes = b.iota(&[PATCH_BLOCK, LANES], 1)?;
            let half = b.splat(VISION_HEAD_DIM as f64, lanes)?;
            let first_head = b.compare_tiles(lanes, Comparison::Lt, half)?;
            let zero = b.full(&[PATCH_BLOCK, LANES], DType::F32, 0.0)?;
            let qa = b.select_tiles(first_head, q, zero)?;
            let qb = b.select_tiles(first_head, zero, q)?;
            let columns = b.iota(&[PATCH_BLOCK, LANES], 1)?;
            let counts = b.broadcast(count, columns)?;
            let floor = b.full(&[PATCH_BLOCK, LANES], DType::F32, -1e30)?;
            let scores_options = DotOptions {
                transpose_rhs: true,
                precision: Some(ContractPrecision::Fp32),
                ..DotOptions::default()
            };
            let plain =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            let scale = b.splat(1.0 / (VISION_HEAD_DIM as f64).sqrt(), zero)?;
            let init = ((floor, zero), (floor, zero), zero);
            let blocks = (rows / PATCH_BLOCK) as i32;
            let ((_, sum_a), (_, sum_b), acc) = b.fori_loop(
                0,
                blocks,
                init,
                move |b, i, ((max_a, sum_a), (max_b, sum_b), acc)| {
                    let first = b.imul(i, PATCH_BLOCK as i32);
                    let first = b.multiple_of(first, PATCH_BLOCK as i32);
                    let window = [Ix::ds(first, PATCH_BLOCK), Ix::All];
                    let k = b.load(&keys.at(window))?;
                    let v = b.load(&values.at(window))?;
                    let offset = b.broadcast(first, columns)?;
                    let key_index = b.add(columns, offset)?;
                    let padding = b.compare_tiles(key_index, Comparison::Ge, counts)?;
                    let key_segment = b.div(key_index, segments)?;
                    let elsewhere = b.compare_tiles(key_segment, Comparison::Ne, query_segment)?;
                    let padding = b.mask_or(padding, elsewhere)?;
                    let mut heads = Vec::new();
                    for (query, max, sum) in [(qa, max_a, sum_a), (qb, max_b, sum_b)] {
                        let scores = b.dot_with(query, k, scores_options)?;
                        let scores = b.mul(scores, scale)?;
                        let scores = b.select_tiles(padding, floor, scores)?;
                        let row_max = b.reduce_max(scores, 1)?;
                        let row_max = b.broadcast_to(row_max, &[PATCH_BLOCK, LANES])?;
                        let new_max = b.max(max, row_max)?;
                        let shifted = b.sub(scores, new_max)?;
                        let p = b.exp(shifted)?;
                        let drift = b.sub(max, new_max)?;
                        let correction = b.exp(drift)?;
                        let row_sum = b.reduce_sum(p, 1)?;
                        let row_sum = b.broadcast_to(row_sum, &[PATCH_BLOCK, LANES])?;
                        let scaled = b.mul(sum, correction)?;
                        let new_sum = b.add(scaled, row_sum)?;
                        let weighted = b.dot_with(p, v, plain)?;
                        heads.push((new_max, new_sum, correction, weighted));
                    }
                    let (a, c) = (heads[0], heads[1]);
                    let correction = b.select_tiles(first_head, a.2, c.2)?;
                    let weighted = b.select_tiles(first_head, a.3, c.3)?;
                    let acc = b.mul(acc, correction)?;
                    let acc = b.add(acc, weighted)?;
                    Ok(((a.0, a.1), (c.0, c.1), acc))
                },
            )?;
            let sum = b.select_tiles(first_head, sum_a, sum_b)?;
            let out = b.div(acc, sum)?;
            b.store(&args.output(0)?, out)
        })
}

/// Rows of an output block of [`merge_rows`].
const MERGED_BLOCK: i64 = PATCH_BLOCK / 4;

/// Groups of four consecutive rows side by side: `f32[rows, width]` to
/// `f32[rows / 4, 4 * width]` (`x.view(-1, 4 * width)` in the patch
/// merger, whose patches come in 2x2 blocks).
///
/// Row `r` of the output part `j` is row `4r + j` of the input, picked with
/// a product by a 0/1 matrix, exact at `f32` precision.
pub fn merge_rows(rows: i64, width: i64) -> Result<Kernel, KernelError> {
    check_rows(rows)?;
    Kernel::builder("merge_rows")
        .grid(Grid::new([rows / PATCH_BLOCK]).semantics([Parallel]))
        .input(OperandSpec::blocked(spec::f32([rows, width]), [PATCH_BLOCK, width], row_block()))
        .output(OperandSpec::blocked(
            spec::f32([rows / 4, 4 * width]),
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
            let one = b.full(&[MERGED_BLOCK, PATCH_BLOCK], DType::F32, 1.0)?;
            let zero = b.full(&[MERGED_BLOCK, PATCH_BLOCK], DType::F32, 0.0)?;
            let exact =
                DotOptions { precision: Some(ContractPrecision::Fp32), ..DotOptions::default() };
            for j in 0..4 {
                let offset = b.splat(j as f64, base)?;
                let source = b.add(base, offset)?;
                let picks = b.compare_tiles(columns, Comparison::Eq, source)?;
                let selection = b.select_tiles(picks, one, zero)?;
                let part = b.dot_with(selection, x, exact)?;
                let at = [Ix::All, Ix::ds((j * width) as i32, width)];
                b.store(&out.at(at), part)?;
            }
            Ok(())
        })
}

/// Copies rows of `features` (`f32[feature_rows, width]`, in HBM) into a
/// chunk of embeddings (`f32[chunk, width]`): with the scalar-prefetch input
/// `s32[3] = [to, from, count]`, rows `from..from + count` replace rows
/// `to..to + count`. This is how the image features take the place of the
/// image's placeholder tokens.
pub fn insert_rows(chunk: i64, width: i64, feature_rows: i64) -> Result<Kernel, KernelError> {
    Kernel::builder("insert_rows")
        .scalar_prefetch(spec::s32([3]))
        .input(OperandSpec::vmem(spec::f32([chunk, width])))
        .input(OperandSpec::hbm(spec::f32([feature_rows, width])))
        .output(OperandSpec::vmem(spec::f32([chunk, width])))
        .scratch(ScratchSpec::Vmem(spec::f32([1, width])))
        .scratch(ScratchSpec::DmaSemaphore)
        .build(move |b, args| {
            let prefetch = args.prefetch(0)?;
            let to = b.smem_load(&prefetch, &[0.into()])?;
            let from = b.smem_load(&prefetch, &[1.into()])?;
            let count = b.smem_load(&prefetch, &[2.into()])?;
            let x = b.load(&args.input(0)?)?;
            let features = args.hbm_input(1)?;
            let (buffer, semaphore) = (args.take_vmem(0)?, args.take_semaphore(1)?);
            let rows = b.iota(&[chunk, width], 0)?;
            let x = b.fori_loop_dynamic(0, count, 1, x, move |b, r, x| {
                let source = b.iadd(from, r);
                let target = b.iadd(to, r);
                let dma =
                    b.copy_in(features.at([Ix::ds(source, 1), Ix::All]), buffer, semaphore)?;
                let (row_buffer, _) = b.wait(dma);
                let row = b.load(&row_buffer)?;
                let row = b.broadcast_to(row, &[chunk, width])?;
                let wanted = b.broadcast(target, rows)?;
                let is_target = b.compare_tiles(rows, Comparison::Eq, wanted)?;
                b.select_tiles(is_target, row, x)
            })?;
            b.store(&args.output(0)?, x)
        })
}
