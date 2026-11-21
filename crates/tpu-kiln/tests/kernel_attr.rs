//! `#[tpu_kiln::kernel]`: four kernels of `tpu-transformer-kernels` declared by their
//! signatures give the Mosaic (and the StableHLO call) of the originals, byte for byte.

use tpu_kernel::Kernel;
use tpu_kiln::{Float, FloatDType, IntDType, KilnError, Signature, Spec};
use tpu_transformer_kernels::Numerics;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

/// The Mosaic and the StableHLO of `kernel`.
fn lowered(kernel: &Kernel) -> Result<(String, String)> {
    let lowered = tpu_runtime::lower(kernel, Default::default())?;
    Ok((lowered.mosaic, lowered.stablehlo))
}

fn assert_same(old: &Kernel, new: &Kernel, case: &str) -> Result {
    let (old, new) = (lowered(old)?, lowered(new)?);
    assert_eq!(new.0, old.0, "Mosaic of {case}");
    assert_eq!(new.1, old.1, "StableHLO of {case}");
    Ok(())
}

/// The ported kernels, under the names of the originals (the name is the kernel's).
mod ported {
    use tpu_kernel::{DotOptions, IndexMap};
    use tpu_kiln::{Float, FloatDType, Int, Kx, Smem, Tile, Vmem};

    /// Rows of a `bf16` tile: the block the embedding table is read in.
    pub const TABLE_BLOCK: i64 = 16;

    /// A copy of `tpu_transformer_kernels::norm::normalize_tiles`, which is not public.
    fn normalize_tiles<'c>(
        x: Tile<'c, 2, Float>,
        scale: Tile<'c, 2, Float>,
        eps: f32,
    ) -> Tile<'c, 2, Float> {
        let dims = x.dims();
        let mean = (x * x).sum(1) / dims[1] as f32;
        let inv_rms = (mean + eps).rsqrt().broadcast_to(dims);
        let scale = scale.broadcast_to(dims);
        x * inv_rms * scale
    }

    /// A copy of `tpu_transformer_kernels::linear::project_tiles`.
    fn project_tiles<'c>(x: Tile<'c, 2, Float>, w: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
        x.cast(FloatDType::BF16)
            .dot_with(w, DotOptions { transpose_rhs: true, ..DotOptions::default() })
    }

    fn rows_of_weight() -> IndexMap {
        IndexMap::new(|ib, grid| Ok(vec![grid[0], ib.constant(0)]))
    }

    fn columns() -> IndexMap {
        IndexMap::new(|ib, grid| Ok(vec![ib.constant(0), grid[0]]))
    }

    /// The aligned table block of token `grid[0]`, from the prefetched positions.
    fn table_block_of_token() -> IndexMap {
        IndexMap::new(|ib, grid| {
            let prefetch = ib.prefetch(0)?;
            let at = ib.imul(grid[0], 2);
            Ok(vec![ib.smem_load(&prefetch, &[at.into()])?, ib.constant(0)])
        })
    }

    fn output_block_of_token(output_block: i64) -> IndexMap {
        IndexMap::new(move |ib, grid| {
            Ok(vec![ib.idiv(grid[0], output_block as i32), ib.constant(0)])
        })
    }

    /// `x / sqrt(mean(x^2) + eps) * scale` over the last axis of `[rows, width]`.
    #[tpu_kiln::kernel]
    pub fn rmsnorm(
        kx: Kx,
        #[vmem(dtype, [rows, width])] x: &Vmem<2, Float>,
        #[vmem(FloatDType::F32, [1, width])] scale: &Vmem<2, Float>,
        #[vmem(dtype, [rows, width])] out: &mut Vmem<2, Float>,
        rows: i64,
        width: i64,
        eps: f32,
        dtype: FloatDType,
    ) {
        out.store(normalize_tiles(x.load().cast(FloatDType::F32), scale.load(), eps).cast(dtype));
    }

    /// `residual + parts[0] + .. + parts[cores - 1]`, in `f32`, rounded once.
    #[tpu_kiln::kernel(grid = [width / block], parallel)]
    pub fn sum_parts(
        #[blocked(FloatDType::F32, [cores * rows, width], [cores * rows, block], columns())]
        parts: &Vmem<2, Float>,
        #[blocked(dtype, [rows, width], [rows, block], columns())] residual: &Vmem<2, Float>,
        #[blocked(dtype, [rows, width], [rows, block], columns())] out: &mut Vmem<2, Float>,
        cores: i64,
        rows: i64,
        width: i64,
        block: i64,
        dtype: FloatDType,
    ) {
        let parts = parts.load();
        let mut sum = parts.slice([0, 0], [rows, block]);
        for core in 1..cores {
            sum += parts.slice([core * rows, 0], [rows, block]);
        }
        let residual = residual.load().cast(FloatDType::F32);
        out.store((sum + residual).cast(dtype));
    }

    /// `x[rows, k] @ w[n, k].T`.
    #[tpu_kiln::kernel(grid = [n / bn], parallel)]
    pub fn linear(
        #[vmem(dtype, [rows, k])] x: &Vmem<2, Float>,
        #[blocked(FloatDType::BF16, [n, k], [bn, k], rows_of_weight())] w: &Vmem<2, Float>,
        #[blocked(dtype, [rows, n], [rows, bn], columns())] out: &mut Vmem<2, Float>,
        rows: i64,
        k: i64,
        n: i64,
        bn: i64,
        dtype: FloatDType,
    ) {
        out.store(project_tiles(x.load(), w.load()).cast(dtype));
    }

    /// `x[rows, k] @ w[n, k].T + r`.
    #[tpu_kiln::kernel(grid = [n / bn], parallel)]
    pub fn linear_residual(
        #[vmem(dtype, [rows, k])] x: &Vmem<2, Float>,
        #[blocked(FloatDType::BF16, [n, k], [bn, k], rows_of_weight())] w: &Vmem<2, Float>,
        #[blocked(dtype, [rows, n], [rows, bn], columns())] r: &Vmem<2, Float>,
        #[blocked(dtype, [rows, n], [rows, bn], columns())] out: &mut Vmem<2, Float>,
        rows: i64,
        k: i64,
        n: i64,
        bn: i64,
        dtype: FloatDType,
    ) {
        let mut y = project_tiles(x.load(), w.load());
        y += r.load().cast(FloatDType::F32);
        out.store(y.cast(dtype));
    }

    /// The embeddings of `chunk` tokens, row `r` for token `r`, written `output_block` rows
    /// at a time.
    #[tpu_kiln::kernel(grid = [chunk])]
    pub fn embed_chunk(
        kx: Kx,
        #[prefetch([2 * chunk])] positions: &Smem<1, Int>,
        #[blocked(FloatDType::BF16, [vocab, width], [TABLE_BLOCK, width], table_block_of_token())]
        table: &Vmem<2, Float>,
        #[blocked(dtype, [chunk, width], [output_block, width], output_block_of_token(output_block))]
        out: &mut Vmem<2, Float>,
        chunk: i64,
        vocab: i64,
        width: i64,
        output_block: i64,
        dtype: FloatDType,
    ) {
        let token = kx.program_id(0);
        let at = token * 2 + 1;
        let row = positions.load([at.into()]);
        let block = table.load().cast(FloatDType::F32);
        let rows = kx.iota([TABLE_BLOCK, width], 0);
        let wanted = row.broadcast_like(rows);
        let is_row = rows.eq_tile(wanted);
        let zero = block.splat(0.0);
        let picked = is_row.select(block, zero);
        let embedding = picked.sum(0).broadcast_to([output_block, width]);
        // Row `token % output_block` of the output block.
        let previous = out.load().cast(FloatDType::F32);
        let slot = token % output_block as i32;
        let slots = kx.iota([output_block, width], 0);
        let wanted = slot.broadcast_like(slots);
        let is_slot = slots.eq_tile(wanted);
        let updated = is_slot.select(embedding, previous);
        out.store(updated.cast(dtype));
    }
}

/// The production API over the ported kernels: what a kernel computes before declaring its
/// operands (a block width, a check that can fail) is ordinary Rust in a wrapper.
mod wrappers {
    use tpu_kernel::{Kernel, KernelError};
    use tpu_kiln::KilnError;
    use tpu_transformer_kernels::Numerics;

    use super::ported;

    /// `tpu_transformer_kernels::linear::block_width`, which is not public.
    fn block_width(n: i64, k: i64) -> Result<i64, KernelError> {
        let fits = |b: i64| b * k * 2 <= 2 << 20;
        if n % 128 != 0 {
            return if fits(n) {
                Ok(n)
            } else {
                Err(KernelError::Shape(format!("no block width for {n} outputs of {k} inputs")))
            };
        }
        Ok((1..=n / 128).rev().map(|m| m * 128).find(|&b| n % b == 0 && fits(b)).unwrap_or(128))
    }

    pub fn sum_parts(
        cores: i64,
        rows: i64,
        width: i64,
        numerics: Numerics,
    ) -> Result<Kernel, KilnError> {
        let fits = |b: i64| cores * rows * b * 4 <= 4 << 20;
        let block = (1..=width / 128)
            .rev()
            .map(|m| m * 128)
            .find(|&b| width % b == 0 && fits(b))
            .ok_or_else(|| {
            KernelError::Shape(format!("no block for {cores} parts of {width}"))
        })?;
        ported::sum_parts(cores, rows, width, block, numerics.float_dtype())
    }

    pub fn linear(
        rows: i64,
        k: i64,
        n: i64,
        residual: bool,
        numerics: Numerics,
    ) -> Result<Kernel, KilnError> {
        let (bn, dtype) = (block_width(n, k)?, numerics.float_dtype());
        if residual {
            ported::linear_residual(rows, k, n, bn, dtype)
        } else {
            ported::linear(rows, k, n, bn, dtype)
        }
    }

    pub fn embed_chunk(
        chunk: i64,
        vocab: i64,
        width: i64,
        numerics: Numerics,
    ) -> Result<Kernel, KilnError> {
        let output_block = if numerics == Numerics::Bf16 { 16 } else { 8 };
        if vocab % ported::TABLE_BLOCK != 0 || chunk % output_block != 0 {
            return Err(KernelError::Shape(format!(
                "{vocab} embedding rows, {chunk} tokens: need multiples of 16 and {output_block}"
            ))
            .into());
        }
        ported::embed_chunk(chunk, vocab, width, output_block, numerics.float_dtype())
    }
}

#[test]
fn rmsnorm_is_byte_identical() -> Result {
    for (rows, width, eps, numerics) in [
        (16, 2048, 1e-6, Numerics::F32),
        (16, 2048, 1e-6, Numerics::Bf16),
        (128, 5120, 1e-5, Numerics::Bf16),
    ] {
        let old = tpu_transformer_kernels::rmsnorm(rows, width, eps, numerics)?;
        let new = ported::rmsnorm(rows, width, eps, numerics.float_dtype())?;
        assert!(lowered(&old)?.0.contains("math.rsqrt"));
        assert_same(&old, &new, &format!("rmsnorm {rows} {width} {numerics:?}"))?;
    }
    Ok(())
}

#[test]
fn sum_parts_is_byte_identical() -> Result {
    for (cores, rows, width, numerics) in [
        (8, 16, 5120, Numerics::Bf16),
        (2, 128, 2048, Numerics::F32),
        (4, 16, 1024, Numerics::Bf16),
    ] {
        let old = tpu_transformer_kernels::sum_parts(cores, rows, width, numerics)?;
        let new = wrappers::sum_parts(cores, rows, width, numerics)?;
        assert_same(&old, &new, &format!("sum_parts {cores} {rows} {width} {numerics:?}"))?;
    }
    Ok(())
}

#[test]
fn linear_is_byte_identical() -> Result {
    for (rows, k, n, residual, numerics) in [
        (16, 2048, 6144, false, Numerics::Bf16),
        (16, 2048, 2048, true, Numerics::Bf16),
        (32, 512, 384, true, Numerics::F32),
        (16, 1024, 248_320, false, Numerics::F32),
    ] {
        let old = tpu_transformer_kernels::linear(rows, k, n, residual, numerics)?;
        let new = wrappers::linear(rows, k, n, residual, numerics)?;
        assert_eq!(new.name(), old.name());
        assert_same(&old, &new, &format!("linear {rows} {k} {n} {residual} {numerics:?}"))?;
    }
    Ok(())
}

#[test]
fn embed_chunk_is_byte_identical() -> Result {
    for (chunk, vocab, width, numerics) in [
        (128, 248_320, 2048, Numerics::Bf16),
        (128, 1024, 512, Numerics::F32),
        (16, 256, 1024, Numerics::Bf16),
    ] {
        let old = tpu_transformer_kernels::embed_chunk(chunk, vocab, width, numerics)?;
        let new = wrappers::embed_chunk(chunk, vocab, width, numerics)?;
        assert_same(&old, &new, &format!("embed_chunk {chunk} {vocab} {width} {numerics:?}"))?;
    }
    // The wrapper's check still refuses what the original refuses.
    assert!(tpu_transformer_kernels::embed_chunk(12, 256, 128, Numerics::Bf16).is_err());
    assert!(wrappers::embed_chunk(12, 256, 128, Numerics::Bf16).is_err());
    Ok(())
}

mod arms {
    use tpu_kiln::{Float, FloatDType, Hbm, Int, IntDType, Signature, Smem};

    /// HBM operands, an alias and `configure`: an in-place kernel that writes nothing.
    #[tpu_kiln::kernel(configure = |s: &mut Signature| s.configure(|d| d.vmem_limit(1 << 25)))]
    pub fn in_place(
        #[hbm(FloatDType::F32, [rows, 128])] cache: &Hbm<2, Float>,
        #[hbm(FloatDType::F32, [rows, 128])]
        #[alias(cache)]
        out: &mut Hbm<2, Float>,
        rows: i64,
    ) {
        let _ = (cache, out);
    }

    /// SMEM operands.
    #[tpu_kiln::kernel(name = "smem_copy")]
    pub fn smem(
        #[smem(IntDType::S32, [4])] x: &Smem<1, Int>,
        #[smem(IntDType::S32, [4])] out: &mut Smem<1, Int>,
    ) {
        out.store([0.into()], x.load([1.into()]));
    }
}

#[test]
fn hbm_alias_configure_and_smem_are_the_hand_written_calls() -> Result {
    let new = arms::in_place(64)?;
    let mut sig = Signature::new("in_place");
    let cache = sig.input_hbm(Spec::new(FloatDType::F32, [64, 128]));
    let out = sig.output_hbm(Spec::new(FloatDType::F32, [64, 128]));
    sig.alias_hbm(cache, out);
    sig.configure(|d| d.vmem_limit(1 << 25));
    let old = sig.build(|kx, args| {
        let _ = (kx.open_hbm_in(args, cache)?, kx.open_hbm_out(args, out)?);
        Ok(())
    })?;
    assert_eq!(new.aliases(), [(0, 0)]);
    assert_eq!(new.vmem_limit(), Some(1 << 25));
    assert_same(&old, &new, "in_place")?;

    let new = arms::smem()?;
    let mut sig = Signature::new("smem_copy");
    let x = sig.input_smem(Spec::new(IntDType::S32, [4]));
    let out = sig.output_smem(Spec::new(IntDType::S32, [4]));
    let old = sig.build(|kx, args| {
        let (x, out) = (kx.open_smem::<1, tpu_kiln::Int>(args, x)?, kx.open_smem_out(args, out)?);
        out.store([0.into()], x.load([1.into()]));
        Ok(())
    })?;
    assert_same(&old, &new, "smem")?;
    Ok(())
}

/// A body that asks for a tile `[8, 256]` from one of `[8, 128]`: refused by the builder.
#[tpu_kiln::kernel]
fn refused(
    #[vmem(FloatDType::F32, [8, 128])] x: &tpu_kiln::Vmem<2, Float>,
    #[vmem(FloatDType::F32, [8, 256])] out: &mut tpu_kiln::Vmem<2, Float>,
) {
    let wide = x.load().broadcast_to([8, 256]); // refused here
    out.store(wide);
}

#[test]
fn a_refused_operation_reports_its_line_in_the_body() {
    let line = include_str!("kernel_attr.rs")
        .lines()
        .position(|l| l.ends_with("// refused here"))
        .map(|i| i as u32 + 1);
    match refused() {
        Err(KilnError::Op { location, .. }) => {
            assert_eq!(Some(location.line()), line);
            assert!(location.file().ends_with("kernel_attr.rs"));
        }
        other => {
            panic!("expected a refused operation, got {:?}", other.map(|k| k.name().to_owned()))
        }
    }
}

fn refuse_if(refuse: bool) -> std::result::Result<(), KilnError> {
    match refuse {
        true => Err(tpu_kernel::KernelError::Operand("refused by the body".into()).into()),
        false => Ok(()),
    }
}

/// `?` in a body without a return type; operands named like the expansion's own values.
#[tpu_kiln::kernel]
fn question_mark(
    #[vmem(FloatDType::F32, [8, 128])] kernel: &tpu_kiln::Vmem<2, Float>,
    #[vmem(FloatDType::F32, [8, 128])] args: &mut tpu_kiln::Vmem<2, Float>,
    refuse: bool,
) {
    refuse_if(refuse)?;
    args.store(kernel.load());
}

/// A body that gives its result itself.
#[tpu_kiln::kernel]
fn explicit_result(
    #[vmem(FloatDType::F32, [8, 128])] x: &tpu_kiln::Vmem<2, Float>,
    #[vmem(FloatDType::F32, [8, 128])] out: &mut tpu_kiln::Vmem<2, Float>,
    refuse: bool,
) -> std::result::Result<(), KilnError> {
    out.store(x.load());
    refuse_if(refuse)
}

#[test]
fn a_body_can_fail_with_its_own_error() -> Result {
    assert_eq!(question_mark(false)?.name(), "question_mark");
    assert_eq!(explicit_result(false)?.name(), "explicit_result");
    for result in [question_mark(true), explicit_result(true)] {
        match result {
            Err(KilnError::Kernel(error)) => assert!(error.to_string().contains("refused by")),
            other => {
                panic!("expected the body's error, got {:?}", other.map(|k| k.name().to_owned()))
            }
        }
    }
    Ok(())
}
