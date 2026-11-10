//! M0 of the typed frontend: two kernels of `tpu-transformer-kernels` rewritten with
//! typed tiles produce the same Mosaic, byte for byte, as the originals.

use tpu_kernel::{DType, DimensionSemantics, Grid, Ix, Kernel, KernelDef, OperandSpec};
use tpu_kiln::{Float, FloatDType, Int, KilnError, Kx, Tile, Vmem, build};
use tpu_transformer_kernels::{Numerics, linear_int4, rmsnorm};
use tpu_types::spec;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

fn mosaic(kernel: &Kernel) -> Result<String> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

fn float_dtype(numerics: Numerics) -> Result<FloatDType> {
    FloatDType::new(numerics.dtype()).ok_or_else(|| "not a float dtype".into())
}

/// `x / sqrt(mean(x^2) + eps) * scale` on an `f32` tile of `[rows, width]`, `scale`
/// being `f32[1, width]`.
fn normalize<'c>(x: Tile<'c, 2, Float>, scale: Tile<'c, 2, Float>, eps: f32) -> Tile<'c, 2, Float> {
    let dims = x.dims();
    let sum = (x * x).sum(1);
    let mean = sum / dims[1] as f32;
    let inv_rms = (mean + eps).rsqrt().broadcast_to(dims);
    let scale = scale.broadcast_to(dims);
    x * inv_rms * scale
}

fn rmsnorm_typed(rows: i64, width: i64, eps: f32, numerics: Numerics) -> Result<Kernel> {
    let dtype = float_dtype(numerics)?;
    let def = Kernel::builder("rmsnorm")
        .input(OperandSpec::vmem(numerics.spec([rows, width])))
        .input(OperandSpec::vmem(spec::f32([1, width])))
        .output(OperandSpec::vmem(numerics.spec([rows, width])));
    Ok(build(def, |k, args| {
        let x = k.input::<2, Float>(args, 0)?.load().cast(FloatDType::F32);
        let scale = k.input::<2, Float>(args, 1)?.load();
        let y = normalize(x, scale, eps).cast(dtype);
        k.output::<2, Float>(args, 0)?.store(y);
        Ok(())
    })?)
}

#[test]
fn rmsnorm_is_byte_identical() -> Result {
    for numerics in [Numerics::F32, Numerics::Bf16] {
        let old = rmsnorm(16, 2048, 1e-6, numerics)?;
        let new = rmsnorm_typed(16, 2048, 1e-6, numerics)?;
        let text = mosaic(&old)?;
        assert!(text.contains("math.rsqrt"), "the reference should hold the norm");
        assert_eq!(mosaic(&new)?, text, "{numerics:?}");
    }
    Ok(())
}

/// `part @ (weights * scales)` for one window of int4 `weights`.
fn scaled_product<'c>(
    part: Tile<'c, 2, Float>,
    weights: Tile<'c, 2, Float>,
    scales: Tile<'c, 2, Float>,
    group: i64,
    k: Kx<'c>,
) -> Tile<'c, 2, Float> {
    let [rows, width] = [part.dims()[0], weights.dims()[1]];
    let groups = scales.dims()[0];
    if groups == 1 {
        let weights = weights.cast(FloatDType::BF16);
        let product = part.dot(weights);
        let scales = scales.broadcast_to([rows, width]);
        return product * scales;
    }
    let spread: Vec<_> = (0..groups)
        .map(|g| scales.slice([g, 0], [1, width]).broadcast_to([group, width]))
        .collect();
    let spread = k.concat(&spread, 0);
    part.dot((weights * spread).cast(FloatDType::BF16))
}

fn project_int4<'c>(
    k: Kx<'c>,
    x: Tile<'c, 2, Float>,
    packed: &Vmem<'c, 2, Int>,
    scales: &Vmem<'c, 2, Float>,
    group: i64,
) -> Tile<'c, 2, Float> {
    const PER_WORD: i64 = 8;
    let x = x.cast(FloatDType::BF16);
    let [rows, width] = x.dims();
    let slice = width / PER_WORD;
    let window = group.max(128);
    let groups = window / group;
    let mut acc: Option<Tile<'c, 2, Float>> = None;
    for t in 0..slice / window {
        let words = packed.load_at([Ix::ds((t * window) as i32, window), Ix::All]);
        for j in 0..PER_WORD {
            let up = words.splat((28 - 4 * j) as f64);
            let down = words.splat(28.0);
            let weights = ((words << up) >> down).cast(FloatDType::F32);
            let first = j * slice + t * window;
            let window_scales = scales
                .load_at([Ix::ds((first / group) as i32, groups), Ix::All])
                .cast(FloatDType::F32);
            let part = x.slice([0, first], [rows, window]);
            let product = scaled_product(part, weights, window_scales, group, k);
            acc = Some(match acc {
                Some(acc) => acc + product,
                None => product,
            });
        }
    }
    acc.unwrap_or(x)
}

fn linear_int4_typed(
    reference: &Kernel,
    rows: i64,
    n: i64,
    group: i64,
    residual: bool,
    numerics: Numerics,
) -> Result<Kernel> {
    let dtype = float_dtype(numerics)?;
    // The operand declarations are the original's: M0 compares bodies.
    let bn = reference.outputs()[0].visible_dims()[1];
    let mut def: KernelDef =
        Kernel::builder(if residual { "linear_int4_residual" } else { "linear_int4" })
            .grid(Grid::new([n / bn]).semantics([DimensionSemantics::Parallel]));
    for input in reference.inputs() {
        def = def.input(input.clone());
    }
    for output in reference.outputs() {
        def = def.output(output.clone());
    }
    let _ = rows;
    Ok(build(def, |k, args| {
        let x = k.input::<2, Float>(args, 0)?.load();
        let packed = k.input::<2, Int>(args, 1)?;
        let scales = k.input::<2, Float>(args, 2)?;
        let mut y = project_int4(k, x, &packed, &scales, group);
        if residual {
            y += k.input::<2, Float>(args, 3)?.load().cast(FloatDType::F32);
        }
        k.output::<2, Float>(args, 0)?.store(y.cast(dtype));
        Ok(())
    })?)
}

#[test]
fn linear_int4_is_byte_identical() -> Result {
    // Qwen3.5-2B shapes: the gate/up projection (2048 -> 6144) and the down projection.
    for (k, n, group, scales) in [(2048, 6144, 32, DType::F32), (6144, 2048, 128, DType::BF16)] {
        for residual in [false, true] {
            for numerics in [Numerics::F32, Numerics::Bf16] {
                let old = linear_int4(16, k, n, (group, scales), residual, numerics)?;
                let new = linear_int4_typed(&old, 16, n, group, residual, numerics)?;
                let text = mosaic(&old)?;
                assert!(text.contains("tpu.matmul"), "the reference should hold the products");
                assert_eq!(
                    mosaic(&new)?,
                    text,
                    "k {k} n {n} group {group} residual {residual} {numerics:?}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn a_refused_operation_reports_its_line() -> Result {
    let def = Kernel::builder("bad")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::vmem(spec::f32([16, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])));
    let line = std::cell::Cell::new(0);
    let error = build(def, |k, args| {
        let x = k.input::<2, Float>(args, 0)?.load();
        let y = k.input::<2, Float>(args, 1)?.load();
        let sum = x + y; // refused: the shapes differ
        line.set(line!() - 1);
        let after = sum * 2.0; // poisoned, records nothing
        k.output::<2, Float>(args, 0)?.store(after);
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    let KilnError::Op { location, .. } = &error else { return Err(format!("{error}").into()) };
    assert!(location.file().ends_with("prototype.rs"), "{location}");
    assert_eq!(location.line(), line.get(), "{error}");
    Ok(())
}

#[test]
fn an_operand_of_another_kind_is_refused_when_declared() -> Result {
    let def = Kernel::builder("bad")
        .input(OperandSpec::vmem(spec::s32([8, 128])))
        .output(OperandSpec::vmem(spec::s32([8, 128])));
    let error = build(def, |k, args| {
        k.input::<2, Float>(args, 0)?;
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    assert!(matches!(error, KilnError::Declared { index: 0, .. }), "{error}");
    Ok(())
}

#[test]
fn a_tile_used_inside_a_raw_region_is_reported_not_dropped() -> Result {
    let def = Kernel::builder("reentrant")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])));
    let error = build(def, |k, args| {
        let x = k.input::<2, Float>(args, 0)?.load();
        k.raw(|_| {
            let _ = x.exp(); // the builder is busy: this used to record nothing, silently
            Ok(())
        });
        k.output::<2, Float>(args, 0)?.store(x);
        Ok(())
    })
    .err()
    .ok_or("the kernel should not build")?;
    assert!(matches!(error, KilnError::Reentrant { .. }), "{error}");
    Ok(())
}
