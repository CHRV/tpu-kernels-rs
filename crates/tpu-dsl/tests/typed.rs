//! Rust types, generics and explicit HBM/VMEM lowering.
use tpu_dsl::device::Bf16;
use tpu_types::DType;

#[tpu_dsl::module]
mod native {
    use tpu_dsl::device::*;

    fn twice<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T, R, C>) -> Tile<T, R, C> {
        x + x
    }
    fn four<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T, R, C>) -> Tile<T, R, C> {
        let mut sum = x;
        for _ in 0..3 {
            sum += x;
        }
        sum
    }
    fn roundtrip<U: Float, const R: usize, const C: usize>(x: Tile<U, R, C>) -> Tile<U, R, C> {
        let y = x.cast::<f32>();
        y.cast::<U>()
    }
    fn to_other<A: Float, B: Float, const R: usize, const C: usize>(
        x: Tile<A, R, C>,
        y: Tile<B, R, C>,
    ) -> Tile<B, R, C> {
        x.cast::<B>() + y
    }
    #[entry]
    pub fn add<T: Arithmetic, const R: usize, const C: usize>(
        x: &Vmem<T, R, C>,
        out: &mut Vmem<T, R, C>,
        y: &Vmem<T, R, C>,
    ) {
        store(out, twice(load(x) + load(y)));
    }
    #[entry]
    pub fn rounding<T: Float, const R: usize, const C: usize>(
        x: &Vmem<T, R, C>,
        out: &mut Vmem<T, R, C>,
    ) {
        store(out, roundtrip(load(x)));
    }
    #[entry]
    pub fn mixed(x: &Vmem<f32, 16, 128>, y: &Vmem<Bf16, 16, 128>, out: &mut Vmem<Bf16, 16, 128>) {
        store(out, to_other(load(x), load(y)));
    }
    #[entry]
    pub fn dma<T: Arithmetic, const R: usize, const C: usize>(
        x: &Hbm<T, R, C>,
        out: &mut Hbm<T, R, C>,
    ) {
        let buf = vmem::<T, R, C>();
        let sem = semaphore();
        let reading = copy_in(x, buf, sem);
        let (mut buf, sem) = wait(reading);
        let x = load(&buf);
        store(&mut buf, twice(x));
        let writing = copy_out(buf, out, sem);
        let (_, _) = wait(writing);
    }
    #[entry]
    pub fn product<const M: usize, const K: usize, const N: usize>(
        a: &Vmem<Bf16, M, K>,
        b: &Vmem<Bf16, K, N>,
        out: &mut Vmem<f32, M, N>,
    ) {
        store(out, dot(load(a), load(b)));
    }
    #[entry]
    pub fn int8_product(
        a: &Vmem<i8, 128, 128>,
        b: &Vmem<i8, 128, 128>,
        out: &mut Vmem<i32, 128, 128>,
    ) {
        store(out, dot(load(a), load(b)));
    }
    #[entry]
    pub fn transpose(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 128, 16>) {
        store(out, load(x).transpose());
    }
    #[entry]
    pub fn looped(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut a = x;
        let mut b = x;
        for _ in 0..4 {
            let old = a;
            a = old + b;
            b += a;
        }
        store(out, four(a + b));
    }
    #[entry]
    pub fn literal_math<T: Float, const R: usize, const C: usize>(
        x: &Vmem<T, R, C>,
        out: &mut Vmem<T, R, C>,
    ) {
        let mut y = 2.0 * load(x) - 3.0;
        y += -1.25;
        y *= 2.0;
        store(out, 10.0 - y);
    }
    #[entry]
    pub fn literal_int(x: &Vmem<i32, 8, 128>, out: &mut Vmem<i32, 8, 128>) {
        let mut y = 2 * load(x);
        y += -3;
        store(out, 10 - y);
    }
}

#[test]
fn concrete_shapes_and_element_types_specialize_the_same_rust_function()
-> Result<(), Box<dyn std::error::Error>> {
    let a = native::add::<f32, 16, 128>()?;
    let b = native::add::<i32, 8, 128>()?;
    assert_eq!(a.inputs()[0].array.dtype, DType::F32);
    assert_eq!(b.inputs()[0].array.dtype, DType::S32);
    assert_eq!(b.inputs()[0].array.dims, [8, 128]);
    let ir = tpu_runtime::lower(&a, Default::default())?.mosaic;
    assert_eq!(ir.matches("arith.addf").count(), 2);
    assert!(tpu_runtime::lower(&b, Default::default())?.mosaic.contains("arith.addi"));
    assert!(native::add::<f32, 0, 128>().is_err());
    assert!(native::add::<f32, { usize::MAX }, 128>().is_err());
    Ok(())
}

#[test]
fn tpu_dmas_are_explicit_and_waited_with_owned_resources() -> Result<(), Box<dyn std::error::Error>>
{
    let kernel = native::dma::<f32, 16, 128>()?;
    assert!(matches!(kernel.inputs()[0].placement, tpu_kernel::Placement::Hbm));
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    assert_eq!(ir.matches("tpu.enqueue_dma").count(), 2);
    assert_eq!(ir.matches("tpu.wait_dma2").count(), 2);
    assert!(ir.contains("memory_space<vmem>"));
    assert!(ir.contains("arith.addf"));
    Ok(())
}

#[test]
fn mxu_result_element_and_helper_casts_match_backend_types()
-> Result<(), Box<dyn std::error::Error>> {
    let bf16 = tpu_runtime::lower(&native::product::<128, 128, 128>()?, Default::default())?.mosaic;
    assert!(bf16.contains("tpu.matmul"));
    assert!(bf16.contains("vector<128x128xbf16>"));
    assert!(bf16.contains("vector<128x128xf32>"));
    let i8 = tpu_runtime::lower(&native::int8_product()?, Default::default())?.mosaic;
    assert!(i8.contains("vector<128x128xi32>"));
    let cast =
        tpu_runtime::lower(&native::rounding::<Bf16, 16, 128>()?, Default::default())?.mosaic;
    assert!(cast.contains("arith.extf"));
    assert!(cast.contains("arith.truncf"));
    let mixed = tpu_runtime::lower(&native::mixed()?, Default::default())?.mosaic;
    assert!(mixed.contains("arith.truncf"));
    assert!(mixed.contains("arith.addf"));
    let transpose = tpu_runtime::lower(&native::transpose()?, Default::default())?.mosaic;
    assert!(transpose.contains("tpu.transpose"));
    Ok(())
}

#[test]
fn original_typed_source_is_kept_separate_from_lowered_builder_code() {
    let module = syn::parse_str::<syn::ItemMod>(native::__TPU_SOURCE).unwrap();
    assert!(module.content.is_some_and(|(_, items)| {
        items.iter().any(|item| matches!(item, syn::Item::Fn(f) if f.sig.ident == "roundtrip"))
    }));
    assert!(native::__TPU_SOURCE.contains("copy_in"));
    assert!(!native::__TPU_SOURCE.contains("checked_memory"));
}

#[test]
fn rust_for_loops_lower_to_scf_with_ordered_tile_carries() -> Result<(), Box<dyn std::error::Error>>
{
    let ir = tpu_runtime::lower(&native::looped()?, Default::default())?.mosaic;
    assert_eq!(ir.matches("scf.for").count(), 2);
    // The two loop bodies are emitted once each, rather than unrolled on CPU.
    assert_eq!(ir.matches("arith.addf").count(), 4);
    assert!(ir.contains("scf.yield"));
    Ok(())
}

#[test]
fn kiln_style_literals_and_compound_assignments_preserve_operand_order()
-> Result<(), Box<dyn std::error::Error>> {
    for kernel in
        [native::literal_math::<f32, 16, 128>()?, native::literal_math::<Bf16, 16, 128>()?]
    {
        let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
        assert_eq!(ir.matches("arith.mulf").count(), 2);
        assert_eq!(ir.matches("arith.subf").count(), 2);
        assert!(ir.contains("-1.25") || ir.contains("-1.250"));
        for x in [-2.0, 0.0, 1.0, 3.0] {
            assert_eq!(evaluate_uniform_arithmetic(&ir, x)?, 10.0 - ((2.0 * x - 3.0) - 1.25) * 2.0);
        }
    }
    let ir = tpu_runtime::lower(&native::literal_int()?, Default::default())?.mosaic;
    assert!(ir.contains("arith.muli"));
    assert!(ir.contains("arith.subi"));
    for x in [-2.0, 0.0, 3.0] {
        assert_eq!(evaluate_uniform_arithmetic(&ir, x)?, 10.0 - (2.0 * x - 3.0));
    }
    Ok(())
}

// Independent evaluation of this test's emitted straight-line splat/load/ALU
// IR on a uniform tile. Chosen values are exactly representable in bf16/f32
// and i32; this catches swapped subtraction operands and lost literal signs.
fn evaluate_uniform_arithmetic(ir: &str, input: f64) -> Result<f64, Box<dyn std::error::Error>> {
    let mut values = std::collections::HashMap::<String, f64>::new();
    for line in ir.lines().map(str::trim) {
        if line.starts_with("\"stable_mosaic.tpu.vector_store\"") {
            let args = line.split_once('(').ok_or("missing store operands")?.1;
            return values
                .get(args.split(',').next().ok_or("missing store value")?)
                .copied()
                .ok_or("undefined store value".into());
        }
        let Some((register, operation)) = line.split_once(" = ") else {
            continue;
        };
        if operation.starts_with("\"stable_mosaic.vector.load\"") {
            values.insert(register.into(), input);
            continue;
        }
        if operation.starts_with("\"stable_mosaic.arith.constant\"") {
            if let Some((_, rest)) = operation.split_once("dense<") {
                let number =
                    rest.split_once('>').ok_or("missing constant value")?.0.parse::<f64>()?;
                values.insert(register.into(), number);
            } else if let Some((_, rest)) = operation.split_once("value = ") {
                let number =
                    rest.split_once(':').ok_or("missing constant type")?.0.trim().parse::<f64>()?;
                values.insert(register.into(), number);
            }
            continue;
        }
        if let Some(rest) = operation.strip_prefix("\"stable_mosaic.vector.broadcast\"(") {
            let source = rest.split_once(')').ok_or("missing broadcast operand")?.0;
            let value = *values.get(source).ok_or("undefined broadcast source")?;
            values.insert(register.into(), value);
            continue;
        }
        let Some((name, rest)) =
            operation.strip_prefix("\"stable_mosaic.arith.").and_then(|s| s.split_once('"'))
        else {
            continue;
        };
        let args = rest
            .strip_prefix('(')
            .and_then(|s| s.split_once(')'))
            .ok_or("missing arithmetic operands")?
            .0;
        let operands: Vec<_> = args.split(',').map(str::trim).collect();
        let (a, b) = (
            *values
                .get(operands[0])
                .ok_or_else(|| format!("undefined LHS {} in emitted IR:\n{ir}", operands[0]))?,
            *values.get(operands[1]).ok_or("undefined RHS")?,
        );
        let result = match name {
            "addf" | "addi" => a + b,
            "subf" | "subi" => a - b,
            "mulf" | "muli" => a * b,
            "divf" => a / b,
            _ => return Err("unexpected arithmetic operation".into()),
        };
        values.insert(register.into(), result);
    }
    Err("missing store".into())
}
