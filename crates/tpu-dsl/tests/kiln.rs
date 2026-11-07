//! Real typed handles, ordinary Rust semantics and construction-time guards.
use tpu_dsl::kiln::{self, Bf16, Float, KernelError, Tile};

fn affine<'k, T: Float, const R: usize, const C: usize>(
    x: Tile<'k, T, R, C>,
    gain: f32,
) -> Tile<'k, T, R, C> {
    let mut y = x;
    y *= gain;
    y += 1.0;
    y
}

#[test]
fn ordinary_functions_generics_assignments_and_host_loops_record_ir()
-> Result<(), Box<dyn std::error::Error>> {
    let kernel = kiln::build("functions", |s| {
        let input = s.input::<f32, 16, 128>()?;
        let mut output = s.output::<f32, 16, 128>()?;
        let x = input.load();
        let (mut a, mut b) = (x, x + 1.0);
        (a, b) = (b, a);
        let mut y = a + b;
        for gain in [2.0, 3.0] {
            y = affine(y, gain);
        }
        output.store(y)?;
        Ok(())
    })?;
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    assert_eq!(ir.matches("arith.mulf").count(), 2);
    assert_eq!(ir.matches("arith.addf").count(), 4);
    assert!(!ir.contains("scf.for"));
    Ok(())
}

#[test]
fn conversions_and_all_integer_assignments_are_real_rust_traits()
-> Result<(), Box<dyn std::error::Error>> {
    let kernel = kiln::build("convert", |s| {
        let input = s.input::<Bf16, 16, 128>()?;
        let mut out = s.output::<i32, 16, 128>()?;
        let wide: Tile<'_, f32, 16, 128> = input.load().into();
        let narrow = wide.cast::<i8>();
        let mut x: Tile<'_, i32, 16, 128> = narrow.into();
        x += 10;
        x -= 1;
        x *= 2;
        x /= 3;
        x %= 7;
        x &= 31;
        x |= 3;
        x ^= 1;
        x <<= 1;
        x >>= 1;
        let old = x;
        x = old + 1;
        out.store(x)?;
        Ok(())
    })?;
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    for op in [
        "arith.extf",
        "arith.fptosi",
        "arith.extsi",
        "arith.remsi",
        "arith.andi",
        "arith.ori",
        "arith.xori",
        "arith.shli",
        "arith.shrsi",
    ] {
        assert!(ir.contains(op), "missing {op}");
    }
    Ok(())
}

#[test]
fn explicit_local_dmas_lower_with_recovered_ownership() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = kiln::build("dma", |s| {
        // Deliberately interleave declarations to test argument/scratch ordering.
        let sem = s.semaphore();
        let mut out = s.hbm_output::<f32, 16, 128>()?;
        let buf = s.vmem::<f32, 16, 128>()?;
        let input = s.hbm_input::<f32, 16, 128>()?;
        let incoming = s.copy_in(&input, buf, sem)?;
        let (mut buf, sem) = incoming.wait()?;
        buf.store(affine(buf.load()?, 2.0))?;
        let outgoing = s.copy_out(buf, &mut out, sem)?;
        let (_buf, _sem) = outgoing.wait()?;
        Ok(())
    })?;
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    assert_eq!(ir.matches("tpu.enqueue_dma").count(), 2);
    assert_eq!(ir.matches("tpu.wait_dma2").count(), 2);
    Ok(())
}

#[test]
#[allow(clippy::forget_non_drop)] // Exercise both discard paths; neither may complete an IR DMA.
fn forgotten_or_dropped_dma_does_not_release_the_graph_protocol() {
    for forget in [false, true] {
        let result = kiln::build("forgotten", |s| {
            let mut out = s.hbm_output::<f32, 16, 128>()?;
            let mut buf = s.vmem::<f32, 16, 128>()?;
            buf.store(s.zeros()?)?;
            let dma = s.copy_out(buf, &mut out, s.semaphore())?;
            if forget {
                std::mem::forget(dma);
            } else {
                drop(dma);
            }
            // Rust can borrow out again. An independent pending set still
            // prevents the missing first wait from reaching the TPU.
            let mut next = s.vmem::<f32, 16, 128>()?;
            next.store(s.zeros()?)?;
            let second = s.copy_out(next, &mut out, s.semaphore())?;
            let _ = second.wait()?;
            Ok(())
        });
        assert!(
            matches!(result,Err(KernelError::Operand(message)) if message.contains("forgotten"))
        );
    }
}

#[test]
fn fresh_scratch_and_unwritten_outputs_are_rejected() {
    let fresh = kiln::build("fresh", |s| {
        let scratch = s.vmem::<f32, 16, 128>()?;
        let mut output = s.output()?;
        output.store(scratch.load()?)?;
        Ok(())
    });
    assert!(matches!(fresh,Err(KernelError::Operand(message)) if message.contains("initialized")));
    let unwritten = kiln::build("unwritten", |s| {
        let _out = s.output::<f32, 16, 128>()?;
        Ok(())
    });
    assert!(matches!(unwritten,Err(KernelError::Operand(message)) if message.contains("output")));
}

#[test]
fn rejected_read_can_be_handled_before_initializing_the_scratch()
-> Result<(), Box<dyn std::error::Error>> {
    kiln::build("recover", |s| {
        let mut scratch = s.vmem::<f32, 16, 128>()?;
        assert!(scratch.load().is_err());
        scratch.store(s.zeros()?)?;
        let mut output = s.output()?;
        output.store(scratch.load()?)?;
        Ok(())
    })?;
    assert!(
        kiln::build("zero", |s| {
            let _ = s.input::<f32, 0, 128>()?;
            Ok(())
        })
        .is_err()
    );
    Ok(())
}

#[test]
fn scalar_initialization_transpose_and_mxu_keep_their_types()
-> Result<(), Box<dyn std::error::Error>> {
    let kernel = kiln::build("mxu", |s| {
        let a = s.input::<Bf16, 128, 128>()?;
        let b = s.input::<Bf16, 128, 128>()?;
        let mut out = s.output::<f32, 128, 128>()?;
        let mut x = kiln::dot(a.load(), b.load());
        let constant = s.full::<f32, 128, 128>(1.0)?;
        x += constant;
        out.store(x.transpose())?;
        Ok(())
    })?;
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    assert!(ir.contains("tpu.matmul"));
    assert!(ir.contains("tpu.transpose"));
    let ints = kiln::build("int8", |s| {
        let a = s.input::<i8, 128, 128>()?;
        let b = s.input::<i8, 128, 128>()?;
        let mut out = s.output::<i32, 128, 128>()?;
        out.store(kiln::dot(a.load(), b.load()))?;
        Ok(())
    })?;
    assert!(tpu_runtime::lower(&ints, Default::default())?.mosaic.contains("vector<128x128xi32>"));
    Ok(())
}

#[test]
fn ordinary_rust_builder_matches_the_existing_backend_byte_for_byte()
-> Result<(), Box<dyn std::error::Error>> {
    let recorded = kiln::build("affine", |s| {
        let input = s.input::<f32, 16, 128>()?;
        let mut output = s.output()?;
        output.store(affine(input.load(), 2.0))?;
        Ok(())
    })?;
    let spec = tpu_types::spec::f32([16, 128]);
    let direct = tpu_kernel::Kernel::builder("affine")
        .checked_memory()
        .input(tpu_kernel::OperandSpec::vmem(spec.clone()))
        .output(tpu_kernel::OperandSpec::vmem(spec))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let two = k.splat(2.0, x)?;
            let scaled = k.mul(x, two)?;
            let one = k.splat(1.0, scaled)?;
            let y = k.add(scaled, one)?;
            k.store(&args.output(0)?, y)
        })?;
    assert_eq!(
        tpu_runtime::lower(&recorded, Default::default())?.mosaic,
        tpu_runtime::lower(&direct, Default::default())?.mosaic
    );
    Ok(())
}
