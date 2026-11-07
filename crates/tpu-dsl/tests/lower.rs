//! Integration checks for syntax lowering.
use tpu_dsl::kernel;

#[kernel]
fn arithmetic(k: Input<16, 128>, out: Output<16, 128>, args: Input<16, 128>) {
    let __tpu_builder = load(k);
    let copy = __tpu_builder;
    store(out, -(copy + load(args)) * (copy - load(k)) / copy);
}

#[kernel]
fn matmul(a: Input<128, 128>, b: Input<128, 128>, out: Output<128, 128>) {
    store(out, dot(load(a), load(b)));
}

#[kernel]
fn interleaved(a: Input<16, 128>, out: Output<16, 256>, b: Input<128, 256>) {
    store(out, dot(load(a), load(b)));
}

#[kernel]
fn mismatch(a: Input<16, 128>, b: Input<32, 128>, out: Output<16, 128>) {
    store(out, load(a) + load(b));
}

#[test]
fn emits_real_arithmetic_and_ordered_operands() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = arithmetic()?;
    assert_eq!(kernel.inputs().len(), 2);
    assert_eq!(kernel.outputs().len(), 1);
    let ir = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
    for op in ["arith.addf", "arith.subf", "arith.mulf", "arith.divf"] {
        assert!(ir.contains(op), "missing {op}");
    }
    Ok(())
}

#[test]
fn dot_and_backend_errors() -> Result<(), Box<dyn std::error::Error>> {
    let ir = tpu_runtime::lower(&matmul()?, Default::default())?.mosaic;
    assert!(ir.contains("tpu.matmul"));
    let kernel = interleaved()?;
    assert_eq!(kernel.inputs()[0].array.dims, [16, 128]);
    assert_eq!(kernel.inputs()[1].array.dims, [128, 256]);
    assert_eq!(kernel.outputs()[0].array.dims, [16, 256]);
    assert!(mismatch().is_err());
    Ok(())
}
