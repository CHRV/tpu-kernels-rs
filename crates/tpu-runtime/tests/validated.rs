//! Validation rejects artifacts or seals the exact prepared text, without a TPU.
use tpu_kernel::{Kernel, OperandSpec};
use tpu_runtime::PreparedKernel;
use tpu_types::spec;

fn square() -> Result<Kernel, tpu_kernel::KernelError> {
    Kernel::builder("square")
        .input(OperandSpec::vmem(spec::f32([16, 128])))
        .output(OperandSpec::vmem(spec::f32([16, 128])))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let y = k.mul(x, x)?;
            k.store(&args.output(0)?, y)
        })
}

#[test]
fn rejection_is_propagated_without_a_compilable_token() -> Result<(), Box<dyn std::error::Error>> {
    let prepared = PreparedKernel::new(&square()?, Default::default())?;
    let result = prepared.validate(|mosaic| {
        assert!(mosaic.contains("arith.mulf"));
        Err("proof rejected")
    });
    assert!(matches!(result, Err("proof rejected")));
    Ok(())
}

#[test]
fn validation_preserves_both_text_allocations() -> Result<(), Box<dyn std::error::Error>> {
    let prepared = PreparedKernel::new(&square()?, Default::default())?;
    let mosaic = prepared.lowered().mosaic.clone();
    let wrapper = prepared.lowered().stablehlo.clone();
    let mosaic_ptr = prepared.lowered().mosaic.as_ptr();
    let wrapper_ptr = prepared.lowered().stablehlo.as_ptr();
    let accepted = prepared.validate(|actual| {
        assert_eq!(actual, mosaic);
        assert_eq!(actual.as_ptr(), mosaic_ptr);
        Ok::<_, std::io::Error>(())
    })?;
    assert_eq!(accepted.lowered().mosaic.as_ptr(), mosaic_ptr);
    assert_eq!(accepted.lowered().stablehlo.as_ptr(), wrapper_ptr);
    assert_eq!(accepted.lowered().mosaic, mosaic);
    assert_eq!(accepted.lowered().stablehlo, wrapper);
    Ok(())
}

#[test]
fn alias_metadata_cannot_bypass_immutable_input_assumptions()
-> Result<(), Box<dyn std::error::Error>> {
    let aliased = Kernel::builder("aliased")
        .input(OperandSpec::vmem(spec::f32([16, 128])))
        .output(OperandSpec::vmem(spec::f32([16, 128])))
        .alias(0, 0)
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            k.store(&args.output(0)?, x)
        })?;
    assert!(matches!(
        PreparedKernel::new(&aliased, Default::default()),
        Err(tpu_runtime::Error::Arguments(message)) if message.contains("aliases")
    ));
    Ok(())
}
