//! Device helper frontend and lowering checks.

#[tpu_dsl::module]
mod ops {
    fn twice(x: Tile<16, 128>) -> Tile<16, 128> {
        x + x
    }
    fn square_twice(x: Tile<16, 128>) -> Tile<16, 128> {
        let y = twice(x);
        y * y
    }
    #[entry]
    pub fn apply(x: Input<16, 128>, out: Output<16, 128>) {
        store(out, square_twice(load(x)));
    }
    #[entry]
    pub fn pair(a: Input<16, 128>, b: Input<16, 128>, out: Output<16, 128>) {
        store(out, twice(load(a) + load(b)));
    }
}

#[test]
fn calls_are_statically_inlined_into_real_ir() -> Result<(), Box<dyn std::error::Error>> {
    let kernel = ops::apply()?;
    assert_eq!(kernel.name(), "apply");
    let lowered = tpu_runtime::lower(&kernel, Default::default())?;
    assert_eq!(lowered.mosaic.matches("arith.addf").count(), 1);
    assert_eq!(lowered.mosaic.matches("arith.mulf").count(), 1);
    assert!(!lowered.mosaic.contains("square_twice"));
    let pair = tpu_runtime::lower(&ops::pair()?, Default::default())?;
    assert_eq!(pair.mosaic.matches("arith.addf").count(), 2);
    Ok(())
}
