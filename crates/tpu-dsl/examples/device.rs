//! Emit a kernel with nested device helpers without a TPU.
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
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let lowered = tpu_runtime::lower(&ops::apply()?, Default::default())?;
    print!("{}", lowered.mosaic);
    Ok(())
}
