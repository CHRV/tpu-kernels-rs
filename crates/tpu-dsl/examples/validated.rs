//! Lean-check a prepared artifact, then compile those exact texts through PJRT.
use std::error::Error;

use tpu_dsl::validation::LeanChecker;
use tpu_runtime::{PreparedKernel, Runtime};
use tpu_types::HostArray;

#[tpu_dsl::module]
mod ops {
    fn difference(x: Tile<16, 128>, y: Tile<16, 128>) -> Tile<16, 128> {
        x - y
    }
    fn product(x: Tile<16, 128>, y: Tile<16, 128>) -> Tile<16, 128> {
        let d = difference(x, y);
        d * x
    }
    #[entry]
    pub fn apply(a: Input<16, 128>, b: Input<16, 128>, out: Output<16, 128>) {
        store(out, product(load(a), load(b)));
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a != "--check-only") {
        return Err("usage: validated [--check-only]".into());
    }
    let checker = LeanChecker::new(std::env::var_os("LEAN_BIN").unwrap_or_else(|| "lean".into()));
    let prepared = PreparedKernel::new(&ops::apply()?, Default::default())?;
    let validated = prepared
        .validate(|mosaic| checker.verify(include_str!("validated.rs"), "ops::apply", mosaic))?;
    println!("Lean accepted the actual Mosaic and its source-call semantics.");
    if args.iter().any(|a| a == "--check-only") {
        return Ok(());
    }
    // Initialize the device only after the proof succeeded. This consumes the
    // sealed artifact without a second lowering or certificate regeneration.
    let runtime = Runtime::from_env()?;
    let compiled = runtime.compile_validated(validated)?;
    let a: Vec<f32> = (0..2048).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
    let b: Vec<f32> = (0..2048).map(|i| ((i * 3) % 9) as f32 - 4.0).collect();
    let expected: Vec<_> = a.iter().zip(&b).map(|(x, y)| (x - y) * x).collect();
    let outputs =
        compiled.run(&[HostArray::f32([16, 128], &a)?, HostArray::f32([16, 128], &b)?])?;
    let actual = outputs[0].to_f32()?;
    if actual != expected {
        return Err("TPU result differs from the exact integer-valued f32 reference".into());
    }
    println!("Validated artifact executed correctly on TPU.");
    Ok(())
}
