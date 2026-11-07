//! Emit a candidate Lean proof tied to a real source file and Mosaic artifact.
use std::error::Error;
use std::path::PathBuf;

use tpu_dsl::kernel;
use tpu_dsl::validation::generate_certificate;

#[kernel]
fn certified_square(x: Input<16, 128>, out: Output<16, 128>) {
    let x0 = load(x);
    store(out, x0 * x0);
}

#[kernel]
fn certified_arithmetic(a: Input<16, 128>, out: Output<16, 128>, b: Input<16, 128>) {
    let x = load(a);
    let y = load(b);
    store(out, (x + y) * (x - y) / y);
}

#[tpu_dsl::module]
mod functions {
    fn difference(x: Tile<16, 128>, y: Tile<16, 128>) -> Tile<16, 128> {
        x - y
    }
    fn multiply_difference(x: Tile<16, 128>, y: Tile<16, 128>) -> Tile<16, 128> {
        let d = difference(x, y);
        d * x
    }
    #[entry]
    pub fn apply_helpers(a: Input<16, 128>, b: Input<16, 128>, out: Output<16, 128>) {
        store(out, multiply_difference(load(a), load(b)));
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let directory = PathBuf::from(args.next().ok_or("usage: certify OUTPUT_DIR")?);
    if args.next().is_some() {
        return Err("usage: certify OUTPUT_DIR".into());
    }
    std::fs::create_dir_all(&directory)?;
    let source = include_str!("certify.rs");
    let programs = [
        ("certified_square", "certified_square", certified_square()?),
        ("certified_arithmetic", "certified_arithmetic", certified_arithmetic()?),
        ("certified_helpers", "functions::apply_helpers", functions::apply_helpers()?),
    ];
    for (name, entry, kernel) in programs {
        let mosaic = tpu_runtime::lower(&kernel, Default::default())?.mosaic;
        std::fs::write(directory.join(format!("{name}.mlir")), &mosaic)?;
        std::fs::write(
            directory.join(format!("{name}.lean")),
            generate_certificate(source, entry, &mosaic)?,
        )?;
        if name == "certified_square" {
            // Well-typed, in-bounds but WRONG arithmetic: the proof must fail.
            let wrong = mosaic.replace("arith.mulf", "arith.addf");
            std::fs::write(
                directory.join("wrong_operator.lean"),
                generate_certificate(source, entry, &wrong)?,
            )?;
            // Dataflow unchanged, but unsafe target attributes: exact binding fails.
            let wrong = mosaic.replace("fastmath<none>", "fastmath<fast>");
            std::fs::write(
                directory.join("wrong_attributes.lean"),
                generate_certificate(source, entry, &wrong)?,
            )?;
        }
        if name == "certified_helpers" {
            let wrong = mosaic.replace("arith.mulf", "arith.addf");
            std::fs::write(
                directory.join("wrong_helper_return.lean"),
                generate_certificate(source, entry, &wrong)?,
            )?;
            let wrong = mosaic.replace("subf\"(%1, %2)", "subf\"(%2, %1)");
            if wrong == mosaic {
                return Err("helper mutation did not alter its operands".into());
            }
            std::fs::write(
                directory.join("wrong_helper_arguments.lean"),
                generate_certificate(source, entry, &wrong)?,
            )?;
        }
    }
    println!("Candidate certificates written to {}; check them with Lean", directory.display());
    Ok(())
}
