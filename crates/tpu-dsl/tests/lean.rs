//! Actual Lean integration; explicitly run with --ignored when Lean is installed.
use tpu_dsl::validation::{CheckError, LeanChecker};
use tpu_runtime::PreparedKernel;

#[tpu_dsl::kernel]
fn square(x: Input<16, 128>, out: Output<16, 128>) {
    let value = load(x);
    store(out, value * value);
}

const SOURCE: &str = r#"
#[kernel]
fn square(x: Input<16,128>, out: Output<16,128>) {
    let value = load(x);
    store(out, value * value);
}
"#;

#[test]
#[ignore = "requires the pinned Lean 4.35.0 executable"]
fn real_lean_seals_matching_artifact_and_rejects_mutations()
-> Result<(), Box<dyn std::error::Error>> {
    let checker = LeanChecker::new(std::env::var_os("LEAN_BIN").unwrap_or_else(|| "lean".into()));
    let prepared = PreparedKernel::new(&square()?, Default::default())?;
    let mosaic = prepared.lowered().mosaic.clone();
    let accepted = prepared.validate(|actual| checker.verify(SOURCE, "square", actual))?;
    assert_eq!(accepted.lowered().mosaic, mosaic);
    for wrong in [
        mosaic.replace("arith.mulf", "arith.addf"),
        mosaic.replace("fastmath<none>", "fastmath<fast>"),
    ] {
        let rejected = checker.verify(SOURCE, "square", &wrong);
        match rejected {
            Err(CheckError::Rejected { stage: "certificate", diagnostic }) => {
                assert!(diagnostic.contains("Tactic `decide` proved that the proposition"));
                assert!(diagnostic.contains("is false"));
            }
            _ => panic!("expected semantic rejection, got {rejected:?}"),
        }
    }
    // Reusing a verified core must not reuse an artifact's acceptance or a
    // previous rejection. Every fresh certificate is checked by Lean again.
    checker.verify(SOURCE, "square", &mosaic)?;
    Ok(())
}
