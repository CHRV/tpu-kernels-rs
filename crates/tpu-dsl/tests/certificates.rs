//! Certificate extraction is exercised on the compiler's actual text output.
use tpu_dsl::kernel;
use tpu_dsl::validation::generate_certificate;

const SOURCE: &str = r#"
#[kernel]
fn square(x: Input<16,128>, out: Output<16,128>) {
    let value = load(x);
    store(out, value * value);
}
"#;
#[kernel]
fn square(x: Input<16, 128>, out: Output<16, 128>) {
    let value = load(x);
    store(out, value * value);
}
#[allow(clippy::unwrap_used)] // Test setup: a failed build must fail the test.
fn emitted() -> String {
    tpu_runtime::lower(&square().unwrap(), Default::default()).unwrap().mosaic
}

#[test]
fn certificate_contains_source_target_and_actual_bytes() {
    let ir = emitted();
    let certificate = generate_certificate(SOURCE, "square", &ir).unwrap();
    assert!(certificate.contains("def originalRust"));
    assert!(certificate.contains("[(0, (.binary .mul (.input 0) (.input 0)))]"));
    assert!(certificate.contains("[.load 0, .binary .mul 0 0, .store 0 1]"));
    for line in ir.split_inclusive('\n') {
        assert!(certificate.contains(&serde_json::to_string(line).unwrap()));
    }
    assert!(certificate.contains("function_artifact_sound"));
}

#[test]
fn incorrect_arithmetic_is_not_hidden_by_source_extraction() {
    let ir = emitted().replace("arith.mulf", "arith.addf");
    let certificate = generate_certificate(SOURCE, "square", &ir).unwrap();
    // Actual rejection is checked by Lean in formal/check-compiler.sh.
    assert!(certificate.contains("[(0, (.binary .mul (.input 0) (.input 0)))]"));
    assert!(certificate.contains("[.load 0, .binary .add 0 0, .store 0 1]"));
}

#[test]
fn unsupported_operations_and_invalid_registers_fail_closed() {
    assert!(
        generate_certificate(SOURCE, "square", &emitted().replace("arith.mulf", "tpu.matmul"))
            .is_err()
    );
    assert!(
        generate_certificate(
            SOURCE,
            "square",
            &emitted().replace("mulf\"(%1, %1)", "mulf\"(%1, %99)")
        )
        .is_err()
    );
    let cpu = SOURCE.replace("value * value", "arbitrary_cpu_function()");
    assert!(generate_certificate(&cpu, "square", &emitted()).is_err());
    let dot = SOURCE.replace("value * value", "dot(value, value)");
    assert!(generate_certificate(&dot, "square", &emitted()).is_err());
}

#[tpu_dsl::module]
mod helpers {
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
const HELPERS: &str = r#"
#[tpu_dsl::module]
mod helpers {
    fn twice(x: Tile<16,128>) -> Tile<16,128> { x + x }
    fn square_twice(x: Tile<16,128>) -> Tile<16,128> {
        let y = twice(x);
        y * y
    }
    #[entry]
    pub fn apply(x: Input<16,128>, out: Output<16,128>) {
        store(out, square_twice(load(x)));
    }
}
"#;

#[test]
fn function_calls_remain_explicit_in_the_lean_source_model()
-> Result<(), Box<dyn std::error::Error>> {
    let ir = tpu_runtime::lower(&helpers::apply()?, Default::default())?.mosaic;
    let certificate = generate_certificate(HELPERS, "helpers::apply", &ir)?;
    assert!(certificate.contains("def functions : List Function := [⟨1,"));
    assert!(certificate.contains("(.call 0 [("));
    assert!(certificate.contains("def source : Trace SourceExpr := [(0, (.call 1"));
    assert!(certificate.contains("validateFunctions signature 128"));
    assert!(certificate.contains("function_artifact_sound"));
    Ok(())
}

#[test]
fn helper_source_signature_errors_are_rejected() -> Result<(), Box<dyn std::error::Error>> {
    let ir = tpu_runtime::lower(&helpers::apply()?, Default::default())?.mosaic;
    let wrong = HELPERS.replace("square_twice(load(x))", "square_twice(load(x), load(x))");
    assert!(generate_certificate(&wrong, "helpers::apply", &ir).is_err());
    let wrong = HELPERS.replace("-> Tile<16,128>", "-> Tile<32,128>");
    assert!(generate_certificate(&wrong, "helpers::apply", &ir).is_err());
    assert!(generate_certificate(HELPERS, "helpers::missing", &ir).is_err());
    Ok(())
}
