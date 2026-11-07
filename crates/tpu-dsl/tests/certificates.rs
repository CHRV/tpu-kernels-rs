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
    assert!(certificate.contains("artifact_validation_sound"));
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
