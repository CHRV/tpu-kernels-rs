//! What needs no TPU: every spec builds, its data fits its kernel, the kernel
//! lowers to Mosaic, and the fault control rejects the wrong results.
#![allow(clippy::unwrap_used)]

use std::collections::HashSet;

use tpu_ops::{Case, Executor, Fault, Result, check, compare, fault_control, specs};
use tpu_types::HostArray;

/// Faults any op shares, which a tiny or constant output may be blind to.
const GENERIC: [&str; 6] =
    ["one value off", "dropped tail", "shifted by one", "scaled", "nan", "missing output"];
/// The generic faults every output must reject.
const ALWAYS_CAUGHT: [&str; 3] = ["one value off", "nan", "missing output"];

#[test]
fn names_are_unique_and_cover_the_phases() {
    let specs = specs();
    let names: HashSet<_> = specs.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names.len(), specs.len(), "duplicate spec names");
    for op in [
        "embed",
        "rmsnorm",
        "linear",
        "swiglu",
        "delta_step",
        "delta_chunk",
        "attention_chunk",
        "argmax",
        "sample",
    ] {
        assert!(names.iter().any(|n| n.starts_with(op)), "no spec for {op}");
    }
}

#[test]
fn every_case_fits_its_kernel() {
    for spec in specs() {
        let case = spec.op.case().unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        let outputs = case.kernel.outputs().len();
        assert_eq!(case.expected.len(), outputs, "{}: outputs", spec.name);
        // Inputs may include scalar-prefetch arrays, which are not operands.
        assert!(!case.inputs.is_empty(), "{}", spec.name);
        for (want, array) in case.expected.iter().zip(case.kernel.outputs()) {
            let elements: i64 = array.array.dims.iter().product();
            assert!(
                want.len() as i64 <= elements,
                "{}: expected longer than the output",
                spec.name
            );
        }
    }
}

#[test]
fn every_kernel_lowers_to_mosaic() {
    for spec in specs() {
        let case = spec.op.case().unwrap();
        let lowered = tpu_runtime::lower(&case.kernel, Default::default())
            .unwrap_or_else(|e| panic!("{}: {e}", spec.name));
        assert!(lowered.mosaic.contains("stable_mosaic"), "{}", spec.name);
    }
}

/// Runs the fault control on the specs whose name starts with `prefix`.
///
/// One test per family of ops, so that cargo runs the slow references (the
/// DeltaNet recurrence in `f64`) side by side.
fn fault_control_rejects(prefix: &str) {
    let mut blind_generic = Vec::new();
    let mut count = 0;
    for spec in specs().into_iter().filter(|s| s.name.starts_with(prefix)) {
        count += 1;
        let case = spec.op.case().unwrap();
        let faults = spec.op.faults(&case).unwrap();
        for (name, caught) in fault_control(&case, &faults) {
            let generic = GENERIC.contains(&name.as_str());
            if ALWAYS_CAUGHT.contains(&name.as_str()) || !generic {
                assert!(caught, "{}: the check accepts the fault {name:?}", spec.name);
            } else if !caught {
                blind_generic.push(format!("{}: {name}", spec.name));
            }
        }
    }
    assert!(count > 0, "no spec starts with {prefix}");
    // Constant outputs (a pick repeats its index on 128 lanes) cannot tell a
    // shifted copy from the original; anything else listed here is worth a look.
    println!("generic faults the comparison is blind to: {blind_generic:#?}");
}

#[test]
fn fault_control_embed() {
    fault_control_rejects("embed");
}

#[test]
fn fault_control_rmsnorm() {
    fault_control_rejects("rmsnorm");
}

#[test]
fn fault_control_linear() {
    fault_control_rejects("linear");
}

#[test]
fn fault_control_swiglu() {
    fault_control_rejects("swiglu");
}

#[test]
fn fault_control_pick() {
    fault_control_rejects("argmax");
    fault_control_rejects("sample");
}

#[test]
fn fault_control_attention() {
    fault_control_rejects("attention_chunk");
}

#[test]
fn fault_control_delta_step() {
    fault_control_rejects("delta_step");
}

#[test]
fn fault_control_delta_chunk_f32() {
    fault_control_rejects("delta_chunk/full/f32");
    fault_control_rejects("delta_chunk/partial/f32");
    fault_control_rejects("delta_chunk/two");
}

#[test]
fn fault_control_delta_chunk_bf16() {
    fault_control_rejects("delta_chunk/full/bf16");
    fault_control_rejects("delta_chunk/partial/bf16");
}

#[test]
fn fault_control_delta_chunk_repeated() {
    fault_control_rejects("delta_chunk/repeated");
}

fn expected_of(case: &Case) -> Vec<Vec<f32>> {
    case.expected.clone()
}

#[test]
fn compare_rejects_nan_and_short_outputs_and_ignores_padding() {
    let want = vec![vec![1.0, 2.0, 3.0]];
    assert!(compare(&want, &want, 0.0).passed);
    // The kernel's output may be longer than the checked prefix.
    assert!(compare(&want, &[vec![1.0, 2.0, 3.0, 99.0]], 0.0).passed);
    assert!(!compare(&want, &[vec![1.0, 2.0]], 1.0).passed);
    let nan = compare(&want, &[vec![1.0, f32::NAN, 3.0]], 1e9);
    assert!(!nan.passed && nan.worst == Some((0, 1)), "{nan:?}");
    // Relative above 1, absolute below.
    assert!(compare(&[vec![100.0]], &[vec![101.0]], 0.011).passed);
    assert!(!compare(&[vec![0.5]], &[vec![0.6]], 0.05).passed);
}

/// An executor that returns fixed outputs.
struct Fixed(Vec<Vec<f32>>);

impl Executor for Fixed {
    fn run(&self, _: &tpu_kernel::Kernel, _: &[HostArray]) -> Result<Vec<Vec<f32>>> {
        Ok(self.0.clone())
    }
}

#[test]
fn check_passes_the_host_result_and_fails_a_fault() {
    let spec = specs().into_iter().find(|s| s.name == "rmsnorm/decode/f32").unwrap();
    let case = spec.op.case().unwrap();
    assert!(check(&Fixed(expected_of(&case)), &spec).unwrap().comparison.passed);
    let faults: Vec<Fault> = spec.op.faults(&case).unwrap();
    let scale = faults.iter().find(|f| f.name == "scale ignored").unwrap();
    assert!(!check(&Fixed(scale.outputs.clone()), &spec).unwrap().comparison.passed);
}
