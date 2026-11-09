//! Comparing results with the host, and the fault control that shows the
//! comparison can fail.
use tpu_kernel::Kernel;
use tpu_runtime::Runtime;
use tpu_types::HostArray;

use crate::op::{Case, Spec};
use crate::{Error, Result};

/// The outcome of comparing outputs with their expectations.
#[derive(Clone, Debug, PartialEq)]
pub struct Comparison {
    /// The largest error, `|got - want| / max(|want|, 1)`; infinite if a value
    /// is not finite or an output is shorter than expected.
    pub max_error: f32,
    /// The output and element where it happened.
    pub worst: Option<(usize, usize)>,
    /// Whether `max_error` is within the tolerance.
    pub passed: bool,
}

/// Compares `actual` with `expected`, whose outputs may be shorter (the rest
/// of an output is padding that is not checked).
///
/// A value that is not finite, or an output with fewer values than expected,
/// fails the comparison: `f32::max` would drop a NaN and let it pass.
pub fn compare(expected: &[Vec<f32>], actual: &[Vec<f32>], tolerance: f32) -> Comparison {
    let mut max_error = 0.0f32;
    let mut worst = None;
    let mut note = |error: f32, at: (usize, usize)| {
        if error > max_error || error.is_nan() {
            max_error = if error.is_nan() { f32::INFINITY } else { error };
            worst = Some(at);
        }
    };
    if actual.len() < expected.len() {
        note(f32::INFINITY, (actual.len(), 0));
    }
    for (o, (want, got)) in expected.iter().zip(actual).enumerate() {
        if got.len() < want.len() {
            note(f32::INFINITY, (o, got.len()));
        }
        for (i, (&w, &g)) in want.iter().zip(got).enumerate() {
            if g == w {
                continue;
            }
            let error =
                if g.is_finite() { (g - w).abs() / w.abs().max(1.0) } else { f32::INFINITY };
            note(error, (o, i));
        }
    }
    Comparison { max_error, worst, passed: max_error <= tolerance }
}

/// A wrong result that the check must reject.
pub struct Fault {
    /// What is wrong with it.
    pub name: String,
    /// The outputs a broken kernel would give.
    pub outputs: Vec<Vec<f32>>,
}

impl Fault {
    /// A fault named `name` giving `outputs`.
    pub fn new(name: impl Into<String>, outputs: Vec<Vec<f32>>) -> Self {
        Self { name: name.into(), outputs }
    }
}

/// The faults of any op, applied to the expected outputs: one value off by a
/// few tolerances, the tail of an output dropped, an output shifted by one
/// element, an output scaled, a NaN, an output missing. They show that the
/// comparison and its tolerance can fail, not that the kernel is right.
pub fn generic_faults(case: &Case) -> Vec<Fault> {
    let expected = &case.expected;
    // Errors are relative above 1: step by more than the tolerance either way.
    let step = 4.0 * case.tolerance + 1e-3;
    let with = |name: &str, f: &dyn Fn(&mut Vec<f32>)| {
        let mut outputs = expected.clone();
        if let Some(first) = outputs.first_mut() {
            f(first);
        }
        Fault::new(name, outputs)
    };
    let mut faults = vec![
        with("one value off", &|v| {
            let middle = v.len() / 2;
            if let Some(x) = v.get_mut(middle) {
                *x += step * x.abs().max(1.0);
            }
        }),
        with("dropped tail", &|v| {
            let from = v.len() - v.len() / 16;
            v[from..].iter_mut().for_each(|x| *x = 0.0);
        }),
        with("shifted by one", &|v| v.rotate_right(1)),
        with("scaled", &|v| v.iter_mut().for_each(|x| *x *= 1.0 + step)),
        with("nan", &|v| {
            if let Some(x) = v.get_mut(0) {
                *x = f32::NAN;
            }
        }),
    ];
    let mut missing = expected.clone();
    missing.pop();
    faults.push(Fault::new("missing output", missing));
    faults
}

/// What a fault control found: for each fault, whether the comparison
/// rejected it. A fault the comparison accepts means the check is blind to it.
pub fn fault_control(case: &Case, faults: &[Fault]) -> Vec<(String, bool)> {
    faults
        .iter()
        .map(|f| (f.name.clone(), !compare(&case.expected, &f.outputs, case.tolerance).passed))
        .collect()
}

/// Something that runs a kernel: a TPU, or a stand-in in tests.
pub trait Executor {
    /// Runs `kernel` on `inputs` and returns each output as `f32`.
    ///
    /// # Errors
    ///
    /// Fails if the kernel cannot be compiled or run.
    fn run(&self, kernel: &Kernel, inputs: &[HostArray]) -> Result<Vec<Vec<f32>>>;
}

impl Executor for Runtime {
    fn run(&self, kernel: &Kernel, inputs: &[HostArray]) -> Result<Vec<Vec<f32>>> {
        let outputs = self.compile(kernel)?.run(inputs)?;
        outputs.iter().map(|o| o.to_f32().map_err(Error::from)).collect()
    }
}

/// The result of checking one spec.
#[derive(Clone, Debug)]
pub struct Report {
    /// The spec's name.
    pub name: String,
    /// The comparison with the host.
    pub comparison: Comparison,
    /// The tolerance it was held to.
    pub tolerance: f32,
}

/// Runs one spec on `executor` and compares it with the host.
///
/// # Errors
///
/// Fails if the case cannot be built or run.
pub fn check(executor: &dyn Executor, spec: &Spec) -> Result<Report> {
    let case = spec.op.case()?;
    let actual = executor.run(&case.kernel, &case.inputs)?;
    Ok(Report {
        name: spec.name.clone(),
        comparison: compare(&case.expected, &actual, case.tolerance),
        tolerance: case.tolerance,
    })
}
