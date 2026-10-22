//! Shared driver of the examples.
//!
//! * `--emit-mosaic`: print the serialized Mosaic module (input of
//!   `tools/mosaic/check.py`) and exit; no TPU needed.
//! * `--emit`: print Mosaic and the StableHLO wrapper and exit.
//! * otherwise: compile and run on the TPU named by `TPU_LIBRARY_PATH`, and
//!   compare each output with its expected values.

// Each example uses one of the drivers.
#![allow(dead_code)]

use std::process::ExitCode;

use mosaic_export::ExportOptions;
use tpu_kernel::Kernel;
use tpu_runtime::{Runtime, lower};
use tpu_types::{HostArray, TensorSpec};

/// Runs `kernel` on `inputs` and checks output `i`, read as `f32`, against
/// `expected[i] = (values, tolerance)`, or prints the kernel, depending on
/// the flags. Errors are relative to `max(1, |expected|)`.
pub fn drive(kernel: &Kernel, inputs: &[HostArray], expected: &[(&[f32], f32)]) -> ExitCode {
    match try_drive(kernel, inputs, expected) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn try_drive(
    kernel: &Kernel,
    inputs: &[HostArray],
    expected: &[(&[f32], f32)],
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    if flags.iter().any(|f| f == "--emit-mosaic" || f == "--emit") {
        let lowered = lower(kernel, ExportOptions::default())?;
        print!("{}", lowered.mosaic);
        if flags.iter().any(|f| f == "--emit") {
            print!("{}", lowered.stablehlo);
        }
        return Ok(ExitCode::SUCCESS);
    }

    let runtime = Runtime::from_env()?;
    let (major, minor) = runtime.plugin().api_version();
    let compiled = runtime.compile(kernel)?;
    let outputs = compiled.run(inputs)?;
    if outputs.len() != expected.len() {
        return Err(format!("{} outputs, {} expected", outputs.len(), expected.len()).into());
    }
    let mut passed = true;
    for (i, (output, &(want, tolerance))) in outputs.iter().zip(expected).enumerate() {
        let got = output.to_f32()?;
        if got.len() != want.len() {
            return Err(format!("output {i}: {} values, {} expected", got.len(), want.len()).into());
        }
        let max_error = got.iter().zip(want).map(|(&g, &w)| error(g, w)).fold(0.0f32, f32::max);
        println!(
            "{} out{i}: PJRT {major}.{minor}, [0..4] = {:?}, max error = {max_error}",
            kernel.name(),
            &got[..4.min(got.len())]
        );
        passed &= max_error <= tolerance;
    }
    Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

/// `|got - want| / max(1, |want|)`; infinite when only one side is NaN or
/// infinite.
fn error(got: f32, want: f32) -> f32 {
    if got == want || (got.is_nan() && want.is_nan()) {
        0.0
    } else if !got.is_finite() || !want.is_finite() {
        f32::INFINITY
    } else {
        (got - want).abs() / want.abs().max(1.0)
    }
}

/// One run of a kernel with dynamic dimensions: the operands, the shapes of
/// the outputs, and what to expect (as in [`drive`]).
pub struct Case {
    /// Input arrays.
    pub inputs: Vec<HostArray>,
    /// Concrete output specs.
    pub outputs: Vec<TensorSpec>,
    /// `(values, tolerance)` of each output.
    pub expected: Vec<(Vec<f32>, f32)>,
}

/// Compiles `kernel` once per case, with the operand shapes of the case,
/// and checks the results; `--emit` and `--emit-mosaic` print the lowering
/// of the first case.
pub fn drive_cases(kernel: &Kernel, cases: &[Case]) -> ExitCode {
    match try_drive_cases(kernel, cases) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn try_drive_cases(
    kernel: &Kernel,
    cases: &[Case],
) -> Result<ExitCode, Box<dyn std::error::Error>> {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let specs = |case: &Case| case.inputs.iter().map(|a| a.spec().clone()).collect::<Vec<_>>();
    if flags.iter().any(|f| f == "--emit-mosaic" || f == "--emit") {
        let first = cases.first().ok_or("no case")?;
        let lowered = tpu_runtime::lower_for(
            kernel,
            ExportOptions::default(),
            &specs(first),
            &first.outputs,
        )?;
        print!("{}", lowered.mosaic);
        if flags.iter().any(|f| f == "--emit") {
            print!("{}", lowered.stablehlo);
        }
        return Ok(ExitCode::SUCCESS);
    }

    let runtime = Runtime::from_env()?;
    let mut passed = true;
    for case in cases {
        let compiled = runtime.compile_for(kernel, &specs(case), &case.outputs)?;
        let outputs = compiled.run(&case.inputs)?;
        for (i, (output, (want, tolerance))) in outputs.iter().zip(&case.expected).enumerate() {
            let got = output.to_f32()?;
            if got.len() != want.len() {
                return Err(
                    format!("output {i}: {} values, expected {}", got.len(), want.len()).into()
                );
            }
            let max_error = got.iter().zip(want).map(|(&g, &w)| error(g, w)).fold(0.0f32, f32::max);
            println!(
                "{} {:?} out{i}: max error = {max_error}",
                kernel.name(),
                case.inputs[0].spec().dims
            );
            passed &= max_error <= *tolerance;
        }
    }
    Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}
