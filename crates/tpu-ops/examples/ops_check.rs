//! Runs the specs of Qwen3.5-2B on a TPU and compares them with the host.
//!
//! ```text
//! ops_check list                 print every spec
//! ops_check emit DIR             write DIR/NAME.mlir (Mosaic) for every spec, no TPU
//! ops_check faults [NAME...]     run the fault control, no TPU
//! ops_check run [NAME...]        run on the TPU named by TPU_LIBRARY_PATH
//! ```
//!
//! `NAME` is a spec name or a prefix of one (`delta_chunk`).
use std::error::Error;
use std::path::Path;
use std::process::ExitCode;

use tpu_ops::{Spec, check, fault_control, specs};
use tpu_runtime::Runtime;

fn selected<'a>(all: &'a [Spec], wanted: &[String]) -> Vec<&'a Spec> {
    all.iter()
        .filter(|s| wanted.is_empty() || wanted.iter().any(|w| s.name.starts_with(w)))
        .collect()
}

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let all = specs();
    let command = args.first().map(String::as_str).unwrap_or("");
    let rest = args.get(1..).unwrap_or(&[]);
    match command {
        "list" => {
            for spec in &all {
                println!("{} ({:?}, {:?})", spec.name, spec.phase, spec.numerics);
            }
            Ok(ExitCode::SUCCESS)
        }
        "emit" => {
            let (dir, wanted) = rest.split_first().ok_or("emit needs a directory")?;
            for spec in selected(&all, wanted) {
                let case = spec.op.case()?;
                let lowered = tpu_runtime::lower(&case.kernel, Default::default())?;
                let file = spec.name.replace('/', "_");
                std::fs::write(Path::new(dir).join(format!("{file}.mlir")), lowered.mosaic)?;
            }
            Ok(ExitCode::SUCCESS)
        }
        "faults" => {
            let mut blind = false;
            for spec in selected(&all, rest) {
                let case = spec.op.case()?;
                let faults = spec.op.faults(&case)?;
                let results = fault_control(&case, &faults);
                let caught = results.iter().filter(|(_, c)| *c).count();
                println!("{}: caught {caught}/{}", spec.name, results.len());
                for (name, _) in results.iter().filter(|(_, c)| !*c) {
                    println!("  blind to: {name}");
                    blind = true;
                }
            }
            Ok(if blind { ExitCode::FAILURE } else { ExitCode::SUCCESS })
        }
        "run" => {
            let runtime = Runtime::from_env()?;
            let mut passed = true;
            for spec in selected(&all, rest) {
                match check(&runtime, spec) {
                    Ok(report) => {
                        println!(
                            "{}: max error {:e} (tolerance {:e}){}",
                            report.name,
                            report.comparison.max_error,
                            report.tolerance,
                            if report.comparison.passed { "" } else { "  FAILED" }
                        );
                        passed &= report.comparison.passed;
                    }
                    Err(e) => {
                        println!("{}: error: {e}", spec.name);
                        passed = false;
                    }
                }
            }
            Ok(if passed { ExitCode::SUCCESS } else { ExitCode::FAILURE })
        }
        _ => {
            Err("usage: ops_check list | emit DIR [NAME...] | faults [NAME...] | run [NAME...]"
                .into())
        }
    }
}
