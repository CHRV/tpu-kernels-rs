//! Capture a short TPU device trace to a serialized XSpace protobuf.
//! Run: cargo run -p tpu-runtime --example profile -- /tmp/profile.xplane.pb

use mosaic_export::ExportOptions;
use std::error::Error;
use tpu_kernel::{Kernel, OperandSpec};
use tpu_pjrt::Profiler;
use tpu_runtime::Runtime;
use tpu_types::{HostArray, spec};

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).unwrap_or_else(|| "profile.xplane.pb".into());
    let shape = spec::f32([128, 128]);
    let kernel = Kernel::builder("profile_double")
        .input(OperandSpec::vmem(shape.clone()))
        .output(OperandSpec::vmem(shape))
        .build(|k, a| {
            let x = k.load(&a.input(0)?)?;
            let y = k.add(x, x)?;
            k.store(&a.output(0)?, y)
        })?;
    if path == "--emit-mosaic" || path == "--emit" {
        let lowered = tpu_runtime::lower(&kernel, ExportOptions::default())?;
        print!("{}", lowered.mosaic);
        if path == "--emit" {
            print!("{}", lowered.stablehlo);
        }
        return Ok(());
    }
    let runtime = Runtime::from_env()?;
    let kernel = runtime.compile(&kernel)?;
    let input = runtime.upload(&HostArray::f32([128, 128], &vec![1.0; 128 * 128])?)?;
    // Compile and warm up before starting the capture.
    kernel.run_device(&[&input])?[0].to_host()?;
    let options = if std::env::args().any(|a| a == "--compute") {
        Profiler::compute_and_sync_options()
    } else {
        Profiler::default_options().to_vec()
    };
    let profiler = runtime.plugin().start_profiler(&options)?;
    for _ in 0..10 {
        // The host read waits for the execution; finish must not race queued work.
        kernel.run_device(&[&input])?[0].to_host()?;
    }
    let trace = profiler.finish_libtpu()?;
    if trace.is_empty() {
        return Err("profiler returned an empty trace".into());
    }
    std::fs::write(&path, &trace)?;
    println!("wrote {} bytes to {path}", trace.len());
    Ok(())
}
