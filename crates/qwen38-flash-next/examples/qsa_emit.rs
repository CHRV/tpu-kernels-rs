//! Emit the QSA kernels for the local Mosaic verifier, without a checkpoint or TPU.
use std::path::Path;

use qwen38_flash_next::{Numerics, kernels};
use tpu_runtime::{ExportOptions, lower};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args().nth(1).ok_or("usage: qsa_emit DIR")?;
    std::fs::create_dir_all(&dir)?;
    for (name, kernel) in [
        ("scores", kernels::qsa_scores(8, 128, 1024, 128, Numerics::Bf16)?),
        ("gather_int4", kernels::kv_gather_int4(512, 129, 16, 1152, 2048)?),
    ] {
        std::fs::write(
            Path::new(&dir).join(format!("{name}.mlir")),
            lower(&kernel, ExportOptions::default())?.mosaic,
        )?;
    }
    Ok(())
}
