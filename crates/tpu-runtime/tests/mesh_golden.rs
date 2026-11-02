//! Kernels written with tpu-kernel's mesh addressing ([`Mesh`],
//! `axis_index`, peers by coordinate) against what Pallas emits for the same
//! kernel (`reference/mosaic`, from `tools/mosaic/pallas_refs.py`), byte for
//! byte. No TPU needed.

use tpu_kernel::{Kernel, Mesh, OperandSpec, ScratchSpec};
use tpu_runtime::{ExportOptions, lower};
use tpu_types::spec;

fn reference(name: &str) -> String {
    let path = format!("{}/../../reference/mosaic/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
}

/// `mesh_ring` of `pallas_refs.py`: `axis_index("x")`, then a copy to
/// `{"x": (x + 1) % 8}`.
#[test]
fn mesh_ring_matches_pallas() {
    let mesh = Mesh::new([("x", 8)]).unwrap();
    let t = spec::f32([8, 128]);
    let kernel = Kernel::builder("mesh_ring_kernel")
        .input(OperandSpec::hbm(t.clone()))
        .output(OperandSpec::hbm(t))
        .scratch(ScratchSpec::DmaSemaphore)
        .scratch(ScratchSpec::DmaSemaphore)
        .build(|k, args| {
            let (x, o) = (args.hbm_input(0)?, args.hbm_output(0)?);
            let (send, receive) = (args.take_semaphore(0)?, args.take_semaphore(1)?);
            let me = k.axis_index(&mesh, "x")?;
            let right = k.iadd(me, 1);
            let right = k.irem(right, mesh.axis_size("x")? as i32);
            let copy = k.copy_remote(x, o, send, receive, mesh.along("x", right)?)?;
            let _ = k.wait_remote(copy);
            Ok(())
        })
        .unwrap();
    assert!(kernel.has_communication());
    let text = lower(&kernel, ExportOptions { version: 17 }).unwrap().mosaic;
    let expected = reference("mesh_ring.body.generic.mlir");
    assert_eq!(text, expected, "\n--- got ---\n{text}\n--- expected ---\n{expected}");
}
