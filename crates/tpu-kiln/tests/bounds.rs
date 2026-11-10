//! R7 of `formal/KilnRegions.lean` (`writes_in_bounds`): a window indexed by the induction
//! variable of a loop with static bounds must fit its buffer on every iteration, and one indexed
//! by a loop with run-time bounds is refused. The model has sixteen-row windows at a stride of
//! sixteen over `0..5` into 64 rows (`oob`; `0..4` fits exactly) and a store in a loop with
//! run-time bounds (`dynBound`). The Rust check is `KernelDef::checked_memory` of `tpu-kernel`,
//! on with `Signature::checked_memory`; without it these kernels build.

use tpu_kernel::{Kernel, KernelDef, OperandSpec, ScratchSpec};
use tpu_kiln::{Dim, Float, FloatDType, Int, KilnError, Signature, Spec, build};
use tpu_types::spec;

fn with_check(def: KernelDef, checked: bool) -> KernelDef {
    if checked { def.checked_memory() } else { def }
}

/// Stores a `[16, 128]` tile in the 16-row windows `0..steps` of a `[64, 128]` output.
fn store_windows(checked: bool, steps: i32) -> Result<Kernel, KilnError> {
    let def = Kernel::builder("windows")
        .input(OperandSpec::vmem(spec::f32([16, 128])))
        .output(OperandSpec::vmem(spec::f32([64, 128])));
    build(with_check(def, checked), |kx, args| {
        let (input, output) = (kx.input::<2, Float>(args, 0)?, kx.output::<2, Float>(args, 0)?);
        let x = input.load();
        kx.for_range(0, steps, (), |i, ()| {
            let start = (i * 16).multiple_of(16);
            output.store_at([Dim::ds(start, 16), Dim::All], x);
        });
        Ok(())
    })
}

/// Copies the 16-row windows `0..steps` of a `[64, 128]` HBM array through a VMEM buffer.
fn dma_windows(checked: bool, steps: i32) -> Result<Kernel, KilnError> {
    let def = Kernel::builder("dma_windows")
        .input(OperandSpec::hbm(spec::f32([64, 128])))
        .output(OperandSpec::hbm(spec::f32([64, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([16, 128])))
        .scratch(ScratchSpec::DmaSemaphore);
    build(with_check(def, checked), |kx, args| {
        let input = kx.hbm_input::<2, Float>(args, 0)?;
        let mut buffer = kx.scratch_vmem::<2, Float>(args, 0)?;
        let mut semaphore = kx.dma_semaphore(args, 1)?;
        kx.for_range(0, steps, (), |i, ()| {
            let start = (i * 16).multiple_of(16);
            let window = input.view::<2, _>([Dim::ds(start, 16), Dim::All]);
            buffer.copy_in(&window, &mut semaphore).wait();
        });
        Ok(())
    })
}

fn refused(outcome: Result<Kernel, KilnError>, needle: &str) {
    let Some(error) = outcome.err() else { panic!("the kernel should not build") };
    assert!(error.to_string().contains(needle), "{error}");
}

#[test]
fn windows_that_fit_on_every_iteration_are_accepted() {
    for checked in [false, true] {
        assert!(store_windows(checked, 4).is_ok(), "store, checked: {checked}");
        assert!(dma_windows(checked, 4).is_ok(), "dma, checked: {checked}");
    }
}

#[test]
fn a_window_past_the_buffer_on_the_last_iteration_is_refused_when_checked() {
    refused(store_windows(true, 5), "outside");
    refused(dma_windows(true, 5), "outside");
    // Off by default: `tpu_kiln::build` leaves the check to the kernel's declaration.
    assert!(store_windows(false, 5).is_ok());
    assert!(dma_windows(false, 5).is_ok());
}

#[test]
fn a_window_indexed_by_a_loop_with_run_time_bounds_is_refused_when_checked() {
    for (checked, accepted) in [(false, true), (true, false)] {
        let def = Kernel::builder("dynamic")
            .input(OperandSpec::vmem(spec::f32([16, 128])))
            .input(OperandSpec::smem(spec::s32([1])))
            .output(OperandSpec::vmem(spec::f32([64, 128])));
        let outcome = build(with_check(def, checked), |kx, args| {
            let x = kx.input::<2, Float>(args, 0)?.load();
            let count = kx.smem_input::<1, Int>(args, 1)?;
            let output = kx.output::<2, Float>(args, 0)?;
            let n = count.load([0.into()]);
            kx.for_range(0, n, (), |i, ()| {
                let start = (i * 16).multiple_of(16);
                output.store_at([Dim::ds(start, 16), Dim::All], x);
            });
            Ok(())
        });
        if accepted {
            assert!(outcome.is_ok(), "checked: {checked}");
        } else {
            refused(outcome, "bounds proof");
        }
    }
}

#[test]
fn a_signature_turns_the_check_on() {
    let f32s = FloatDType::F32;
    for (checked, accepted) in [(false, true), (true, false)] {
        let mut signature = Signature::new("signature");
        if checked {
            signature.checked_memory();
        }
        let input = signature.input(Spec::new(f32s, [16, 128]));
        let output = signature.output(Spec::new(f32s, [64, 128]));
        let outcome = signature.build(|kx, args| {
            let x = kx.open_in(args, input)?.load();
            let output = kx.open_out(args, output)?;
            kx.for_range(0, 5, (), |i, ()| {
                let start = (i * 16).multiple_of(16);
                output.store_at([Dim::ds(start, 16), Dim::All], x);
            });
            Ok(())
        });
        if accepted {
            assert!(outcome.is_ok(), "checked: {checked}");
        } else {
            refused(outcome, "outside");
        }
    }
}
