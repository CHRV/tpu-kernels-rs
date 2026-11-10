//! What `tpu_dsl::kiln` checked on whole buffers (a fresh scratch read, an output not written on
//! every path), now on windows and paths: `Signature::checked_initialization`, which follows the
//! final IR with the memory checker of `tpu-kernel`. Off by default.

use tpu_kernel::{Kernel, KernelDef, OperandSpec, ScratchSpec};
use tpu_kiln::{Dim, Float, Int, KilnError, Kx, Tile, Vmem, build};
use tpu_types::spec;

fn def(checked: bool) -> KernelDef {
    let def = Kernel::builder("initialization")
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::smem(spec::s32([1])))
        .output(OperandSpec::vmem(spec::f32([32, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])));
    if checked { def.checked_initialization() } else { def }
}

fn kernel(
    checked: bool,
    body: impl for<'c> FnOnce(Kx<'c>, Vmem<'c, 2, Float>, Vmem<'c, 2, Float>),
) -> Result<Kernel, KilnError> {
    build(def(checked), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?;
        let out = kx.output::<2, Float>(args, 0)?;
        body(kx, x, out);
        Ok(())
    })
}

fn write_out<'c>(out: Vmem<'c, 2, Float>, tile: Tile<'c, 2, Float>) {
    for window in 0..4 {
        out.store_at([Dim::ds(window * 8, 8), Dim::All], tile);
    }
}

fn refused(outcome: Result<Kernel, KilnError>, needle: &str) {
    let Some(error) = outcome.err() else { panic!("the kernel should not build") };
    assert!(error.to_string().contains(needle), "{error}");
}

#[test]
fn an_output_written_in_four_windows_is_whole_and_in_three_is_not() {
    for (windows, accepted) in [(4, true), (3, false)] {
        let outcome = kernel(true, |_, x, out| {
            let tile = x.load();
            for window in 0..windows {
                out.store_at([Dim::ds(window * 8, 8), Dim::All], tile);
            }
        });
        if accepted {
            assert!(outcome.is_ok(), "{:?}", outcome.err());
        } else {
            refused(outcome, "output");
        }
    }
}

#[test]
fn an_output_that_nothing_wrote_builds_unless_the_check_is_on() {
    assert!(kernel(false, |_, _, _| {}).is_ok());
    refused(kernel(true, |_, _, _| {}), "output");
}

#[test]
fn a_scratch_buffer_read_before_it_is_written_is_refused() {
    let fresh = build(def(true), |kx, args| {
        let scratch = kx.scratch_vmem::<2, Float>(args, 0)?;
        write_out(kx.output::<2, Float>(args, 0)?, scratch.load());
        Ok(())
    });
    refused(fresh, "not written");
    let written = build(def(true), |kx, args| {
        let scratch = kx.scratch_vmem::<2, Float>(args, 0)?;
        scratch.store(kx.input::<2, Float>(args, 0)?.load());
        write_out(kx.output::<2, Float>(args, 0)?, scratch.load());
        Ok(())
    });
    assert!(written.is_ok(), "{:?}", written.err());
}

/// Writes the output whole in the arms of a conditional on a run-time value: `then_windows`
/// windows in the first arm, `else_windows` in the second.
fn conditional(then_windows: i32, else_windows: i32) -> Result<Kernel, KilnError> {
    build(def(true), |kx, args| {
        let x = kx.input::<2, Float>(args, 0)?.load();
        let out = kx.output::<2, Float>(args, 0)?;
        let flag = kx.smem_input::<1, Int>(args, 1)?.load([0.into()]);
        let write = |windows: i32| {
            for window in 0..windows {
                out.store_at([Dim::ds(window * 8, 8), Dim::All], x);
            }
        };
        kx.when_else(flag.gt(kx.int(0)), || write(then_windows), || write(else_windows));
        Ok(())
    })
}

#[test]
fn only_what_both_arms_of_a_conditional_wrote_counts() {
    let both = conditional(4, 4);
    assert!(both.is_ok(), "{:?}", both.err());
    refused(conditional(4, 0), "output");
    refused(conditional(2, 3), "output");
}

#[test]
fn a_loop_that_runs_zero_times_writes_nothing() {
    for (steps, accepted) in [(4, true), (3, false), (0, false)] {
        let outcome = kernel(true, |kx, x, out| {
            let tile = x.load();
            kx.for_range(0, steps, (), |i, ()| {
                let start = (i * 8).multiple_of(8);
                out.store_at([Dim::ds(start, 8), Dim::All], tile);
            });
        });
        if accepted {
            assert!(outcome.is_ok(), "{:?}", outcome.err());
        } else {
            refused(outcome, "output");
        }
    }
}
