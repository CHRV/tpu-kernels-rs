//! `KernelDef::checked_initialization`: a load reads only what something wrote on every path, and
//! every output that is not an alias is written whole.
use tpu_kernel::{
    CmpIPredicate, Comparison, Ix, Kernel, KernelBuilder, KernelDef, KernelError, OperandSpec,
    ScratchSpec,
};
use tpu_types::spec;

fn def(name: &str) -> KernelDef {
    Kernel::builder(name)
        .checked_initialization()
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .input(OperandSpec::smem(spec::s32([1])))
        .output(OperandSpec::vmem(spec::f32([32, 128])))
        .scratch(ScratchSpec::Vmem(spec::f32([8, 128])))
}

fn rejected(result: Result<Kernel, KernelError>, text: &str) {
    assert!(
        matches!(&result, Err(KernelError::Memory(message)) if message.contains(text)),
        "{:?}",
        result.err()
    );
}

fn accepted(result: Result<Kernel, KernelError>) {
    assert!(result.is_ok(), "{:?}", result.err());
}

/// Stores the input in the first `windows` row windows of eight of the output.
fn windows(count: i64) -> Result<Kernel, KernelError> {
    def("windows").build(|k, a| {
        let (x, out) = (k.load(&a.input(0)?)?, a.output(0)?);
        for window in 0..count {
            k.store(&out.at([Ix::ds((window * 8) as i32, 8)]), x)?;
        }
        Ok(())
    })
}

#[test]
fn an_output_written_in_four_windows_is_whole_and_in_three_is_not() {
    accepted(windows(4));
    rejected(windows(3), "output");
}

#[test]
fn a_scratch_buffer_must_be_written_before_it_is_read() {
    rejected(
        def("fresh").build(|k, a| {
            let scratch = a.take_vmem(0)?;
            let x = k.load(&scratch)?;
            let out = a.output(0)?;
            for window in 0..4 {
                k.store(&out.at([Ix::ds(window * 8, 8)]), x)?;
            }
            Ok(())
        }),
        "not written",
    );
    accepted(def("written").build(|k, a| {
        let scratch = a.take_vmem(0)?;
        let x = k.load(&a.input(0)?)?;
        k.store(&scratch, x)?;
        let again = k.load(&scratch)?;
        let out = a.output(0)?;
        for window in 0..4 {
            k.store(&out.at([Ix::ds(window * 8, 8)]), again)?;
        }
        Ok(())
    }));
}

#[test]
fn an_output_never_written_is_refused() {
    rejected(def("silent").build(|_, _| Ok(())), "output");
}

#[test]
fn a_masked_store_writes_nothing_for_the_check() {
    rejected(
        def("masked").build(|k, a| {
            let x = k.load(&a.input(0)?)?;
            let rows = k.iota(&[8, 128], 0)?;
            let two = k.splat(2.0, rows)?;
            let mask = k.compare_tiles(rows, Comparison::Lt, two)?;
            let out = a.output(0)?;
            for window in 0..4 {
                k.store_masked(&out.at([Ix::ds(window * 8, 8)]), x, mask)?;
            }
            Ok(())
        }),
        "output",
    );
}

/// Writes the whole output in the arms of a conditional on the run-time value `flag`, writing
/// `then_windows` windows in the first arm and `else_windows` in the second, then (`tail`) the
/// windows neither arm is sure to have written.
fn conditional(then_windows: i32, else_windows: i32, tail: bool) -> Result<Kernel, KernelError> {
    def("conditional").build(|k, a| {
        let x = k.load(&a.input(0)?)?;
        let flag = k.smem_load(&a.smem_input(1)?, &[0.into()])?;
        let positive = k.compare(flag, CmpIPredicate::Sgt, 0);
        let out = a.output(0)?;
        let write = |k: &mut KernelBuilder<'_>, windows: i32| {
            for window in 0..windows {
                k.store(&out.at([Ix::ds(window * 8, 8)]), x)?;
            }
            Ok(())
        };
        k.when_else(positive, |k| write(k, then_windows), |k| write(k, else_windows))?;
        let rest = if tail { then_windows.min(else_windows) } else { 4 };
        for window in rest..4 {
            k.store(&out.at([Ix::ds(window * 8, 8)]), x)?;
        }
        Ok(())
    })
}

#[test]
fn only_what_both_arms_of_a_run_time_conditional_wrote_counts() {
    accepted(conditional(4, 4, false));
    accepted(conditional(1, 2, true));
    rejected(conditional(4, 0, false), "output");
    rejected(conditional(2, 3, false), "output");
}

#[test]
fn a_write_in_one_arm_only_leaves_the_output_unwritten() {
    rejected(
        def("one_arm").build(|k, a| {
            let x = k.load(&a.input(0)?)?;
            let flag = k.smem_load(&a.smem_input(1)?, &[0.into()])?;
            let positive = k.compare(flag, CmpIPredicate::Sgt, 0);
            let out = a.output(0)?;
            k.when(positive, |k| {
                for window in 0..4 {
                    k.store(&out.at([Ix::ds(window * 8, 8)]), x)?;
                }
                Ok(())
            })
        }),
        "output",
    );
}

/// A loop of `steps` iterations that stores the input in a window of eight rows each time.
fn loop_of(steps: i32) -> Result<Kernel, KernelError> {
    def("loop").build(|k, a| {
        let x = k.load(&a.input(0)?)?;
        let out = a.output(0)?;
        k.fori_loop(0, steps, (), |k, i, ()| {
            let start = k.imul(i, 8);
            let start = k.multiple_of(start, 8);
            k.store(&out.at([Ix::ds(start, 8)]), x)
        })
    })
}

#[test]
fn a_loop_is_followed_iteration_by_iteration() {
    accepted(loop_of(4));
    rejected(loop_of(3), "output");
    rejected(loop_of(0), "output");
}

#[test]
fn the_plain_memory_check_does_not_look_at_initialization() {
    let silent = Kernel::builder("silent")
        .checked_memory()
        .input(OperandSpec::vmem(spec::f32([8, 128])))
        .output(OperandSpec::vmem(spec::f32([8, 128])))
        .build(|_, _| Ok(()));
    accepted(silent);
}
