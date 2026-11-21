//! Device loops, conditionals and `match` in typed device modules, run on
//! uniform arrays by a small interpreter of the emitted Mosaic.

#[cfg(test)]
mod uniform;

#[tpu_dsl::module]
mod flow {
    use tpu_dsl::device::*;

    fn halve_odd<T: Float, const R: usize, const C: usize>(
        x: Tile<T, R, C>,
        i: i32,
    ) -> Tile<T, R, C> {
        if i % 2 == 1 { x * 0.5 } else { x }
    }

    #[entry]
    pub fn alternating(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut acc = x;
        let mut count = 0;
        for i in 0..6 {
            if i % 2 == 0 {
                acc += x;
            } else if i == 3 {
                acc -= x * 2.0;
            } else {
                acc += halve_odd(x, i);
            }
            count += i;
        }
        store(out, acc * (count as f32));
    }

    #[entry]
    pub fn matched(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut acc = x * 0.0;
        for i in 0..=7 {
            let step = match i {
                0 => x,
                1 | 2 => x * 2.0,
                3..=5 => x * 3.0,
                n if n > 6 => x * (n as f32),
                _ => x * -1.0,
            };
            acc += step;
        }
        store(out, acc);
    }

    #[entry]
    pub fn nested(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut acc = x * 0.0;
        for i in 0..4 {
            for j in 0..i {
                acc += x * ((i * 10 + j) as f32);
            }
        }
        store(out, acc);
    }

    #[entry]
    pub fn stepped(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut acc = x * 0.0;
        for i in (1..10).step_by(3) {
            acc += x * (i as f32);
        }
        store(out, acc);
    }

    #[entry]
    pub fn clamped(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let low = x.lt(-1.0);
        let high = x.gt(1.0);
        let inside = select(low | high, 0.0, x);
        store(out, select(!low & high, 1.0, inside).max(-0.5).min(x + 10.0));
    }

    #[entry]
    pub fn specialized<const R: usize, const C: usize>(
        x: &Vmem<f32, R, C>,
        out: &mut Vmem<f32, R, C>,
    ) {
        let x = load(x);
        let y = if R > 8 { x * 2.0 } else { x * 3.0 };
        let mut acc = y;
        for _ in 0..R as i32 / 8 {
            acc += y;
        }
        store(out, acc);
    }

    #[entry]
    pub fn written_in_branches(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        for i in 0..2 {
            if i == 0 {
                store(out, x);
            } else {
                store(out, x + 1.0);
            }
        }
    }

    fn weight(i: i32) -> f32 {
        if i < 2 { 0.5 } else { 2.0 }
    }

    #[entry]
    pub fn weighted(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut acc = x * 0.0;
        for i in 0..4 {
            acc += x * weight(i);
        }
        store(out, acc);
    }

    #[entry]
    pub fn integers(x: &Vmem<i32, 8, 128>, out: &mut Vmem<i32, 8, 128>) {
        let x = load(x);
        let mut acc = x;
        let mut shift = 1;
        for i in 0..4 {
            acc += x * shift;
            shift <<= 1;
            if i == 3 {
                acc -= 1;
            }
        }
        store(out, acc);
    }

    #[entry]
    pub fn by_rows<const R: usize>(x: &Vmem<f32, R, 128>, out: &mut Vmem<f32, R, 128>) {
        let x = load(x);
        let y = match R as i32 {
            8 => x * 3.0,
            16 => x * 2.0,
            _ => x,
        };
        store(out, y);
    }

    fn by_dims<const R: usize, const C: usize>(x: Tile<f32, R, C>) -> Tile<f32, R, C> {
        x * ((R * C) as f32)
    }

    #[entry]
    pub fn mixed_branches<const R: usize>(x: &Vmem<f32, R, 128>, out: &mut Vmem<f32, R, 128>) {
        let x = load(x);
        let mut total = 0;
        for i in 0..4 {
            let k = if i < 2 { i } else { 2 };
            total += k;
        }
        store(out, by_dims(x) * (total as f32));
    }

    // The example of the crate's README.
    #[entry]
    pub fn rounds<const R: usize>(x: &Vmem<f32, R, 128>, out: &mut Vmem<f32, R, 128>) {
        let x = load(x);
        let mut y = select(x.lt(0.0), x * 0.25, x);
        let mut count = 1;
        for i in 0..R as i32 / 8 {
            for j in 0..i {
                y += x * ((i * 10 + j) as f32);
            }
            y = match i % 3 {
                0 => y * weight(i),
                1 | 2 => y.max(-1.0),
                _ => y,
            };
            if i == 1 {
                count += 1;
            } else if i > 5 {
                count -= 1;
            }
        }
        let scale = if R > 8 { 2.0 } else { 1.0 };
        store(out, y * (count as f32) * scale);
    }

    #[entry]
    pub fn chunks(x: &Hbm<f32, 16, 128>, out: &mut Hbm<f32, 16, 128>) {
        for i in 0..3 {
            let buffer = vmem::<f32, 16, 128>();
            let semaphore = semaphore();
            let incoming = copy_in(x, buffer, semaphore);
            let (mut buffer, semaphore) = wait(incoming);
            let value = load(&buffer);
            store(&mut buffer, value * (i as f32));
            let outgoing = copy_out(buffer, out, semaphore);
            let (_, _) = wait(outgoing);
        }
    }
}

/// Conditions and guards that assign: the assignment runs on every path
/// that tests it, as in Rust. `mirror` is the code of `kernels` on host
/// scalars. Clippy flags the blocks in conditions, which are the point.
#[allow(clippy::blocks_in_conditions)]
mod assigning {
    #[tpu_dsl::module]
    pub mod kernels {
        use tpu_dsl::device::*;

        #[entry]
        pub fn condition(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
            let x = load(x);
            let mut acc = x * 0.0;
            let mut a = 0;
            for _ in 0..6 {
                if {
                    a += 1;
                    a > 3
                } {
                    acc += x;
                } else {
                    acc -= x * 0.5;
                }
            }
            store(out, acc + x * (a as f32));
        }

        #[entry]
        pub fn chain(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
            let x = load(x);
            let mut acc = x * 0.0;
            let mut a = 0;
            for i in 0..8 {
                if {
                    a += i;
                    a % 3 == 0
                } {
                    acc += x;
                } else if {
                    a *= 2;
                    a > 40
                } {
                    acc += x * 2.0;
                    a -= 30;
                } else if {
                    a -= 1;
                    a % 2 == 0
                } {
                    acc += x * 3.0;
                } else {
                    acc -= x;
                }
            }
            store(out, acc + x * (a as f32));
        }

        #[entry]
        pub fn guards(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
            let x = load(x);
            let mut acc = x * 0.0;
            let mut a = 0;
            for i in 0..8 {
                let step = match i % 4 {
                    0 => x,
                    n if {
                        a += n;
                        a > 5
                    } =>
                    {
                        a -= 4;
                        x * 2.0
                    }
                    _ if {
                        a *= 2;
                        a % 3 == 0
                    } =>
                    {
                        x * 3.0
                    }
                    _ => x * -1.0,
                };
                acc += step;
            }
            store(out, acc + x * (a as f32));
        }

        #[entry]
        pub fn known<const R: usize>(x: &Vmem<f32, R, 128>, out: &mut Vmem<f32, R, 128>) {
            let x = load(x);
            let mut acc = x * 0.0;
            let mut a = 0;
            for i in 0..4 {
                if {
                    a += i;
                    R > 8
                } {
                    acc += x;
                } else if {
                    a += 1;
                    i > 1
                } {
                    acc -= x;
                }
            }
            store(out, acc + x * (a as f32));
        }
    }

    pub mod mirror {
        pub fn condition(x: f64) -> f64 {
            let mut acc = 0.0;
            let mut a = 0;
            for _ in 0..6 {
                if {
                    a += 1;
                    a > 3
                } {
                    acc += x;
                } else {
                    acc -= x * 0.5;
                }
            }
            acc + x * f64::from(a)
        }

        pub fn chain(x: f64) -> f64 {
            let mut acc = 0.0;
            let mut a = 0;
            for i in 0..8 {
                if {
                    a += i;
                    a % 3 == 0
                } {
                    acc += x;
                } else if {
                    a *= 2;
                    a > 40
                } {
                    acc += x * 2.0;
                    a -= 30;
                } else if {
                    a -= 1;
                    a % 2 == 0
                } {
                    acc += x * 3.0;
                } else {
                    acc -= x;
                }
            }
            acc + x * f64::from(a)
        }

        pub fn guards(x: f64) -> f64 {
            let mut acc = 0.0;
            let mut a = 0;
            for i in 0..8 {
                let step = match i % 4 {
                    0 => x,
                    n if {
                        a += n;
                        a > 5
                    } =>
                    {
                        a -= 4;
                        x * 2.0
                    }
                    _ if {
                        a *= 2;
                        a % 3 == 0
                    } =>
                    {
                        x * 3.0
                    }
                    _ => -x,
                };
                acc += step;
            }
            acc + x * f64::from(a)
        }

        pub fn known(rows: usize, x: f64) -> f64 {
            let mut acc = 0.0;
            let mut a = 0;
            for i in 0..4 {
                if {
                    a += i;
                    rows > 8
                } {
                    acc += x;
                } else if {
                    a += 1;
                    i > 1
                } {
                    acc -= x;
                }
            }
            acc + x * f64::from(a)
        }
    }
}

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

/// The uniform value of the one output of `kernel` for the input `x`.
fn output(
    kernel: &tpu_dsl::Kernel,
    x: f64,
) -> std::result::Result<f64, Box<dyn std::error::Error>> {
    let mosaic = tpu_runtime::lower(kernel, Default::default())?.mosaic;
    let values = uniform::run(&mosaic, &[x]);
    values[kernel.inputs().len()].ok_or_else(|| "the output was not written".into())
}

fn mosaic(kernel: &tpu_dsl::Kernel) -> std::result::Result<String, Box<dyn std::error::Error>> {
    Ok(tpu_runtime::lower(kernel, Default::default())?.mosaic)
}

#[test]
fn loops_carry_tiles_and_scalars_through_if_else_chains() -> Result {
    let kernel = flow::alternating()?;
    let ir = mosaic(&kernel)?;
    assert_eq!(ir.matches("scf.for\"").count(), 1);
    assert_eq!(ir.matches("scf.if\"").count(), 3);
    for x in [-2.0, 1.0, 3.0] {
        assert_eq!(output(&kernel, x)?, 45.0 * x);
    }
    Ok(())
}

#[test]
fn match_arms_test_literals_alternatives_ranges_and_guards() -> Result {
    let kernel = flow::matched()?;
    for x in [-1.0, 2.0] {
        assert_eq!(output(&kernel, x)?, 20.0 * x);
    }
    Ok(())
}

#[test]
fn nested_loops_read_the_outer_index_and_step_by_is_honored() -> Result {
    let nested = flow::nested()?;
    assert_eq!(mosaic(&nested)?.matches("scf.for\"").count(), 2);
    assert_eq!(output(&nested, 1.0)?, 144.0);
    assert_eq!(output(&flow::stepped()?, 2.0)?, 24.0);
    Ok(())
}

#[test]
fn masks_select_and_extrema_are_elementwise() -> Result {
    let kernel = flow::clamped()?;
    for (x, expected) in [(-3.0, 0.0), (-1.0, -0.5), (-0.75, -0.5), (0.25, 0.25), (2.0, 1.0)] {
        assert_eq!(output(&kernel, x)?, expected, "x = {x}");
    }
    Ok(())
}

#[test]
fn conditions_known_when_building_pick_a_branch_without_scf_if() -> Result {
    for (kernel, factor) in [
        (flow::specialized::<8, 128>()?, 6.0),
        (flow::specialized::<16, 128>()?, 6.0),
        (flow::specialized::<32, 128>()?, 10.0),
        (flow::by_rows::<8>()?, 3.0),
        (flow::by_rows::<16>()?, 2.0),
        (flow::by_rows::<32>()?, 1.0),
    ] {
        assert!(!mosaic(&kernel)?.contains("scf.if"));
        assert_eq!(output(&kernel, 1.5)?, factor * 1.5);
    }
    Ok(())
}

#[test]
fn helpers_take_scalars_and_return_branch_values() -> Result {
    assert_eq!(output(&flow::weighted()?, 2.0)?, 10.0);
    let kernel = flow::integers()?;
    assert!(mosaic(&kernel)?.contains("arith.shli"));
    for x in [-3.0, 0.0, 5.0] {
        assert_eq!(output(&kernel, x)?, 16.0 * x - 1.0);
    }
    Ok(())
}

#[test]
fn stores_and_dmas_inside_regions() -> Result {
    assert_eq!(output(&flow::written_in_branches()?, 4.0)?, 5.0);
    let kernel = flow::chunks()?;
    let ir = mosaic(&kernel)?;
    assert_eq!(ir.matches("tpu.enqueue_dma").count(), 2);
    assert_eq!(output(&kernel, 3.0)?, 6.0);
    Ok(())
}

#[test]
fn the_readme_example_runs() -> Result {
    let kernel = flow::rounds::<16>()?;
    assert_eq!(output(&kernel, 1.0)?, 42.0);
    assert_eq!(output(&kernel, -2.0)?, -4.0);
    Ok(())
}

#[test]
fn helper_const_parameters_and_mixed_branch_values() -> Result {
    assert_eq!(output(&flow::mixed_branches::<8>()?, 1.0)?, 5.0 * 1024.0);
    assert_eq!(output(&flow::mixed_branches::<16>()?, 0.5)?, 5.0 * 1024.0);
    Ok(())
}

#[test]
fn assignments_in_conditions_and_guards_run_on_every_path_that_tests_them() -> Result {
    for x in [1.5, -2.0] {
        assert_eq!(output(&assigning::kernels::condition()?, x)?, assigning::mirror::condition(x));
        assert_eq!(output(&assigning::kernels::chain()?, x)?, assigning::mirror::chain(x));
        assert_eq!(output(&assigning::kernels::guards()?, x)?, assigning::mirror::guards(x));
        assert_eq!(output(&assigning::kernels::known::<8>()?, x)?, assigning::mirror::known(8, x));
        assert_eq!(
            output(&assigning::kernels::known::<16>()?, x)?,
            assigning::mirror::known(16, x)
        );
    }
    Ok(())
}
