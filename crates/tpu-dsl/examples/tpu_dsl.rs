//! Typed Rust device functions and explicit TPU memory transfers.
use std::error::Error;
use tpu_types::HostArray;

#[tpu_dsl::module]
mod kernels {
    use tpu_dsl::device::*;

    fn twice<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T, R, C>) -> Tile<T, R, C> {
        x + x
    }

    fn square_twice<T: Arithmetic, const R: usize, const C: usize>(
        x: Tile<T, R, C>,
    ) -> Tile<T, R, C> {
        let y = twice(x);
        y * y
    }

    fn four<T: Arithmetic, const R: usize, const C: usize>(x: Tile<T, R, C>) -> Tile<T, R, C> {
        let mut sum = x;
        for _ in 0..3 {
            sum += x;
        }
        sum
    }

    #[entry]
    pub fn repeated(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        store(out, four(load(x)));
    }

    #[entry]
    pub fn literals<T: Float, const R: usize, const C: usize>(
        x: &Vmem<T, R, C>,
        out: &mut Vmem<T, R, C>,
    ) {
        let mut y = 2.0 * load(x) - 3.0;
        y += -1.25;
        y *= 2.0;
        store(out, 10.0 - y);
    }

    #[entry]
    pub fn via_vmem<T: Arithmetic, const R: usize, const C: usize>(
        x: &Vmem<T, R, C>,
        out: &mut Vmem<T, R, C>,
    ) {
        store(out, square_twice(load(x)));
    }

    #[entry]
    pub fn via_hbm<T: Arithmetic, const R: usize, const C: usize>(
        x: &Hbm<T, R, C>,
        out: &mut Hbm<T, R, C>,
    ) {
        let buffer = vmem::<T, R, C>();
        let semaphore = semaphore();
        let incoming = copy_in(x, buffer, semaphore);
        let (mut buffer, semaphore) = wait(incoming);
        let value = square_twice(load(&buffer));
        store(&mut buffer, value);
        let outgoing = copy_out(buffer, out, semaphore);
        let (_buffer, _semaphore) = wait(outgoing);
    }

    /// A leaky clamp, then rounds of an update that depends on the round.
    #[entry]
    pub fn control<const STEPS: usize>(x: &Vmem<f32, 16, 128>, out: &mut Vmem<f32, 16, 128>) {
        let x = load(x);
        let mut y = select(x.lt(0.0), x * 0.25, x);
        for i in 0..STEPS as i32 {
            y = match i % 3 {
                0 => y + x,
                1 => y * 0.5,
                _ => {
                    if i > 4 {
                        y - 1.0
                    } else {
                        y.max(0.0)
                    }
                }
            };
        }
        store(out, y);
    }

    #[entry]
    pub fn mxu<const M: usize, const K: usize, const N: usize>(
        a: &Vmem<Bf16, M, K>,
        b: &Vmem<Bf16, K, N>,
        out: &mut Vmem<f32, M, N>,
    ) {
        store(out, dot(load(a), load(b)));
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.iter().any(|a| {
        !["--run", "--hbm", "--mxu", "--loop", "--literal", "--control"].contains(&a.as_str())
    }) {
        return Err(
            "usage: tpu_dsl [--hbm | --mxu | --loop | --literal | --control] [--run]".into()
        );
    }
    if args
        .iter()
        .filter(|a| ["--hbm", "--mxu", "--loop", "--literal", "--control"].contains(&a.as_str()))
        .count()
        > 1
    {
        return Err("choose one of --hbm, --mxu, --loop, --literal and --control".into());
    }
    let mxu = args.iter().any(|a| a == "--mxu");
    let repeated = args.iter().any(|a| a == "--loop");
    let literal = args.iter().any(|a| a == "--literal");
    let control = args.iter().any(|a| a == "--control");
    let kernel = if mxu {
        kernels::mxu::<128, 128, 128>()?
    } else if args.iter().any(|a| a == "--hbm") {
        kernels::via_hbm::<f32, 16, 128>()?
    } else if repeated {
        kernels::repeated()?
    } else if literal {
        kernels::literals::<f32, 16, 128>()?
    } else if control {
        kernels::control::<7>()?
    } else {
        kernels::via_vmem::<f32, 16, 128>()?
    };
    if !args.iter().any(|a| a == "--run") {
        print!("{}", tpu_runtime::lower(&kernel, Default::default())?.mosaic);
        return Ok(());
    }
    if mxu {
        return Err("the MXU example currently emits only; numerical checks use the runtime matmul examples".into());
    }
    let data: Vec<f32> = (0..2048).map(|i| (i % 17) as f32 - 8.0).collect();
    let expected: Vec<_> = data
        .iter()
        .map(|x| {
            if repeated {
                (x + x) + x + x
            } else if control {
                control_reference(*x, 7)
            } else if literal {
                10.0 - ((2.0 * x - 3.0) - 1.25) * 2.0
            } else {
                (x + x) * (x + x)
            }
        })
        .collect();
    let runtime = tpu_runtime::Runtime::from_env()?;
    let result = runtime.compile(&kernel)?.run(&[HostArray::f32([16, 128], &data)?])?;
    if result[0].to_f32()? != expected {
        return Err("TPU result differs from the f32 reference".into());
    }
    println!("{}: correct", kernel.name());
    Ok(())
}

/// The `control` kernel on one element, rounded as the TPU rounds `f32`.
fn control_reference(x: f32, steps: i32) -> f32 {
    let mut y = if x < 0.0 { x * 0.25 } else { x };
    for i in 0..steps {
        y = match i % 3 {
            0 => y + x,
            1 => y * 0.5,
            _ if i > 4 => y - 1.0,
            _ => y.max(0.0),
        };
    }
    y
}
