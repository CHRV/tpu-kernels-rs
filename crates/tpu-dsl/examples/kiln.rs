//! Kiln kernels: `#[kiln::kernel]` functions whose operand parameters are
//! the kernel's operands, and ordinary Rust helpers on tiles.
use std::error::Error;

use tpu_dsl::kiln::{self, Bf16, Float, Tile};
use tpu_types::HostArray;

fn affine<'k, T: Float, const R: usize, const C: usize>(
    x: Tile<'k, T, R, C>,
    gain: f32,
    bias: f32,
) -> Tile<'k, T, R, C> {
    let mut y = x;
    y *= gain;
    y += bias;
    y
}

fn integer_work<'k>(x: Tile<'k, f32, 16, 128>) -> Tile<'k, i32, 16, 128> {
    let narrow = x.cast::<i8>();
    // Exact widening uses the standard From/Into traits.
    let mut y: Tile<'k, i32, 16, 128> = narrow.into();
    let old = y;
    y = old + 10;
    y %= 7;
    y <<= 1;
    y |= 3;
    y ^= 1;
    y &= 31;
    y >>= 1;
    y
}

#[kiln::kernel(name = "rust_kiln")]
fn vmem(input: &Input<f32, 16, 128>, out: &mut Output<f32, 16, 128>) {
    let mut y = input.load();
    // Unrolled: the body is recorded twice.
    #[unroll]
    for _ in 0..2 {
        y = affine(y, 2.0, 1.0);
    }
    out.store(y)?;
}

#[kiln::kernel(name = "rust_kiln")]
fn dma(source: &HbmInput<f32, 16, 128>, out: &mut HbmOutput<f32, 16, 128>, s: &Scope) {
    let incoming = kiln::copy_in(source, s.vmem()?, s.semaphore())?;
    let (mut buffer, semaphore) = incoming.wait()?;
    let y = affine(buffer.load()?, 2.0, 1.0);
    buffer.store(y)?;
    let outgoing = kiln::copy_out(buffer, out, semaphore)?;
    let (_buffer, _semaphore) = outgoing.wait()?;
}

#[kiln::kernel(name = "rust_kiln")]
fn integers(input: &Input<f32, 16, 128>, out: &mut Output<i32, 16, 128>) {
    out.store(integer_work(input.load()))?;
}

#[kiln::kernel(name = "rust_kiln")]
fn convert(input: &Input<Bf16, 16, 128>, out: &mut Output<f32, 16, 128>) {
    let x: Tile<'_, f32, 16, 128> = input.load().into();
    out.store(affine(x, 2.0, 1.0))?;
}

#[kiln::kernel(name = "rust_kiln")]
fn mxu(a: &Input<Bf16, 128, 128>, b: &Input<Bf16, 128, 128>, out: &mut Output<f32, 128, 128>) {
    out.store(kiln::dot(a.load(), b.load()))?;
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let modes = ["--dma", "--integers", "--convert", "--mxu"];
    if args.iter().any(|a| a != "--run" && !modes.contains(&a.as_str()))
        || args.iter().filter(|a| modes.contains(&a.as_str())).count() > 1
    {
        return Err("usage: kiln [--dma | --integers | --convert | --mxu] [--run]".into());
    }
    let dma_mode = args.iter().any(|a| a == "--dma");
    let ints = args.iter().any(|a| a == "--integers");
    let convert_mode = args.iter().any(|a| a == "--convert");
    let mxu_mode = args.iter().any(|a| a == "--mxu");
    let kernel = if mxu_mode {
        mxu()?
    } else if dma_mode {
        dma()?
    } else if ints {
        integers()?
    } else if convert_mode {
        convert()?
    } else {
        vmem()?
    };
    if !args.iter().any(|a| a == "--run") {
        print!("{}", tpu_runtime::lower(&kernel, Default::default())?.mosaic);
        return Ok(());
    }
    let runtime = tpu_runtime::Runtime::from_env()?;
    let executable = runtime.compile(&kernel)?;
    if mxu_mode {
        let a: Vec<f32> = (0..16384).map(|i| (i % 5) as f32 - 2.0).collect();
        let b: Vec<f32> = (0..16384).map(|i| (i % 7) as f32 - 3.0).collect();
        let out = executable
            .run(&[HostArray::bf16([128, 128], &a)?, HostArray::bf16([128, 128], &b)?])?;
        let actual = out[0].to_f32()?;
        for r in 0..128 {
            for c in 0..128 {
                let expected: f32 = (0..128).map(|k| a[r * 128 + k] * b[k * 128 + c]).sum();
                if actual[r * 128 + c] != expected {
                    return Err("unexpected MXU output".into());
                }
            }
        }
    } else {
        let x: Vec<f32> = (0..2048).map(|i| (i % 17) as f32 - 8.0).collect();
        let input = if convert_mode {
            HostArray::bf16([16, 128], &x)?
        } else {
            HostArray::f32([16, 128], &x)?
        };
        let out = executable.run(&[input])?;
        if ints {
            let expected: Vec<i32> = x
                .iter()
                .map(|x| {
                    let mut y = i32::from(*x as i8) + 10;
                    y %= 7;
                    y <<= 1;
                    y |= 3;
                    y ^= 1;
                    y &= 31;
                    y >>= 1;
                    y
                })
                .collect();
            if out[0].to_s32()? != expected {
                return Err("unexpected integer output".into());
            }
        } else {
            let expected: Vec<f32> = x
                .iter()
                .map(|x| {
                    if dma_mode || convert_mode {
                        2.0 * x + 1.0
                    } else {
                        2.0 * (2.0 * x + 1.0) + 1.0
                    }
                })
                .collect();
            if out[0].to_f32()? != expected {
                return Err("unexpected float output".into());
            }
        }
    }
    println!("Rust Kiln: correct");
    Ok(())
}
