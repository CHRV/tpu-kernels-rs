//! Typed Kiln kernels: operands declared by a `Signature`, ordinary Rust helpers on tiles.
//!
//! `kiln [--dma | --integers | --convert | --mxu] [--run]` prints the Mosaic of one kernel, or
//! with `--run` runs it on a TPU and checks it against Rust.
use std::error::Error;

use tpu_kernel::Kernel;
use tpu_kiln::{Float, FloatDType, IntDType, KilnError, Signature, Spec, Tile};
use tpu_types::HostArray;

fn affine<'c>(x: Tile<'c, 2, Float>, gain: f32, bias: f32) -> Tile<'c, 2, Float> {
    let mut y = x;
    y *= gain;
    y += bias;
    y
}

fn integer_work<'c>(x: Tile<'c, 2, Float>) -> Tile<'c, 2, tpu_kiln::Int> {
    let narrow = x.cast(IntDType::S8);
    // Exact widening.
    let mut y = narrow.cast(IntDType::S32);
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

fn vmem() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("rust_kiln");
    let input = signature.input(Spec::new(FloatDType::F32, [16, 128]));
    let out = signature.output(Spec::new(FloatDType::F32, [16, 128]));
    signature.build(|kx, args| {
        let mut y = kx.open_in(args, input)?.load();
        // Repeated while the kernel is built: the body is recorded twice.
        for _ in 0..2 {
            y = affine(y, 2.0, 1.0);
        }
        kx.open_out(args, out)?.store(y);
        Ok(())
    })
}

fn dma() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("rust_kiln");
    let source = signature.input_hbm(Spec::new(FloatDType::F32, [16, 128]));
    let out = signature.output_hbm(Spec::new(FloatDType::F32, [16, 128]));
    let buffer = signature.scratch_vmem(Spec::new(FloatDType::F32, [16, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    signature.build(|kx, args| {
        let (source, out) = (kx.open_hbm_in(args, source)?, kx.open_hbm_out(args, out)?);
        let mut buffer = kx.open_scratch_vmem(args, buffer)?;
        let mut semaphore = kx.open_scratch_semaphore(args, semaphore)?;
        buffer.copy_in(&source.all(), &mut semaphore).wait();
        let y = affine(buffer.load(), 2.0, 1.0);
        buffer.store(y);
        buffer.copy_out(&out.all(), &mut semaphore).wait();
        Ok(())
    })
}

fn integers() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("rust_kiln");
    let input = signature.input(Spec::new(FloatDType::F32, [16, 128]));
    let out = signature.output(Spec::new(IntDType::S32, [16, 128]));
    signature.build(|kx, args| {
        let y = integer_work(kx.open_in(args, input)?.load());
        kx.open_out(args, out)?.store(y);
        Ok(())
    })
}

fn convert() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("rust_kiln");
    let input = signature.input(Spec::new(FloatDType::BF16, [16, 128]));
    let out = signature.output(Spec::new(FloatDType::F32, [16, 128]));
    signature.build(|kx, args| {
        let x = kx.open_in(args, input)?.load().cast(FloatDType::F32);
        kx.open_out(args, out)?.store(affine(x, 2.0, 1.0));
        Ok(())
    })
}

fn mxu() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("rust_kiln");
    let a = signature.input(Spec::new(FloatDType::BF16, [128, 128]));
    let b = signature.input(Spec::new(FloatDType::BF16, [128, 128]));
    let out = signature.output(Spec::new(FloatDType::F32, [128, 128]));
    signature.build(|kx, args| {
        let (a, b) = (kx.open_in(args, a)?.load(), kx.open_in(args, b)?.load());
        kx.open_out(args, out)?.store(a.dot(b));
        Ok(())
    })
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
