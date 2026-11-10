//! Kiln kernels written as Rust functions. `#[tpu_kiln::flow]` writes Rust `for`, `while`, `if`
//! and `match` as regions of the kernel when they are marked `#[device]` (loops) or test a device
//! value (`Scalar<Mask>`, an integer computed on the TPU); anything else is ordinary Rust, run
//! while the kernel is built: a `for` over a slice or a range repeats its body, an `if` on a
//! `bool` or on a known scalar picks the code to record.
//!
//! `kiln_tour NAME [ACTIVATION]` prints the Mosaic of one kernel (`layers`, `loops`, `branches`,
//! `while`, `match`, `chunks`, `helpers`; the activation of `layers` is `identity`, `tanh` or
//! `gelu`); `kiln_tour --run` runs them all on a TPU and checks them against Rust.
use std::error::Error;

use tpu_kernel::Kernel;
use tpu_kiln::{DmaSem, Hbm, Int, VmemBuf};
use tpu_kiln::{Float, FloatDType, KilnError, Kx, Scalar, Signature, Spec, Tile, flow};
use tpu_types::HostArray;

/// An activation chosen when the kernel is built.
#[derive(Clone, Copy)]
enum Activation {
    Identity,
    Tanh,
    Gelu,
}

struct Affine {
    gain: f32,
    bias: f32,
}

impl Affine {
    fn apply<'c>(&self, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
        x * self.gain + self.bias
    }
}

/// A kernel `out = body(x)` over `f32[8, 128]`.
fn elementwise(
    name: &str,
    body: impl for<'c> FnOnce(Kx<'c>, Tile<'c, 2, Float>) -> Tile<'c, 2, Float>,
) -> Result<Kernel, KilnError> {
    let mut signature = Signature::new(name);
    let x = signature.input(Spec::new(FloatDType::F32, [8, 128]));
    let out = signature.output(Spec::new(FloatDType::F32, [8, 128]));
    signature.build(|kx, args| {
        let x = kx.open_in(args, x)?.load();
        kx.open_out(args, out)?.store(body(kx, x));
        Ok(())
    })
}

/// Ordinary Rust: a slice of layers and an enum, all known while building.
fn layers<'c>(
    x: Tile<'c, 2, Float>,
    activation: Activation,
    layers: &[Affine],
) -> Tile<'c, 2, Float> {
    let mut y = x;
    // Over a slice: one copy of the body per layer.
    for layer in layers {
        y = layer.apply(y);
        // On an enum: a Rust `match`, which picks the code to record.
        y = match activation {
            Activation::Identity => y,
            Activation::Tanh => y.tanh(),
            Activation::Gelu => {
                let inner = (y + y * y * y * 0.044715) * 0.797_884_6;
                y * 0.5 * (inner.tanh() + 1.0)
            }
        };
    }
    y
}

#[flow]
fn loops<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    // An `scf.for`: `i` is a `Scalar` on the TPU, and `acc`, assigned in the body, is carried
    // from one iteration to the next.
    #[device]
    for i in 0..4 {
        // Nested, with a bound that is the outer index.
        #[device]
        for j in 0..i {
            acc += x * (i * 10 + j).to_float();
        }
    }
    // A Rust loop: three copies of the body, `k` an `i32`.
    for k in 0..3 {
        acc += x * k as f32;
    }
    // A counter carried by a device loop starts as a `Scalar`.
    let mut count = kx.int(0);
    #[device]
    for i in (1..10).step_by(3) {
        count += i;
    }
    acc * count.to_float()
}

#[flow]
fn branches<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, double: bool) -> Tile<'c, 2, Float> {
    let mut acc = x;
    let mut odd = kx.int(0);
    #[device]
    for i in 0..6 {
        // `i % 2 == 0` is a mask scalar: an `scf.if` per test, whose arms yield `acc` and `odd`.
        if i % 2 == 0 {
            acc += x;
        } else if i == 3 {
            acc -= x * 2.0;
        } else {
            acc += x * 0.5;
            odd += 1;
        }
    }
    // An `if` with a value, on the TPU.
    let scaled = if odd > 1 { acc * 2.0 } else { acc };
    // `double` is a `bool`: no `scf.if`, the branch is chosen here.
    if double { scaled * 2.0 } else { scaled }
}

#[flow]
fn halving<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>, limit: i32) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    let mut i = kx.int(0);
    // An `scf.while`: the test runs on the TPU before each iteration.
    #[device]
    while i * i < limit {
        acc += x;
        i += 1;
    }
    // A Rust loop, run while the kernel is built.
    let mut scale = 1.0;
    while scale < 10.0 {
        scale *= 2.0;
    }
    acc * scale
}

#[flow]
fn matching<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let _ = kx;
    let mut acc = x * 0.0;
    #[device]
    for i in 0..=7 {
        // On a device integer: a chain of `scf.if`.
        let step = match i {
            0 => x,
            1 | 2 => x * 2.0,
            3..=5 => x * 3.0,
            n if n > 6 => x * n.to_float(),
            _ => -x,
        };
        acc += step;
    }
    acc
}

/// `x^n`. A `#[flow]` helper is rewritten like a kernel's body: with `n` computed on the TPU,
/// its `for` is an `scf.for` and its `if` an `scf.if`, recorded where it is called.
#[flow]
fn power<'c>(x: Tile<'c, 2, Float>, n: Scalar<'c, Int>) -> Tile<'c, 2, Float> {
    let mut y = x;
    #[device]
    for _ in 1..n {
        y *= x;
    }
    if n == 0 { x * 0.0 + 1.0 } else { y }
}

#[flow]
fn helpers<'c>(kx: Kx<'c>, x: Tile<'c, 2, Float>) -> Tile<'c, 2, Float> {
    let mut acc = x * 0.0;
    // 1 + x + x^2 + x^3: the helper's loop nests in this one.
    #[device]
    for i in 0..4 {
        acc += power(x, i);
    }
    // A known `n`: its `if` is decided while building.
    acc += power(x, kx.int(2));
    acc
}

/// DMAs in a device loop: each iteration copies in, scales, copies out.
#[flow]
fn scale_chunks<'c>(
    kx: Kx<'c>,
    x: &Hbm<'c, 2, Float>,
    out: &Hbm<'c, 2, Float>,
    buffer: &mut VmemBuf<'c, 2, Float>,
    semaphore: &mut DmaSem<'c>,
) {
    let _ = kx;
    #[device]
    for i in 0..3 {
        buffer.copy_in(&x.all(), semaphore).wait();
        let scaled = buffer.load() * (i + 1).to_float();
        buffer.store(scaled);
        buffer.copy_out(&out.all(), semaphore).wait();
    }
}

fn chunks() -> Result<Kernel, KilnError> {
    let mut signature = Signature::new("chunks");
    let x = signature.input_hbm(Spec::new(FloatDType::F32, [8, 128]));
    let out = signature.output_hbm(Spec::new(FloatDType::F32, [8, 128]));
    let buffer = signature.scratch_vmem(Spec::new(FloatDType::F32, [8, 128]));
    let semaphore = signature.scratch_dma_semaphore();
    signature.build(|kx, args| {
        let (x, out) = (kx.open_hbm_in(args, x)?, kx.open_hbm_out(args, out)?);
        let mut buffer = kx.open_scratch_vmem(args, buffer)?;
        let mut semaphore = kx.open_scratch_semaphore(args, semaphore)?;
        scale_chunks(kx, &x, &out, &mut buffer, &mut semaphore);
        Ok(())
    })
}

fn gelu(x: f32) -> f32 {
    let inner = (x + x * x * x * 0.044715) * 0.797_884_6;
    x * 0.5 * (inner.tanh() + 1.0)
}

/// Each kernel with the function of `x` it computes elementwise.
type Case = (&'static str, Kernel, fn(f32) -> f32);

fn cases(activation: Activation) -> Result<Vec<Case>, KilnError> {
    let net = [Affine { gain: 2.0, bias: 1.0 }, Affine { gain: 0.5, bias: -1.0 }];
    let expected: fn(f32) -> f32 = match activation {
        Activation::Identity => |x| 0.5 * (2.0 * x + 1.0) - 1.0,
        Activation::Tanh => |x| (0.5 * (2.0 * x + 1.0).tanh() - 1.0).tanh(),
        Activation::Gelu => |x| gelu(0.5 * gelu(2.0 * x + 1.0) - 1.0),
    };
    Ok(vec![
        ("layers", elementwise("layers", |_, x| layers(x, activation, &net))?, expected),
        ("loops", elementwise("loops", loops)?, |x| 1764.0 * x),
        ("branches", elementwise("branches", |kx, x| branches(kx, x, true))?, |x| 12.0 * x),
        ("while", elementwise("while_loop", |kx, x| halving(kx, x, 50))?, |x| 128.0 * x),
        ("match", elementwise("matching", matching)?, |x| 20.0 * x),
        ("chunks", chunks()?, |x| 3.0 * x),
        ("helpers", elementwise("helpers", helpers)?, |x| 1.0 + x + 2.0 * x * x + x * x * x),
    ])
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let arg = args.next().unwrap_or_else(|| "loops".to_owned());
    let activation = match args.next().as_deref() {
        None | Some("gelu") => Activation::Gelu,
        Some("tanh") => Activation::Tanh,
        Some("identity") => Activation::Identity,
        Some(other) => return Err(format!("unknown activation {other}").into()),
    };
    let cases = cases(activation)?;
    if arg != "--run" {
        let (_, kernel, _) = cases
            .iter()
            .find(|(name, ..)| *name == arg)
            .ok_or_else(|| format!("unknown kernel {arg}"))?;
        print!("{}", tpu_runtime::lower(kernel, Default::default())?.mosaic);
        return Ok(());
    }
    let runtime = tpu_runtime::Runtime::from_env()?;
    let x: Vec<f32> = (0..1024).map(|i| ((i % 17) as f32 - 8.0) / 4.0).collect();
    for (name, kernel, expected) in &cases {
        let out = runtime.compile(kernel)?.run(&[HostArray::f32([8, 128], &x)?])?;
        let out = out.first().ok_or("no output")?.to_f32()?;
        for (x, y) in x.iter().zip(&out) {
            let want = expected(*x);
            // The TPU's `tanh` is off by about 4e-5 (reference/README.md), twice in `layers`.
            if (y - want).abs() > 1e-4 * want.abs().max(1.0) {
                return Err(format!("{name}: f({x}) = {y}, expected {want}").into());
            }
        }
        println!("{name}: correct");
    }
    Ok(())
}
