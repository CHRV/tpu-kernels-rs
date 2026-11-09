//! Kiln kernels written as Rust functions. `#[kiln::kernel]` turns the
//! operand parameters (`&Input`, `&mut Output`, `&HbmInput`...) into the
//! kernel's operands; the other parameters, such as `activation` below,
//! stay parameters of the function, which returns the kernel.
//!
//! In the body, `for` over a range and `while` are loops on the TPU
//! (`scf.for`, `scf.while`) unless marked `#[unroll]`, which repeats the
//! body while the kernel is built. `if` and `match` follow the type of
//! their condition: a `bool` picks the branch while the kernel is built, a
//! `Scalar<bool>` computed on the TPU gives an `scf.if`.
//!
//! `kiln_tour NAME [ACTIVATION]` prints the Mosaic of one kernel (`layers`,
//! `loops`, `branches`, `while`, `match`, `chunks`, `helpers`; the activation of
//! `layers` is `identity`, `tanh` or `gelu`); `kiln_tour --run` runs them
//! all on a TPU and checks them against Rust.
use std::error::Error;

use tpu_dsl::kiln::{self, Scalar, Tile};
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
    fn apply<'k, const R: usize, const C: usize>(
        &self,
        x: Tile<'k, f32, R, C>,
    ) -> Tile<'k, f32, R, C> {
        x * self.gain + self.bias
    }
}

/// Ordinary Rust: a slice of layers and an enum, all known while building.
#[kiln::kernel]
fn layers(
    x: &Input<f32, 8, 128>,
    out: &mut Output<f32, 8, 128>,
    activation: Activation,
    layers: &[Affine],
) {
    let mut y = x.load();
    // Over a slice: unrolled, one copy of the body per layer.
    #[unroll]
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
    out.store(y)?;
}

#[kiln::kernel]
fn loops(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    // An `scf.for`: `i` is a `Scalar<i32>` on the TPU, and `acc`, assigned
    // in the body, is carried from one iteration to the next.
    for i in 0..4 {
        // Nested, with a bound that is the outer index.
        for j in 0..i {
            acc += x * (i * 10 + j).to_f32();
        }
    }
    // Unrolled: three copies of the body, `k` an `i32`.
    #[unroll]
    for k in 0..3 {
        acc += x * k as f32;
    }
    // A counter carried by a device loop starts as a `Scalar`.
    let mut count = Scalar::from(0);
    for i in (1..10).step_by(3) {
        count += i;
    }
    out.store(acc * count.to_f32())?;
}

#[kiln::kernel]
fn branches(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>, double: bool) {
    let x = x.load();
    let mut acc = x;
    let mut odd = Scalar::from(0);
    for i in 0..6 {
        // `i % 2 == 0` is a `Scalar<bool>`: an `scf.if` per test, whose
        // arms yield `acc` and `odd`.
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
    let y = if double { scaled * 2.0 } else { scaled };
    out.store(y)?;
}

#[kiln::kernel(name = "while_loop")]
fn halving(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>, limit: i32) {
    let x = x.load();
    let mut acc = x * 0.0;
    let mut i = Scalar::from(0);
    // An `scf.while`: the test runs on the TPU before each iteration.
    while i * i < limit {
        acc += x;
        i += 1;
    }
    // Unrolled: a Rust loop, run while the kernel is built.
    let mut scale = 1.0;
    #[unroll]
    while scale < 10.0 {
        scale *= 2.0;
    }
    out.store(acc * scale)?;
}

#[kiln::kernel]
fn matching(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    for i in 0..=7 {
        // On a device integer: a chain of `scf.if`.
        let step = match i {
            0 => x,
            1 | 2 => x * 2.0,
            3..=5 => x * 3.0,
            n if n > 6 => x * n.to_f32(),
            _ => -x,
        };
        acc += step;
    }
    out.store(acc)?;
}

/// `x^n`. `#[kiln::function]` rewrites a helper's body like a kernel's:
/// with `n` computed on the TPU, its `for` is an `scf.for` and its `if` an
/// `scf.if`, recorded where it is called. It returns a `kiln::Result`.
#[kiln::function]
fn power<'k>(x: Tile<'k, f32, 8, 128>, n: Scalar<'k, i32>) -> kiln::Result<Tile<'k, f32, 8, 128>> {
    let mut y = x;
    for _ in 1..n {
        y *= x;
    }
    Ok(if n == 0 { x * 0.0 + 1.0 } else { y })
}

#[kiln::kernel]
fn helpers(x: &Input<f32, 8, 128>, out: &mut Output<f32, 8, 128>) {
    let x = x.load();
    let mut acc = x * 0.0;
    // 1 + x + x^2 + x^3: the helper's loop nests in this one.
    for i in 0..4 {
        acc += power(x, i)?;
    }
    // A known `n`: its `if` is decided while building.
    acc += power(x, Scalar::from(2))?;
    out.store(acc)?;
}

/// DMAs in a device loop: each iteration copies in, scales, copies out.
#[kiln::kernel]
fn chunks(x: &HbmInput<f32, 8, 128>, out: &mut HbmOutput<f32, 8, 128>, s: &Scope) {
    for i in 0..3 {
        let (mut buffer, semaphore) = kiln::copy_in(x, s.vmem()?, s.semaphore())?.wait()?;
        let scaled = buffer.load()? * (i + 1).to_f32();
        buffer.store(scaled)?;
        let _ = kiln::copy_out(buffer, out, semaphore)?.wait()?;
    }
}

fn gelu(x: f32) -> f32 {
    let inner = (x + x * x * x * 0.044715) * 0.797_884_6;
    x * 0.5 * (inner.tanh() + 1.0)
}

/// Each kernel with the function of `x` it computes elementwise.
type Case = (&'static str, kiln::Kernel, fn(f32) -> f32);

fn cases(activation: Activation) -> kiln::Result<Vec<Case>> {
    let net = [Affine { gain: 2.0, bias: 1.0 }, Affine { gain: 0.5, bias: -1.0 }];
    let expected: fn(f32) -> f32 = match activation {
        Activation::Identity => |x| 0.5 * (2.0 * x + 1.0) - 1.0,
        Activation::Tanh => |x| (0.5 * (2.0 * x + 1.0).tanh() - 1.0).tanh(),
        Activation::Gelu => |x| gelu(0.5 * gelu(2.0 * x + 1.0) - 1.0),
    };
    Ok(vec![
        ("layers", layers(activation, &net)?, expected),
        ("loops", loops()?, |x| 1764.0 * x),
        ("branches", branches(true)?, |x| 12.0 * x),
        ("while", halving(50)?, |x| 128.0 * x),
        ("match", matching()?, |x| 20.0 * x),
        ("chunks", chunks()?, |x| 3.0 * x),
        ("helpers", helpers()?, |x| 1.0 + x + 2.0 * x * x + x * x * x),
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
            // The TPU's `tanh` is off by about 4e-5 (reference/README.md), twice
            // in `layers`.
            if (y - want).abs() > 1e-4 * want.abs().max(1.0) {
                return Err(format!("{name}: f({x}) = {y}, expected {want}").into());
            }
        }
        println!("{name}: correct");
    }
    Ok(())
}
