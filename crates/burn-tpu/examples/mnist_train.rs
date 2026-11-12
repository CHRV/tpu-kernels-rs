//! MNIST training at the backend-operation level, with autodiff.
//!
//! The network is Burn's MNIST example (two convolution blocks with batch
//! norm, ReLU and max pooling, dropout, three linear layers with GELU), and
//! every operation is a backend call (`B::conv2d`, `B::float_matmul`, ...),
//! not a `Tensor` method, so the same code runs on any
//! `Autodiff<B: Backend>`: `Autodiff<Flex>` (CPU), `Autodiff<Tpu>` on a TPU,
//! or on [`TpuDevice::Check`], which builds and keeps the programs.
//!
//! Usage: `mnist_train [--backend flex|tpu|check] [--steps N] [--batch B]
//! [--eval N]`. Reads the IDX files of `~/.cache/burn-dataset/mnist`.
//!
//! Parameters are kept as inner (non-autodiff) tensors. Each step lifts them
//! into the autodiff graph, runs the forward pass and [`AutodiffBackend::backward`],
//! and updates the inner tensors with Adam written in the inner backend.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn_autodiff::Autodiff;
use burn_backend::{
    AutodiffBackend, Backend, Distribution, FloatDType, Shape, TensorData, TensorMetadata,
    ops::{ConvOptions, FloatTensorOps},
    tensor::FloatTensor,
};
use burn_tpu::{TpuDevice, take_checked_programs};

// `ready` and `verify` are the tests' own.
#[path = "../tests/common/mod.rs"]
mod common;

use common::ready;

/// Burn's normalization constants for MNIST (its `data.rs`).
const MEAN: f32 = 0.1307;
const STD: f32 = 0.3081;
/// Dropout probability of the two fully connected hidden layers.
const DROPOUT: f32 = 0.25;
/// Burn's batch norm momentum (`running = 0.9 running + 0.1 batch`).
const BN_MOMENTUM: f32 = 0.1;
const BN_EPS: f64 = 1e-5;
const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPS: f32 = 1e-8;
/// Burn's example: the learning rate starts at `1e-2`, warms up over 2000
/// steps and decays linearly to `1e-6` over 10000 steps. This approximates
/// its composed scheduler (cosine and warmup multiplied together).
const LR_PEAK: f64 = 1e-2;
const LR_WARMUP: f64 = 2000.0;
const LR_DECAY_STEPS: f64 = 10000.0;
const LR_FINAL_RATIO: f64 = 1e-4;
const PRINT_EVERY: usize = 10;

/// Parameter order: `(name, shape, fan_in)`. Weights are He-uniform
/// (`bound = sqrt(6 / fan_in)`), biases uniform in `1 / sqrt(fan_in)` (the
/// usual PyTorch scale), batch norm scales 1 and shifts 0.
const PARAMS: [(&str, &[usize], usize); 14] = [
    ("conv1.w", &[64, 1, 3, 3], 9),
    ("conv1.b", &[64], 9),
    ("bn1.gamma", &[1, 64, 1, 1], 0),
    ("bn1.beta", &[1, 64, 1, 1], 0),
    ("conv2.w", &[64, 64, 3, 3], 576),
    ("conv2.b", &[64], 576),
    ("bn2.gamma", &[1, 64, 1, 1], 0),
    ("bn2.beta", &[1, 64, 1, 1], 0),
    ("fc1.w", &[1600, 128], 1600),
    ("fc1.b", &[128], 1600),
    ("fc2.w", &[128, 128], 128),
    ("fc2.b", &[128], 128),
    ("fc3.w", &[128, 10], 128),
    ("fc3.b", &[10], 128),
];
const CONV1_W: usize = 0;
const BN1_BETA: usize = 3;
const CONV2_W: usize = 4;
const BN2_BETA: usize = 7;
const FC1_W: usize = 8;
const FC1_B: usize = 9;
const FC2_W: usize = 10;
const FC2_B: usize = 11;
const FC3_W: usize = 12;
const FC3_B: usize = 13;

type Inner<B> = <B as AutodiffBackend>::InnerBackend;

/// Parameters, Adam moments and batch norm running statistics, all as inner
/// tensors.
struct Net<B: AutodiffBackend> {
    params: Vec<FloatTensor<Inner<B>>>,
    first_moment: Vec<FloatTensor<Inner<B>>>,
    second_moment: Vec<FloatTensor<Inner<B>>>,
    running: Vec<FloatTensor<Inner<B>>>,
}

/// Uniform values in `[-bound, bound]` of `shape`, from the backend's seeded
/// generator.
fn uniform<I: Backend>(shape: &[usize], bound: f64, device: &I::Device) -> FloatTensor<I> {
    I::float_random(
        Shape::from(shape.to_vec()),
        Distribution::Uniform(-bound, bound),
        device,
        FloatDType::F32,
    )
}

/// A tensor of `shape` filled with `value`.
fn filled<I: Backend>(shape: &[usize], value: f32, device: &I::Device) -> FloatTensor<I> {
    I::float_full(Shape::from(shape.to_vec()), value.into(), device, FloatDType::F32)
}

impl<B: AutodiffBackend> Net<B> {
    fn new(device: &B::Device) -> Self {
        let params = PARAMS
            .iter()
            .map(|&(name, shape, fan_in)| {
                if name.ends_with(".gamma") {
                    filled::<Inner<B>>(shape, 1.0, device)
                } else if name.ends_with(".beta") {
                    filled::<Inner<B>>(shape, 0.0, device)
                } else if name.ends_with(".w") {
                    uniform::<Inner<B>>(shape, (6.0 / fan_in as f64).sqrt(), device)
                } else {
                    uniform::<Inner<B>>(shape, 1.0 / (fan_in as f64).sqrt(), device)
                }
            })
            .collect::<Vec<_>>();
        let first_moment = PARAMS.iter().map(|&(_, s, _)| filled::<Inner<B>>(s, 0.0, device));
        let second_moment = PARAMS.iter().map(|&(_, s, _)| filled::<Inner<B>>(s, 0.0, device));
        // Running mean and variance of block 1, then of block 2.
        let running = vec![
            filled::<Inner<B>>(&[1, 64, 1, 1], 0.0, device),
            filled::<Inner<B>>(&[1, 64, 1, 1], 1.0, device),
            filled::<Inner<B>>(&[1, 64, 1, 1], 0.0, device),
            filled::<Inner<B>>(&[1, 64, 1, 1], 1.0, device),
        ];
        Self {
            params,
            first_moment: first_moment.collect(),
            second_moment: second_moment.collect(),
            running,
        }
    }
}

/// `t` broadcast to `shape` (its size-1 dimensions stretched).
fn expand<I: Backend>(t: FloatTensor<I>, shape: [usize; 4]) -> FloatTensor<I> {
    I::float_expand(t, Shape::new(shape))
}

/// Lifts parameters, running statistics into the autodiff graph, as leaves
/// that require gradients when `grad` is set.
fn lift<B: AutodiffBackend>(inner: &[FloatTensor<Inner<B>>], grad: bool) -> Vec<FloatTensor<B>> {
    inner
        .iter()
        .map(|t| {
            let lifted = B::from_inner(t.clone());
            if grad { B::float_set_require_grad(lifted, true) } else { lifted }
        })
        .collect()
}

/// Batch norm over the batch and the spatial dimensions of `[n, c, h, w]`.
/// In training mode the batch statistics are used and pushed on `stats` (as
/// inner tensors, for the running averages); otherwise the running ones are.
fn batch_norm<B: Backend>(
    x: FloatTensor<B>,
    gamma: FloatTensor<B>,
    beta: FloatTensor<B>,
    running: (FloatTensor<B>, FloatTensor<B>),
    train: bool,
    stats: &mut Vec<FloatTensor<B>>,
) -> FloatTensor<B> {
    let shape = x.shape().dims::<4>();
    let (mean, var) = if train {
        let mean = B::float_mean_dim(B::float_mean_dim(B::float_mean_dim(x.clone(), 3), 2), 0);
        let centered = B::float_sub(x.clone(), expand::<B>(mean.clone(), shape));
        let var = B::float_mean_dim(
            B::float_mean_dim(B::float_mean_dim(B::float_mul(centered.clone(), centered), 3), 2),
            0,
        );
        stats.push(B::float_detach(mean.clone()));
        stats.push(B::float_detach(var.clone()));
        (mean, var)
    } else {
        running
    };
    let centered = B::float_sub(x, expand::<B>(mean, shape));
    let scale = B::float_recip(B::float_sqrt(B::float_add_scalar(var, BN_EPS.into())));
    let normalized = B::float_mul(centered, expand::<B>(scale, shape));
    let scaled = B::float_mul(normalized, expand::<B>(gamma, shape));
    B::float_add(scaled, expand::<B>(beta, shape))
}

/// Convolution, batch norm, ReLU and 2x2 max pooling. `w` holds the block's
/// convolution weight and bias, then its batch norm scale and shift;
/// `running` its running mean and variance.
fn conv_block<B: Backend>(
    x: FloatTensor<B>,
    w: &[FloatTensor<B>],
    running: &[FloatTensor<B>],
    train: bool,
    stats: &mut Vec<FloatTensor<B>>,
) -> FloatTensor<B> {
    let options = ConvOptions::new([1, 1], [0, 0], [1, 1], 1);
    let y = B::conv2d(x, w[0].clone(), Some(w[1].clone()), options);
    let running = (running[0].clone(), running[1].clone());
    let y = batch_norm::<B>(y, w[2].clone(), w[3].clone(), running, train, stats);
    let y = B::relu(y);
    B::max_pool2d(y, [2, 2], [2, 2], [0, 0], [1, 1], false)
}

/// `x [n, in] @ w [in, out] + b [out]`.
fn linear<B: Backend>(x: FloatTensor<B>, w: FloatTensor<B>, b: FloatTensor<B>) -> FloatTensor<B> {
    let [n, _] = x.shape().dims::<2>();
    let [_, out] = w.shape().dims::<2>();
    let y = B::float_matmul(x, w);
    let b = B::float_reshape(b, Shape::new([1, out]));
    B::float_add(y, B::float_expand(b, Shape::new([n, out])))
}

/// Inverted dropout with probability `DROPOUT`, in training only.
fn dropout<B: Backend>(x: FloatTensor<B>, train: bool, device: &B::Device) -> FloatTensor<B> {
    if !train {
        return x;
    }
    let shape = x.shape();
    let keep = 1.0 - DROPOUT as f64;
    let mask = B::float_random(shape, Distribution::Bernoulli(keep), device, FloatDType::F32);
    B::float_div_scalar(B::float_mul(x, mask), (keep as f32).into())
}

/// The network's forward pass on `[n, 1, 28, 28]` images, to `[n, 10]`
/// logits. Also returns the batch statistics of the two batch norms (empty in
/// eval).
fn forward<B: AutodiffBackend>(
    w: &[FloatTensor<B>],
    running: &[FloatTensor<B>],
    x: FloatTensor<B>,
    train: bool,
    device: &B::Device,
) -> (FloatTensor<B>, Vec<FloatTensor<B>>) {
    let mut stats = Vec::new();
    let x = conv_block::<B>(x, &w[CONV1_W..=BN1_BETA], &running[0..2], train, &mut stats);
    let x = conv_block::<B>(x, &w[CONV2_W..=BN2_BETA], &running[2..4], train, &mut stats);
    let [n, c, h, width] = x.shape().dims::<4>();
    let x = B::float_reshape(x, Shape::new([n, c * h * width]));

    let x = linear::<B>(x, w[FC1_W].clone(), w[FC1_B].clone());
    let x = B::gelu(x);
    let x = dropout::<B>(x, train, device);

    let x = linear::<B>(x, w[FC2_W].clone(), w[FC2_B].clone());
    let x = B::gelu(x);
    let x = dropout::<B>(x, train, device);

    (linear::<B>(x, w[FC3_W].clone(), w[FC3_B].clone()), stats)
}

/// Cross entropy of `logits [n, 10]` against `labels [n]`: the mean over the
/// batch of `-log_softmax(logits)[label]`, by a gather.
fn cross_entropy<B: Backend>(
    logits: FloatTensor<B>,
    labels: &[i32],
    device: &B::Device,
) -> FloatTensor<B> {
    let n = labels.len();
    let targets = B::int_from_data(TensorData::new(labels.to_vec(), [n, 1]), device);
    let log_probs = B::log_softmax(logits, 1);
    let picked = B::float_gather(1, log_probs, targets);
    B::float_mean(B::float_neg(picked))
}

/// Adam on one tensor, in the inner backend: moments, bias correction,
/// `p -= lr * m_hat / (sqrt(v_hat) + eps)`.
fn adam<I: Backend>(
    p: FloatTensor<I>,
    g: FloatTensor<I>,
    m: FloatTensor<I>,
    v: FloatTensor<I>,
    lr: f32,
    step: i32,
) -> (FloatTensor<I>, FloatTensor<I>, FloatTensor<I>) {
    let m = I::float_add(
        I::float_mul_scalar(m, ADAM_BETA1.into()),
        I::float_mul_scalar(g.clone(), (1.0 - ADAM_BETA1).into()),
    );
    let v = I::float_add(
        I::float_mul_scalar(v, ADAM_BETA2.into()),
        I::float_mul_scalar(I::float_mul(g.clone(), g), (1.0 - ADAM_BETA2).into()),
    );
    let correction1 = (1.0 - (ADAM_BETA1 as f64).powi(step)) as f32;
    let correction2 = (1.0 - (ADAM_BETA2 as f64).powi(step)) as f32;
    let m_hat = I::float_div_scalar(m.clone(), correction1.into());
    let v_hat = I::float_div_scalar(v.clone(), correction2.into());
    let denominator = I::float_add_scalar(I::float_sqrt(v_hat), ADAM_EPS.into());
    let update = I::float_mul_scalar(I::float_div(m_hat, denominator), lr.into());
    (I::float_sub(p, update), m, v)
}

/// The learning rate at `step` (from 0), Burn's example schedule.
fn learning_rate(step: usize) -> f32 {
    let t = step as f64;
    let warmup = (t / LR_WARMUP).min(1.0);
    let decay = 1.0 - (1.0 - LR_FINAL_RATIO) * (t / LR_DECAY_STEPS).min(1.0);
    (LR_PEAK * warmup * decay) as f32
}

/// One training step on `images [n, 1, 28, 28]`: forward, cross entropy,
/// backward, Adam, batch norm running averages. Returns the loss and the
/// logits (host values).
fn train_step<B: AutodiffBackend>(
    net: &mut Net<B>,
    images: FloatTensor<B>,
    labels: &[i32],
    device: &B::Device,
    step: usize,
) -> (FloatTensor<B>, Vec<f32>) {
    let lifted = lift::<B>(&net.params, true);
    let running = lift::<B>(&net.running, false);
    let (logits, stats) = forward::<B>(&lifted, &running, images, true, device);
    let host_logits = ready(B::float_into_data(logits.clone())).expect("logits");
    let loss = cross_entropy::<B>(logits, labels, device);
    let grads = B::backward(loss.clone());

    let lr = learning_rate(step);
    let adam_step = step as i32 + 1;
    for (i, param) in lifted.iter().enumerate() {
        let g = B::grad(param, &grads).expect("every parameter has a gradient");
        let (p, m, v) = adam::<Inner<B>>(
            net.params[i].clone(),
            g,
            net.first_moment[i].clone(),
            net.second_moment[i].clone(),
            lr,
            adam_step,
        );
        net.params[i] = p;
        net.first_moment[i] = m;
        net.second_moment[i] = v;
    }
    // Running averages of the batch statistics: mean and variance of each block.
    for block in 0..2 {
        for k in 0..2 {
            let slot = block * 2 + k;
            let batch = B::inner(stats[slot].clone());
            let old = net.running[slot].clone();
            net.running[slot] = Inner::<B>::float_add(
                Inner::<B>::float_mul_scalar(old, (1.0 - BN_MOMENTUM).into()),
                Inner::<B>::float_mul_scalar(batch, BN_MOMENTUM.into()),
            );
        }
    }
    (loss, host_logits.try_to_vec::<f32>().expect("f32 logits"))
}

/// The logits of `images` in eval mode (running statistics, no dropout).
fn predict<B: AutodiffBackend>(
    net: &Net<B>,
    images: FloatTensor<B>,
    device: &B::Device,
) -> Vec<f32> {
    let lifted = lift::<B>(&net.params, false);
    let running = lift::<B>(&net.running, false);
    let (logits, _) = forward::<B>(&lifted, &running, images, false, device);
    ready(B::float_into_data(logits)).expect("logits").try_to_vec::<f32>().expect("f32 logits")
}

/// The index of the largest of each row of `logits [n, 10]`.
fn argmax_rows(logits: &[f32]) -> Vec<i32> {
    logits
        .chunks(10)
        .map(|row| {
            row.iter()
                .enumerate()
                .fold(
                    (0, f32::NEG_INFINITY),
                    |best, (i, &v)| if v > best.1 { (i, v) } else { best },
                )
                .0 as i32
        })
        .collect()
}

/// A split of MNIST: normalized images `[n, 784]` and labels.
struct Split {
    images: Vec<f32>,
    labels: Vec<i32>,
}

/// Reads an IDX image file and an IDX label file.
fn read_split(dir: &Path, images: &str, labels: &str) -> Split {
    let image_bytes = std::fs::read(dir.join(images)).expect("image file");
    let label_bytes = std::fs::read(dir.join(labels)).expect("label file");
    let count = be_u32(&image_bytes, 4) as usize;
    let rows = be_u32(&image_bytes, 8) as usize;
    let cols = be_u32(&image_bytes, 12) as usize;
    assert_eq!(be_u32(&image_bytes, 0), 2051, "image magic");
    assert_eq!(be_u32(&label_bytes, 0), 2049, "label magic");
    assert_eq!(be_u32(&label_bytes, 4) as usize, count, "label count");
    assert_eq!(rows * cols, 784, "28 by 28 images");
    let pixels = &image_bytes[16..];
    let images = pixels.iter().map(|&p| (p as f32 / 255.0 - MEAN) / STD).collect();
    let labels = label_bytes[8..].iter().map(|&l| l as i32).collect();
    Split { images, labels }
}

fn be_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_be_bytes(bytes[at..at + 4].try_into().expect("four bytes"))
}

/// The images `indices` of `split` as a `[n, 1, 28, 28]` tensor, and their labels.
fn batch<B: Backend>(
    split: &Split,
    indices: &[usize],
    device: &B::Device,
) -> (FloatTensor<B>, Vec<i32>) {
    let mut values = Vec::with_capacity(indices.len() * 784);
    for &i in indices {
        values.extend_from_slice(&split.images[i * 784..(i + 1) * 784]);
    }
    let images = B::float_from_data(TensorData::new(values, [indices.len(), 1, 28, 28]), device);
    let labels = indices.iter().map(|&i| split.labels[i]).collect();
    (images, labels)
}

/// Deterministic shuffling (xorshift), so that runs with one seed agree.
struct Order {
    state: u64,
    indices: Vec<usize>,
    next: usize,
}

impl Order {
    fn new(n: usize, seed: u64) -> Self {
        let mut order = Self { state: seed | 1, indices: (0..n).collect(), next: n };
        order.reshuffle();
        order
    }

    fn random(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn reshuffle(&mut self) {
        for i in (1..self.indices.len()).rev() {
            let j = (self.random() % (i as u64 + 1)) as usize;
            self.indices.swap(i, j);
        }
        self.next = 0;
    }

    /// The next `count` indices, starting a new epoch when the last one ends.
    fn take(&mut self, count: usize) -> Vec<usize> {
        if self.next + count > self.indices.len() {
            self.reshuffle();
        }
        let taken = self.indices[self.next..self.next + count].to_vec();
        self.next += count;
        taken
    }
}

struct Args {
    backend: String,
    steps: usize,
    batch: usize,
    eval: usize,
}

fn parse_args() -> Args {
    let mut args = Args { backend: "flex".into(), steps: 300, batch: 256, eval: 1000 };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().unwrap_or_else(|| panic!("{flag} needs a value"));
        match flag.as_str() {
            "--backend" => args.backend = value(),
            "--steps" => args.steps = value().parse().expect("--steps N"),
            "--batch" => args.batch = value().parse().expect("--batch B"),
            "--eval" => args.eval = value().parse().expect("--eval N"),
            other => panic!(
                "unknown argument {other}; usage: mnist_train [--backend flex|tpu|check] [--steps N] [--batch B] [--eval N]"
            ),
        }
    }
    args
}

/// Trains `B` on `train`, then tests it on the first `--eval` images of `test`.
fn run<B: AutodiffBackend>(device: B::Device, args: &Args, train: &Split, test: &Split) {
    let started = Instant::now();
    B::seed(&device, 42);
    let mut net = Net::<B>::new(&device);
    println!(
        "{} parameters in {} tensors; backend {}",
        PARAMS.iter().map(|&(_, s, _)| s.iter().product::<usize>()).sum::<usize>(),
        PARAMS.len(),
        args.backend
    );

    let mut order = Order::new(train.labels.len(), 7);
    let (mut correct, mut seen) = (0usize, 0usize);
    let mut window_start = Instant::now();
    let mut window_steps = 0usize;
    for step in 0..args.steps {
        let indices = order.take(args.batch);
        let (images, labels) = batch::<B>(train, &indices, &device);
        let (loss, logits) = train_step(&mut net, images, &labels, &device, step);

        let predictions = argmax_rows(&logits);
        correct += predictions.iter().zip(&labels).filter(|(p, l)| p == l).count();
        seen += labels.len();
        window_steps += 1;

        let number = step + 1;
        if number == 1 || number % PRINT_EVERY == 0 || number == args.steps {
            let loss =
                ready(B::float_into_data(loss)).expect("loss").try_to_vec::<f32>().expect("f32")[0];
            let ms = window_start.elapsed().as_secs_f64() * 1e3 / window_steps as f64;
            println!(
                "step {number:>5}  loss {loss:.4}  running accuracy {:.2}%  lr {:.2e}  {ms:.1} ms/step",
                100.0 * correct as f64 / seen as f64,
                learning_rate(step),
            );
            window_start = Instant::now();
            window_steps = 0;
        }
    }

    let eval = args.eval.min(test.labels.len());
    let mut hits = 0usize;
    let indices: Vec<usize> = (0..eval).collect();
    for chunk in indices.chunks(args.batch) {
        let (images, labels) = batch::<B>(test, chunk, &device);
        let predictions = argmax_rows(&predict(&net, images, &device));
        hits += predictions.iter().zip(&labels).filter(|(p, l)| p == l).count();
    }
    println!(
        "test accuracy {:.2}% on {eval} images ({:.1} s in all)",
        100.0 * hits as f64 / eval.max(1) as f64,
        started.elapsed().as_secs_f64()
    );
}

fn main() {
    let args = parse_args();
    let dir = PathBuf::from(std::env::var("HOME").expect("HOME")).join(".cache/burn-dataset/mnist");
    let train =
        read_split(&dir.join("train"), "train-images-idx3-ubyte", "train-labels-idx1-ubyte");
    let test = read_split(&dir.join("test"), "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte");
    println!("{} training and {} test images", train.labels.len(), test.labels.len());

    match args.backend.as_str() {
        "flex" => run::<Autodiff<burn_flex::Flex>>(burn_flex::FlexDevice, &args, &train, &test),
        "tpu" => run::<Autodiff<burn_tpu::Tpu>>(TpuDevice::Tpu(0), &args, &train, &test),
        "check" => {
            run::<Autodiff<burn_tpu::Tpu>>(TpuDevice::Check(0), &args, &train, &test);
            let programs = take_checked_programs();
            println!("{} programs built; verifying", programs.len());
            common::verify(&programs);
            println!("programs verified");
        }
        other => panic!("unknown backend {other}; use flex, tpu or check"),
    }
}
