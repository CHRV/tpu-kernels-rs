//! XLA's collectives between the cores of a program (`Graph::replicated`),
//! each case a program of its own, checked exactly against the host on as
//! many cores as the client has: every reduction of `all_reduce` on `s32`
//! (the bitwise ones included) and the arithmetic ones on `f32`, an average
//! (a sum times `1 / n`), `all_gather` and `reduce_scatter` along each
//! dimension, `all_to_all` with several split and concatenation dimensions,
//! `collective_permute` (a ring, and a single pair: the other cores get
//! zeros), `collective_broadcast`, `ragged_all_to_all` with uneven slices
//! (some empty), and a kernel whose result is reduce-scattered. The same
//! collectives also run in subgroups: two halves, even and odd cores, and
//! two shuffled groups (`[[4, 0, 1, 3], [5, 2, 6, 7]]`), which check that a
//! core's rank is its position in its group. The inputs are small integers,
//! quarters and powers of two, so that every order of a reduction gives the
//! same exact result. Cases whose groups need another number of cores are
//! skipped with a note.
//!
//! ```text
//! cargo run -p tpu-runtime --example collectives -- --emit-hlo        # every program, 8 cores
//! cargo run -p tpu-runtime --example collectives -- --emit-hlo NAME   # one of them
//! TPU_LIBRARY_PATH=/path/to/libtpu.so cargo run -p tpu-runtime --example collectives
//! ```

use std::process::ExitCode;

use tpu_kernel::{Kernel, KernelError, OperandSpec};
use tpu_runtime::{
    DeviceArray, ExportOptions, Graph, GraphError, Groups, MosaicCall, ReduceOp, Runtime, Value,
    lower, lower_call,
};
use tpu_types::{DType, HostArray, HostArrayError, TensorSpec, spec};

type Failure = Box<dyn std::error::Error>;

/// Rows of each core's array, before a collective changes them.
const ROWS: i64 = 8;
/// Lanes of each core's array, before a collective changes them.
const LANES: i64 = 128;
/// Cores the programs are printed for (`--emit-hlo`).
const EMITTED_CORES: usize = 8;

/// `out = 2 * x` on `f32[rows, 128]`.
fn double(rows: i64) -> Result<Kernel, KernelError> {
    let t = spec::f32([rows, LANES]);
    Kernel::builder("double")
        .input(OperandSpec::vmem(t.clone()))
        .output(OperandSpec::vmem(t))
        .build(|k, args| {
            let x = k.load(&args.input(0)?)?;
            let two = k.splat(2.0, x)?;
            let y = k.mul(x, two)?;
            k.store(&args.output(0)?, y)
        })
}

/// An element type of the cases.
trait Element: Copy + Default {
    /// Its type in programs.
    const DTYPE: DType;
    /// A host array of `values`.
    fn array(dims: &[i64], values: &[Self]) -> Result<HostArray, HostArrayError>;
    /// Element `i` of a sequence of distinct values.
    fn nth(i: usize) -> Self;
}

impl Element for f32 {
    const DTYPE: DType = DType::F32;
    fn array(dims: &[i64], values: &[f32]) -> Result<HostArray, HostArrayError> {
        HostArray::f32(dims.to_vec(), values)
    }
    fn nth(i: usize) -> f32 {
        i as f32
    }
}

impl Element for i32 {
    const DTYPE: DType = DType::S32;
    fn array(dims: &[i64], values: &[i32]) -> Result<HostArray, HostArrayError> {
        HostArray::s32(dims.to_vec(), values)
    }
    fn nth(i: usize) -> i32 {
        i as i32
    }
}

/// Multiples of 1/4 in [-2, 2]: their sums are exact in any order.
fn quarters(core: usize, i: usize) -> f32 {
    ((i * 7 + core * 13) % 17) as f32 * 0.25 - 2.0
}

/// Powers of two and 1.5, with signs: their products are exact in any
/// order.
fn factors(core: usize, i: usize) -> f32 {
    [0.5, 1.0, 2.0, -1.0, -2.0, 1.5, -0.5][(i + 3 * core) % 7]
}

/// Integers in [-50, 50].
fn spread(core: usize, i: usize) -> f32 {
    ((i * 31 + core * 17) % 101) as f32 - 50.0
}

/// Integers in [-10000, 10010].
fn integers(core: usize, i: usize) -> i32 {
    ((i * 7919 + core * 104_729) % 20_011) as i32 - 10_000
}

/// Integers in [-3, 3], whose products over 8 cores fit easily.
fn small_integers(core: usize, i: usize) -> i32 {
    ((i + 2 * core) % 7) as i32 - 3
}

/// Every bit set but one.
fn all_bits_but_one(core: usize, i: usize) -> i32 {
    !(1i32 << ((i * 7 + core) % 32))
}

/// One bit set.
fn one_bit(core: usize, i: usize) -> i32 {
    1i32 << ((i * 5 + core * 3) % 32)
}

/// Scrambled bits.
fn hashed(core: usize, i: usize) -> i32 {
    ((i as u32).wrapping_mul(0x9E37_79B9) ^ (core as u32).wrapping_mul(0x85EB_CA6B))
        .rotate_left(core as u32) as i32
}

/// A reduction of the `all_reduce` cases: its name, how the cores' inputs
/// are made, and how the host combines two values.
type Reduction<T> = (&'static str, ReduceOp, fn(usize, usize) -> T, fn(T, T) -> T);

/// A program and what it must give each core.
struct Case {
    name: String,
    graph: Graph,
    /// For each argument, each core's array.
    inputs: Vec<Vec<HostArray>>,
    /// For each output, each core's expected array.
    want: Vec<Vec<HostArray>>,
}

/// A case, or why it does not run on this many cores.
enum Planned {
    Run(Box<Case>),
    Skip { name: String, why: &'static str },
}

/// The replica groups of the cases.
#[derive(Clone, Copy)]
enum Pattern {
    /// Every core.
    All,
    /// The first half of the cores, and the second.
    Halves,
    /// Even cores, and odd ones.
    Strided,
    /// `[[4, 0, 1, 3], [5, 2, 6, 7]]`: unsorted, and across the chips'
    /// interconnect.
    Shuffled,
}

impl Pattern {
    /// The groups on `cores` cores, or why there are none.
    fn groups(self, cores: usize) -> Result<Groups, &'static str> {
        match self {
            Pattern::All => Ok(Groups::All),
            Pattern::Halves | Pattern::Strided if !cores.is_multiple_of(2) => {
                Err("needs an even number of cores")
            }
            Pattern::Halves => {
                Ok(Groups::Explicit(vec![(0..cores / 2).collect(), (cores / 2..cores).collect()]))
            }
            Pattern::Strided => Ok(Groups::Explicit(vec![
                (0..cores).step_by(2).collect(),
                (1..cores).step_by(2).collect(),
            ])),
            Pattern::Shuffled if cores == 8 => {
                Ok(Groups::Explicit(vec![vec![4, 0, 1, 3], vec![5, 2, 6, 7]]))
            }
            Pattern::Shuffled => Err("needs 8 cores"),
        }
    }

    /// The end of the names of its cases.
    fn suffix(self) -> &'static str {
        match self {
            Pattern::All => "all",
            Pattern::Halves => "halves",
            Pattern::Strided => "strided",
            Pattern::Shuffled => "shuffled",
        }
    }
}

/// Builds case `name` on the groups of `pattern`, or skips it.
fn plan(
    name: &str,
    cores: usize,
    pattern: Pattern,
    build: impl FnOnce(String, Groups) -> Result<Case, Failure>,
) -> Result<Planned, Failure> {
    Ok(match pattern.groups(cores) {
        Ok(groups) => Planned::Run(Box::new(build(name.to_owned(), groups)?)),
        Err(why) => Planned::Skip { name: name.to_owned(), why },
    })
}

/// Number of elements of an array of `dims`.
fn count(dims: &[i64]) -> usize {
    dims.iter().product::<i64>() as usize
}

/// Each core's array of `dims`: element `i` of core `c` is `value(c, i)`.
fn per_core<T>(cores: usize, dims: &[i64], value: impl Fn(usize, usize) -> T) -> Vec<Vec<T>> {
    (0..cores).map(|c| (0..count(dims)).map(|i| value(c, i)).collect()).collect()
}

/// Host arrays of `dims`, one per core.
fn arrays<T: Element>(dims: &[i64], values: &[Vec<T>]) -> Result<Vec<HostArray>, Failure> {
    values.iter().map(|v| T::array(dims, v).map_err(Failure::from)).collect()
}

/// The group of `core` and its rank in it.
fn member(groups: &[Vec<usize>], core: usize) -> Result<(&[usize], usize), Failure> {
    groups
        .iter()
        .find_map(|g| g.iter().position(|&m| m == core).map(|rank| (g.as_slice(), rank)))
        .ok_or_else(|| format!("core {core} is in no group").into())
}

/// The arrays of the cores of `group` combined elementwise, in group order.
fn reduce<T: Copy>(group: &[usize], values: &[Vec<T>], combine: &impl Fn(T, T) -> T) -> Vec<T> {
    let mut total = values[group[0]].clone();
    for &m in &group[1..] {
        for (t, &v) in total.iter_mut().zip(&values[m]) {
            *t = combine(*t, v);
        }
    }
    total
}

/// `parts`, each of `dims`, concatenated along `axis`.
fn concat<T: Copy>(parts: &[&[T]], dims: &[i64], axis: usize) -> Vec<T> {
    let inner = count(&dims[axis..]);
    let outer = count(&dims[..axis]);
    let mut out = Vec::with_capacity(inner * outer * parts.len());
    for o in 0..outer {
        for part in parts {
            out.extend_from_slice(&part[o * inner..(o + 1) * inner]);
        }
    }
    out
}

/// Piece `k` of `x` (of `dims`) cut along `axis` into `pieces` equal ones.
fn piece<T: Copy>(x: &[T], dims: &[i64], axis: usize, pieces: usize, k: usize) -> Vec<T> {
    let inner = count(&dims[axis..]);
    let step = inner / pieces;
    (0..x.len() / inner)
        .flat_map(|o| x[o * inner + k * step..o * inner + (k + 1) * step].iter().copied())
        .collect()
}

/// A program of one argument of type `T` and `dims`, and `op` of it.
fn one_op<T: Element>(
    cores: usize,
    dims: &[i64],
    op: impl FnOnce(&mut Graph, Value) -> Result<Value, GraphError>,
) -> Result<Graph, Failure> {
    let mut graph = Graph::replicated(cores);
    let x = graph.argument(TensorSpec::new(T::DTYPE, dims.to_vec()));
    let y = op(&mut graph, x)?;
    graph.output(y)?;
    Ok(graph)
}

/// `all_reduce` with `op` of each core's `value(core, i)`.
fn all_reduce_case<T: Element>(
    name: String,
    cores: usize,
    groups: Groups,
    op: ReduceOp,
    value: impl Fn(usize, usize) -> T,
    combine: impl Fn(T, T) -> T,
) -> Result<Case, Failure> {
    let dims = [ROWS, LANES];
    let graph = one_op::<T>(cores, &dims, |g, x| g.all_reduce(x, op, &groups))?;
    let inputs = per_core(cores, &dims, value);
    let groups = groups.resolve(cores)?;
    let mut want = Vec::new();
    for core in 0..cores {
        want.push(reduce(member(&groups, core)?.0, &inputs, &combine));
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&dims, &want)?],
    })
}

/// The mean over every core: an `all_reduce` sum times `1 / cores`.
fn average_case(name: String, cores: usize) -> Result<Case, Failure> {
    let dims = [ROWS, LANES];
    let mut graph = Graph::replicated(cores);
    let x = graph.argument(spec::f32(dims));
    let sum = graph.all_reduce_sum(x)?;
    let scale = graph.constant(spec::f32(dims), 1.0 / cores as f64)?;
    let mean = graph.multiply(sum, scale)?;
    graph.output(mean)?;
    let inputs = per_core(cores, &dims, quarters);
    let every: Vec<usize> = (0..cores).collect();
    let scale = (1.0 / cores as f64) as f32;
    let mean: Vec<f32> =
        reduce(&every, &inputs, &|a: f32, b: f32| a + b).iter().map(|&s| s * scale).collect();
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&dims, &vec![mean; cores])?],
    })
}

/// `all_gather` along `dim` of distinct values, which show the order.
fn all_gather_case<T: Element>(
    name: String,
    cores: usize,
    groups: Groups,
    dim: usize,
) -> Result<Case, Failure> {
    let dims = [ROWS, LANES];
    let graph = one_op::<T>(cores, &dims, |g, x| g.all_gather(x, dim, &groups))?;
    let inputs = per_core(cores, &dims, |core, i| T::nth(core * 4096 + i));
    let groups = groups.resolve(cores)?;
    let mut out_dims = dims;
    out_dims[dim] *= groups[0].len() as i64;
    let mut want = Vec::new();
    for core in 0..cores {
        let parts: Vec<&[T]> =
            member(&groups, core)?.0.iter().map(|&m| inputs[m].as_slice()).collect();
        want.push(concat(&parts, &dims, dim));
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&out_dims, &want)?],
    })
}

/// `reduce_scatter` with `op` along `dim`, to an `[8, 128]` piece per core.
fn reduce_scatter_case<T: Element>(
    name: String,
    cores: usize,
    groups: Groups,
    (dim, op): (usize, ReduceOp),
    value: impl Fn(usize, usize) -> T,
    combine: impl Fn(T, T) -> T,
) -> Result<Case, Failure> {
    let resolved = groups.resolve(cores)?;
    let size = resolved[0].len();
    let mut dims = [ROWS, LANES];
    dims[dim] *= size as i64;
    let graph = one_op::<T>(cores, &dims, |g, x| g.reduce_scatter(x, dim, op, &groups))?;
    let inputs = per_core(cores, &dims, value);
    let mut want = Vec::new();
    for core in 0..cores {
        let (group, rank) = member(&resolved, core)?;
        want.push(piece(&reduce(group, &inputs, &combine), &dims, dim, size, rank));
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&[ROWS, LANES], &want)?],
    })
}

/// A kernel doubles each core's `f32[8 * cores, 128]`, and `reduce_scatter`
/// adds the results up and gives each core its 8 rows, as a layer split by
/// inputs would.
fn kernel_case(name: String, cores: usize, doubling: &MosaicCall) -> Result<Case, Failure> {
    let dims = [ROWS * cores as i64, LANES];
    let graph = one_op::<f32>(cores, &dims, |g, x| {
        let doubled = g.call(doubling, &[x])?[0];
        g.reduce_scatter(doubled, 0, ReduceOp::Sum, &Groups::All)
    })?;
    let inputs = per_core(cores, &dims, quarters);
    let doubled: Vec<Vec<f32>> =
        inputs.iter().map(|v| v.iter().map(|&x| 2.0 * x).collect()).collect();
    let every: Vec<usize> = (0..cores).collect();
    let total = reduce(&every, &doubled, &|a: f32, b: f32| a + b);
    let want: Vec<Vec<f32>> = (0..cores).map(|core| piece(&total, &dims, 0, cores, core)).collect();
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&[ROWS, LANES], &want)?],
    })
}

/// `all_to_all`: each core cuts its array along `split`, and the pieces
/// are concatenated along `concat_dim`.
fn all_to_all_case<T: Element>(
    name: String,
    cores: usize,
    groups: Groups,
    (split, concat_dim): (usize, usize),
) -> Result<Case, Failure> {
    let resolved = groups.resolve(cores)?;
    let size = resolved[0].len();
    let piece_dims = [ROWS, LANES];
    let mut dims = piece_dims;
    dims[split] *= size as i64;
    let mut out_dims = piece_dims;
    out_dims[concat_dim] *= size as i64;
    let graph = one_op::<T>(cores, &dims, |g, x| g.all_to_all(x, split, concat_dim, &groups))?;
    let inputs = per_core(cores, &dims, |core, i| T::nth(core * 8192 + i));
    let mut want = Vec::new();
    for core in 0..cores {
        let (group, rank) = member(&resolved, core)?;
        let pieces: Vec<Vec<T>> =
            group.iter().map(|&m| piece(&inputs[m], &dims, split, size, rank)).collect();
        let parts: Vec<&[T]> = pieces.iter().map(Vec::as_slice).collect();
        want.push(concat(&parts, &piece_dims, concat_dim));
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&out_dims, &want)?],
    })
}

/// `collective_permute` along `pairs`: a core that receives nothing gets
/// zeros, which no input holds.
fn permute_case<T: Element>(
    name: String,
    cores: usize,
    pairs: Vec<(usize, usize)>,
) -> Result<Case, Failure> {
    let dims = [ROWS, LANES];
    let graph = one_op::<T>(cores, &dims, |g, x| g.collective_permute(x, &pairs))?;
    let inputs = per_core(cores, &dims, |core, i| T::nth(core * 4096 + i + 1));
    let mut want = vec![vec![T::default(); count(&dims)]; cores];
    for &(source, target) in &pairs {
        want[target] = inputs[source].clone();
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&dims, &want)?],
    })
}

/// `collective_broadcast`: the first core of each group's array on all of
/// the group.
fn broadcast_case<T: Element>(name: String, cores: usize, groups: Groups) -> Result<Case, Failure> {
    let dims = [ROWS, LANES];
    let graph = one_op::<T>(cores, &dims, |g, x| g.collective_broadcast(x, &groups))?;
    let inputs = per_core(cores, &dims, |core, i| T::nth(core * 4096 + i));
    let groups = groups.resolve(cores)?;
    let mut want = Vec::new();
    for core in 0..cores {
        want.push(inputs[member(&groups, core)?.0[0]].clone());
    }
    Ok(Case {
        name,
        graph,
        inputs: vec![arrays(&dims, &inputs)?],
        want: vec![arrays(&dims, &want)?],
    })
}

/// `ragged_all_to_all` of `f32` rows: core `c` sends `(c + 2 j) % 3` rows
/// (0, 1 or 2) to the core of rank `j` in its group, from slices one row
/// apart in its input. A receiver writes the slices in rank order from row
/// 1 on, and keeps -1 elsewhere.
fn ragged_case(name: String, cores: usize, groups: Groups) -> Result<Case, Failure> {
    let resolved = groups.resolve(cores)?;
    let size = resolved[0].len();
    let n = size as i64;
    let (in_dims, out_dims, vector_dims) = ([3 * n, LANES], [3 * n + 1, LANES], [n]);
    let mut graph = Graph::replicated(cores);
    let input = graph.argument(spec::f32(in_dims));
    let output = graph.argument(spec::f32(out_dims));
    let v: Vec<Value> = (0..4).map(|_| graph.argument(spec::s32(vector_dims))).collect();
    let y = graph.ragged_all_to_all(input, output, v[0], v[1], v[2], v[3], &groups)?;
    graph.output(y)?;

    let send = |core: usize, rank: usize| ((core + 2 * rank) % 3) as i32;
    let lanes = LANES as usize;
    let data = per_core(cores, &in_dims, |core, i| {
        (core * 64 + i / lanes) as f32 + (i % lanes) as f32 / 128.0
    });
    let init = vec![vec![-1.0f32; count(&out_dims)]; cores];
    let mut want = init.clone();
    let mut vectors: [Vec<Vec<i32>>; 4] = Default::default();
    for (core, values) in data.iter().enumerate() {
        let (group, rank) = member(&resolved, core)?;
        let sizes: Vec<i32> = (0..size).map(|j| send(core, j)).collect();
        let starts: Vec<i32> =
            (0..size).map(|j| sizes[..j].iter().sum::<i32>() + j as i32).collect();
        // On the core of rank `j`, after row 0, the slices of the cores of
        // lower rank.
        let places: Vec<i32> =
            (0..size).map(|j| 1 + group[..rank].iter().map(|&c| send(c, j)).sum::<i32>()).collect();
        let receives: Vec<i32> = group.iter().map(|&c| send(c, rank)).collect();
        for (j, &target) in group.iter().enumerate() {
            let (from, to, rows) = (starts[j] as usize, places[j] as usize, sizes[j] as usize);
            want[target][to * lanes..(to + rows) * lanes]
                .copy_from_slice(&values[from * lanes..(from + rows) * lanes]);
        }
        for (vector, value) in vectors.iter_mut().zip([starts, sizes, places, receives]) {
            vector.push(value);
        }
    }
    let mut inputs = vec![arrays(&in_dims, &data)?, arrays(&out_dims, &init)?];
    for vector in &vectors {
        inputs.push(arrays(&vector_dims, vector)?);
    }
    Ok(Case { name, graph, inputs, want: vec![arrays(&out_dims, &want)?] })
}

/// Every case on `cores` cores; `doubling` doubles `f32[8 * cores, 128]`.
fn cases(cores: usize, doubling: &MosaicCall) -> Result<Vec<Planned>, Failure> {
    use Pattern::{All, Halves, Shuffled, Strided};
    let add = |a: f32, b: f32| a + b;
    let mut cases = Vec::new();

    let f32_reductions: [Reduction<f32>; 4] = [
        ("sum", ReduceOp::Sum, quarters, |a, b| a + b),
        ("product", ReduceOp::Product, factors, |a, b| a * b),
        ("min", ReduceOp::Min, spread, f32::min),
        ("max", ReduceOp::Max, spread, f32::max),
    ];
    for (op_name, op, value, combine) in f32_reductions {
        cases.push(plan(&format!("all_reduce_{op_name}_f32"), cores, All, |name, groups| {
            all_reduce_case(name, cores, groups, op, value, combine)
        })?);
    }
    let s32_reductions: [Reduction<i32>; 7] = [
        ("sum", ReduceOp::Sum, integers, i32::wrapping_add),
        ("product", ReduceOp::Product, small_integers, i32::wrapping_mul),
        ("min", ReduceOp::Min, integers, i32::min),
        ("max", ReduceOp::Max, integers, i32::max),
        ("and", ReduceOp::And, all_bits_but_one, |a, b| a & b),
        ("or", ReduceOp::Or, one_bit, |a, b| a | b),
        ("xor", ReduceOp::Xor, hashed, |a, b| a ^ b),
    ];
    for (op_name, op, value, combine) in s32_reductions {
        cases.push(plan(&format!("all_reduce_{op_name}_s32"), cores, All, |name, groups| {
            all_reduce_case(name, cores, groups, op, value, combine)
        })?);
    }
    cases.push(plan("all_reduce_average_f32", cores, All, |name, _| average_case(name, cores))?);
    for pattern in [Halves, Strided, Shuffled] {
        let name = format!("all_reduce_sum_f32_{}", pattern.suffix());
        cases.push(plan(&name, cores, pattern, |name, groups| {
            all_reduce_case(name, cores, groups, ReduceOp::Sum, quarters, add)
        })?);
    }
    cases.push(plan("all_reduce_max_s32_shuffled", cores, Shuffled, |name, groups| {
        all_reduce_case(name, cores, groups, ReduceOp::Max, integers, i32::max)
    })?);

    cases.push(plan("all_gather_dim0_f32", cores, All, |name, groups| {
        all_gather_case::<f32>(name, cores, groups, 0)
    })?);
    cases.push(plan("all_gather_dim1_s32", cores, All, |name, groups| {
        all_gather_case::<i32>(name, cores, groups, 1)
    })?);
    for pattern in [Halves, Strided, Shuffled] {
        let name = format!("all_gather_dim0_{}", pattern.suffix());
        cases.push(plan(&name, cores, pattern, |name, groups| {
            all_gather_case::<f32>(name, cores, groups, 0)
        })?);
    }
    cases.push(plan("all_gather_dim1_shuffled", cores, Shuffled, |name, groups| {
        all_gather_case::<i32>(name, cores, groups, 1)
    })?);

    cases.push(plan("reduce_scatter_sum_dim0_f32", cores, All, |name, groups| {
        reduce_scatter_case(name, cores, groups, (0, ReduceOp::Sum), quarters, add)
    })?);
    cases.push(plan("reduce_scatter_max_dim1_s32", cores, All, |name, groups| {
        reduce_scatter_case(name, cores, groups, (1, ReduceOp::Max), integers, i32::max)
    })?);
    cases.push(plan("reduce_scatter_sum_dim1_strided", cores, Strided, |name, groups| {
        reduce_scatter_case(name, cores, groups, (1, ReduceOp::Sum), quarters, add)
    })?);
    cases.push(plan("reduce_scatter_sum_dim0_shuffled", cores, Shuffled, |name, groups| {
        reduce_scatter_case(name, cores, groups, (0, ReduceOp::Sum), quarters, add)
    })?);
    cases.push(plan("reduce_scatter_after_kernel", cores, All, |name, _| {
        kernel_case(name, cores, doubling)
    })?);

    for dims in [(1, 0), (0, 1), (1, 1)] {
        let name = format!("all_to_all_split{}_concat{}", dims.0, dims.1);
        cases.push(plan(&name, cores, All, |name, groups| {
            all_to_all_case::<f32>(name, cores, groups, dims)
        })?);
    }
    cases.push(plan("all_to_all_split1_concat0_halves", cores, Halves, |name, groups| {
        all_to_all_case::<f32>(name, cores, groups, (1, 0))
    })?);
    cases.push(plan("all_to_all_split0_concat1_shuffled", cores, Shuffled, |name, groups| {
        all_to_all_case::<i32>(name, cores, groups, (0, 1))
    })?);

    cases.push(plan("collective_permute_ring", cores, All, |name, _| {
        permute_case::<f32>(name, cores, (0..cores).map(|r| (r, (r + 1) % cores)).collect())
    })?);
    cases.push(plan("collective_permute_one_pair", cores, All, |name, _| {
        permute_case::<i32>(name, cores, vec![(0, cores - 1)])
    })?);

    for pattern in [All, Halves, Shuffled] {
        let name = format!("collective_broadcast_{}", pattern.suffix());
        cases.push(plan(&name, cores, pattern, |name, groups| {
            broadcast_case::<f32>(name, cores, groups)
        })?);
    }
    for pattern in [All, Strided, Shuffled] {
        let name = format!("ragged_all_to_all_{}", pattern.suffix());
        cases.push(plan(&name, cores, pattern, |name, groups| ragged_case(name, cores, groups))?);
    }
    Ok(cases)
}

/// Runs `case`; what went wrong, if anything.
fn check(runtime: &Runtime, case: &Case) -> Result<Vec<String>, Failure> {
    let program = runtime.compile_graph(&case.graph, &case.name)?;
    let inputs = case
        .inputs
        .iter()
        .map(|shards| runtime.upload_shards(shards))
        .collect::<Result<Vec<_>, _>>()?;
    let inputs: Vec<&DeviceArray> = inputs.iter().collect();
    let outputs = program.run_device(&inputs)?;
    let mut problems = Vec::new();
    if outputs.len() != case.want.len() {
        problems.push(format!("{} outputs instead of {}", outputs.len(), case.want.len()));
    }
    for (index, (output, want)) in outputs.iter().zip(&case.want).enumerate() {
        let got = output.to_host_shards()?;
        let differ: Vec<usize> = (0..want.len()).filter(|&c| got.get(c) != want.get(c)).collect();
        if !differ.is_empty() {
            problems.push(format!("output {index} differs on cores {differ:?}"));
        }
    }
    Ok(problems)
}

/// Runs every case on all the client's cores; whether all passed.
fn run() -> Result<bool, Failure> {
    let runtime = Runtime::from_env()?;
    let cores = runtime.num_devices();
    let runtime = runtime.with_cores(cores)?;
    let doubling = runtime.lower_kernel(&double(ROWS * cores as i64)?)?;
    let mut passed = true;
    for planned in cases(cores, &doubling)? {
        let case = match planned {
            Planned::Skip { name, why } => {
                println!("{name}: skipped, {why}");
                continue;
            }
            Planned::Run(case) => case,
        };
        // A collective libtpu rejects fails its case, not the others.
        let problems = check(&runtime, &case).unwrap_or_else(|e| vec![e.to_string()]);
        if problems.is_empty() {
            println!("{} on {cores} cores: true", case.name);
        } else {
            println!("{} on {cores} cores: false ({})", case.name, problems.join("; "));
            passed = false;
        }
    }
    Ok(passed)
}

/// Prints the Mosaic of the kernel of `reduce_scatter_after_kernel`.
fn emit_mosaic() -> Result<bool, Failure> {
    print!("{}", lower(&double(ROWS * EMITTED_CORES as i64)?, ExportOptions::default())?.mosaic);
    Ok(true)
}

/// Prints the program of every case for 8 cores, one module after the
/// other, or only that of case `only`.
fn emit_hlo(only: Option<&str>) -> Result<bool, Failure> {
    let doubling = lower_call(&double(ROWS * EMITTED_CORES as i64)?, ExportOptions::default())?;
    let mut found = false;
    for planned in cases(EMITTED_CORES, &doubling)? {
        if let Planned::Run(case) = planned
            && only.is_none_or(|name| name == case.name)
        {
            print!("{}", case.graph.to_stablehlo(&case.name));
            found = true;
        }
    }
    if !found {
        return Err(format!("no case named {}", only.unwrap_or_default()).into());
    }
    Ok(true)
}

fn main() -> ExitCode {
    let flags: Vec<String> = std::env::args().skip(1).collect();
    let result = if flags.iter().any(|f| f == "--emit-mosaic") {
        emit_mosaic()
    } else if let Some(at) = flags.iter().position(|f| f == "--emit-hlo" || f == "--emit") {
        emit_hlo(flags.get(at + 1).map(String::as_str))
    } else {
        run()
    };
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
