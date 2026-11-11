//! Several kernel calls in one StableHLO module, with the XLA operations
//! that join them: collectives over the replicas of a program (all-reduce,
//! all-gather, reduce-scatter, all-to-all and its ragged form, permutes,
//! broadcasts), conversions, constants, elementwise arithmetic, and the
//! operations that only move elements (slices, padding, broadcasts,
//! concatenation, reversal, iota).

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

use tpu_types::{Bf16, DType, F16, TensorSpec};

use crate::{MosaicCall, module_header, result_list, tensor_type};

/// A value of a [`Graph`]: an argument of the program, or a result of one
/// of its steps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Value(Source, u64);

// Clones keep existing values, but newly appended arguments and nodes get
// distinct identities even when two branches reuse the same local index.
fn value_id() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let mut id = NEXT.load(Ordering::Relaxed);
    loop {
        let next = id.checked_add(1).unwrap_or_else(|| panic!("graph value identities exhausted"));
        match NEXT.compare_exchange_weak(id, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return id,
            Err(current) => id = current,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Source {
    Argument(usize),
    Result { node: usize, index: usize },
}

/// Errors of [`Graph`].
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    /// The value was not made by this graph.
    #[error("value {0:?} does not belong to this graph")]
    UnknownValue(Value),
    /// A call got the wrong number of operands.
    #[error("kernel `{kernel}` takes {expected} operands, got {given}")]
    OperandCount {
        /// The kernel called.
        kernel: String,
        /// Operands it declares.
        expected: usize,
        /// Operands it got.
        given: usize,
    },
    /// A call got an operand of the wrong type.
    #[error("operand {index} of kernel `{kernel}` must be {expected}, got {given}")]
    OperandType {
        /// The kernel called.
        kernel: String,
        /// Position of the operand.
        index: usize,
        /// Type the kernel declares.
        expected: String,
        /// Type of the value given.
        given: String,
    },
    /// [`Graph::donate`] was given an argument and an output that cannot
    /// share a buffer.
    #[error("argument {argument:?} cannot be donated to output {output}: {reason}")]
    Donation {
        /// The value to donate.
        argument: Value,
        /// The output it was meant for.
        output: usize,
        /// Why not.
        reason: String,
    },
    /// Replica groups that are not groups of one size holding each replica
    /// of the program exactly once.
    #[error("replica groups {groups:?} do not suit {replicas} replicas: {reason}")]
    Groups {
        /// The groups given.
        groups: Vec<Vec<usize>>,
        /// Replicas of the program.
        replicas: usize,
        /// What is wrong with them.
        reason: String,
    },
    /// An operation got an operand it cannot take: a dimension out of
    /// range or that the group size does not divide, a type it cannot
    /// reduce, shapes that do not match...
    #[error("`{op}`: {reason}")]
    Operand {
        /// The operation.
        op: String,
        /// What is wrong.
        reason: String,
    },
}

/// How [`Graph::all_reduce`] and [`Graph::reduce_scatter`] combine the
/// values of the replicas, elementwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    /// The sum (`stablehlo.add`).
    Sum,
    /// The product (`stablehlo.multiply`).
    Product,
    /// The smallest value (`stablehlo.minimum`).
    Min,
    /// The largest value (`stablehlo.maximum`).
    Max,
    /// Bitwise and (`stablehlo.and`), of integers or predicates only.
    And,
    /// Bitwise or (`stablehlo.or`), of integers or predicates only.
    Or,
    /// Bitwise exclusive or (`stablehlo.xor`), of integers or predicates
    /// only.
    Xor,
}

impl ReduceOp {
    /// The StableHLO operation that combines two values.
    pub fn stablehlo_op(self) -> &'static str {
        match self {
            ReduceOp::Sum => "stablehlo.add",
            ReduceOp::Product => "stablehlo.multiply",
            ReduceOp::Min => "stablehlo.minimum",
            ReduceOp::Max => "stablehlo.maximum",
            ReduceOp::And => "stablehlo.and",
            ReduceOp::Or => "stablehlo.or",
            ReduceOp::Xor => "stablehlo.xor",
        }
    }

    /// Whether it can combine values of type `dtype`.
    pub fn accepts(self, dtype: DType) -> bool {
        match self {
            ReduceOp::And | ReduceOp::Or | ReduceOp::Xor => {
                dtype.is_integer() || dtype == DType::Pred
            }
            ReduceOp::Sum | ReduceOp::Product | ReduceOp::Min | ReduceOp::Max => true,
        }
    }

    /// A short name, for the SSA names of the reduction's region.
    fn short_name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "sum",
            ReduceOp::Product => "product",
            ReduceOp::Min => "min",
            ReduceOp::Max => "max",
            ReduceOp::And => "and",
            ReduceOp::Or => "or",
            ReduceOp::Xor => "xor",
        }
    }
}

/// The replicas a collective combines (`replica_groups`): the collective
/// runs in each group on its own.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum Groups {
    /// One group of every replica, in order.
    #[default]
    All,
    /// These groups. Each lists its replicas in its own order: a replica's
    /// position in its group is its rank, which orders the pieces
    /// [`Graph::all_gather`] concatenates, for instance. The groups must
    /// have one size and hold each replica of the program exactly once.
    Explicit(Vec<Vec<usize>>),
}

impl Groups {
    /// The groups of a program of `replicas` replicas, after checking them.
    pub fn resolve(&self, replicas: usize) -> Result<Vec<Vec<usize>>, GraphError> {
        let groups = match self {
            Groups::All => return Ok(vec![(0..replicas).collect()]),
            Groups::Explicit(groups) => groups,
        };
        let refuse =
            |reason: String| GraphError::Groups { groups: groups.clone(), replicas, reason };
        let size = groups.first().map_or(0, Vec::len);
        if size == 0 {
            return Err(refuse("there is no group, or an empty one".to_owned()));
        }
        if groups.iter().any(|g| g.len() != size) {
            return Err(refuse("the groups differ in size".to_owned()));
        }
        let mut seen = vec![false; replicas];
        for &replica in groups.iter().flatten() {
            if replica >= replicas {
                return Err(refuse(format!("replica {replica} does not exist")));
            }
            if seen[replica] {
                return Err(refuse(format!("replica {replica} appears twice")));
            }
            seen[replica] = true;
        }
        if let Some(missing) = seen.iter().position(|&s| !s) {
            return Err(refuse(format!("replica {missing} is in no group")));
        }
        Ok(groups.clone())
    }
}

/// A step of a [`Graph`].
#[derive(Clone, Debug)]
enum Node {
    /// A call of kernel `kernel`.
    Call { kernel: usize, operands: Vec<Value> },
    /// An XLA operation, of one result of type `spec`.
    Op { op: Box<Op>, spec: TensorSpec },
}

/// The XLA operations of a [`Graph`]. Groups are checked
/// ([`Groups::resolve`]).
#[derive(Clone, Debug)]
enum Op {
    /// `stablehlo.all_reduce`.
    AllReduce { operand: Value, reduce: ReduceOp, groups: Vec<Vec<usize>> },
    /// `stablehlo.all_gather`.
    AllGather { operand: Value, dim: usize, groups: Vec<Vec<usize>> },
    /// `stablehlo.reduce_scatter`.
    ReduceScatter { operand: Value, dim: usize, reduce: ReduceOp, groups: Vec<Vec<usize>> },
    /// `stablehlo.all_to_all`.
    AllToAll { operand: Value, split_dim: usize, concat_dim: usize, groups: Vec<Vec<usize>> },
    /// `stablehlo.collective_permute`.
    CollectivePermute { operand: Value, pairs: Vec<(usize, usize)> },
    /// The first replica's value in each group, by an all-gather (see
    /// [`Graph::collective_broadcast`]).
    CollectiveBroadcast { operand: Value, groups: Vec<Vec<usize>> },
    /// The `ragged_all_to_all` custom call, operands in its order.
    RaggedAllToAll { operands: [Value; 6], groups: Vec<Vec<usize>> },
    /// `stablehlo.convert`.
    Convert { operand: Value },
    /// An elementwise operation of two operands of one type
    /// (`stablehlo.add`, `stablehlo.multiply`).
    Binary { name: &'static str, lhs: Value, rhs: Value },
    /// `stablehlo.constant`, `literal` everywhere.
    Constant { literal: String },
    /// `stablehlo.reshape`: the same elements, in row-major order.
    Reshape { operand: Value },
    /// `stablehlo.transpose`: dimension `i` of the result is dimension
    /// `permutation[i]` of the operand.
    Transpose { operand: Value, permutation: Vec<usize> },
    /// `stablehlo.slice`.
    Slice { operand: Value, start: Vec<i64>, limit: Vec<i64>, strides: Vec<i64> },
    /// `stablehlo.pad` with `literal` as the padding value.
    Pad { operand: Value, low: Vec<i64>, high: Vec<i64>, literal: String },
    /// `stablehlo.broadcast_in_dim`.
    BroadcastInDim { operand: Value, map: Vec<usize> },
    /// `stablehlo.concatenate`.
    Concatenate { operands: Vec<Value>, dim: usize },
    /// `stablehlo.reverse`.
    Reverse { operand: Value, dims: Vec<usize> },
    /// `stablehlo.iota`.
    Iota { dim: usize },
}

/// A program that chains Mosaic kernels: its arguments feed calls, whose
/// results feed further calls and the program's outputs.
///
/// Running the kernels as one program costs one PJRT execution instead of
/// one per kernel. Each distinct kernel becomes a private function of the
/// module, called as many times as needed, as JAX lowers a `jax.jit` that
/// calls the same `pallas_call` several times.
///
/// A kernel's aliases ([`MosaicCall::aliases`]) still hold inside a graph:
/// XLA writes the aliased result over the operand's buffer when nothing else
/// reads the operand later, and copies the operand first otherwise. To let a
/// program update an argument in place (a cache), donate the argument to the
/// output that holds the new contents ([`Graph::donate`]).
///
/// A program can also run on several devices at once ([`Graph::replicated`]):
/// each device runs it on its own arguments, and collectives combine the
/// devices' values: [`Graph::all_reduce`] (and [`Graph::all_reduce_sum`],
/// for tensor parallelism), [`Graph::all_gather`], [`Graph::reduce_scatter`],
/// [`Graph::all_to_all`], [`Graph::ragged_all_to_all`],
/// [`Graph::collective_permute`] and [`Graph::collective_broadcast`]. They
/// are cross-replica collectives (no channel), as `jax.pmap` lowered them:
/// replica groups list replica numbers.
/// Cloning preserves existing values. Values appended after cloning belong
/// only to the branch that created them.
#[derive(Clone, Debug)]
pub struct Graph {
    argument_ids: Vec<u64>,
    node_ids: Vec<u64>,
    arguments: Vec<TensorSpec>,
    kernels: Vec<MosaicCall>,
    nodes: Vec<Node>,
    outputs: Vec<Value>,
    donations: Vec<(usize, usize)>,
    replicas: usize,
}

impl Default for Graph {
    fn default() -> Self {
        Self::replicated(1)
    }
}

impl Graph {
    /// An empty program for one device.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty program that `replicas` devices run together, each on its
    /// own arguments (`mhlo.num_replicas`).
    pub fn replicated(replicas: usize) -> Self {
        Self {
            argument_ids: Vec::new(),
            node_ids: Vec::new(),
            arguments: Vec::new(),
            kernels: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            donations: Vec::new(),
            replicas: replicas.max(1),
        }
    }

    /// Devices the program runs on.
    pub fn replicas(&self) -> usize {
        self.replicas
    }

    /// Adds an argument of type `spec`.
    pub fn argument(&mut self, spec: TensorSpec) -> Value {
        self.arguments.push(spec);
        let id = value_id();
        self.argument_ids.push(id);
        Value(Source::Argument(self.arguments.len() - 1), id)
    }

    /// Types of the arguments, in order.
    pub fn arguments(&self) -> &[TensorSpec] {
        &self.arguments
    }

    /// Type of `value`.
    pub fn spec(&self, value: Value) -> Result<&TensorSpec, GraphError> {
        match value.0 {
            Source::Argument(i) if self.argument_ids.get(i) == Some(&value.1) => {
                self.arguments.get(i)
            }
            Source::Result { node, index } if self.node_ids.get(node) == Some(&value.1) => {
                match self.nodes.get(node) {
                    Some(Node::Call { kernel, .. }) => {
                        self.kernels.get(*kernel).and_then(|k| k.results.get(index))
                    }
                    Some(Node::Op { spec, .. }) if index == 0 => Some(spec),
                    _ => None,
                }
            }
            _ => None,
        }
        .ok_or(GraphError::UnknownValue(value))
    }

    /// The sum of `value` over every replica of the program: what XLA's
    /// `all_reduce` gives each device. On one device, `value` itself.
    pub fn all_reduce_sum(&mut self, value: Value) -> Result<Value, GraphError> {
        self.all_reduce(value, ReduceOp::Sum, &Groups::All)
    }

    /// `value` combined with `op` over the replicas of each group, elementwise:
    /// every replica of a group gets the same result
    /// (`stablehlo.all_reduce`).
    pub fn all_reduce(
        &mut self,
        value: Value,
        op: ReduceOp,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        const NAME: &str = "stablehlo.all_reduce";
        let groups = groups.resolve(self.replicas)?;
        let spec = self.spec(value)?.clone();
        check_reduce(NAME, op, spec.dtype)?;
        Ok(self.push(Op::AllReduce { operand: value, reduce: op, groups }, spec))
    }

    /// The values of the replicas of each group concatenated along `dim`, in
    /// the order of the group (`stablehlo.all_gather`): dimension `dim`
    /// grows by the group size.
    pub fn all_gather(
        &mut self,
        value: Value,
        dim: usize,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        const NAME: &str = "stablehlo.all_gather";
        let groups = groups.resolve(self.replicas)?;
        let mut spec = self.collective_operand(NAME, value, &[dim])?;
        spec.dims[dim] *= group_size(&groups) as i64;
        Ok(self.push(Op::AllGather { operand: value, dim, groups }, spec))
    }

    /// `value` combined with `op` over the replicas of each group, then cut
    /// along `dim` into one piece per replica: the replica of rank `k` in
    /// its group gets piece `k` (`stablehlo.reduce_scatter`). The group size
    /// must divide dimension `dim`.
    pub fn reduce_scatter(
        &mut self,
        value: Value,
        dim: usize,
        op: ReduceOp,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        const NAME: &str = "stablehlo.reduce_scatter";
        let groups = groups.resolve(self.replicas)?;
        let mut spec = self.collective_operand(NAME, value, &[dim])?;
        check_reduce(NAME, op, spec.dtype)?;
        spec.dims[dim] = divide(NAME, &spec, dim, group_size(&groups))?;
        Ok(self.push(Op::ReduceScatter { operand: value, dim, reduce: op, groups }, spec))
    }

    /// Each replica cuts `value` along `split_dim` into one piece per
    /// replica of its group and sends piece `k` to the replica of rank `k`,
    /// which concatenates the pieces it gets along `concat_dim`, in the
    /// order of the group (`stablehlo.all_to_all`). The group size must
    /// divide dimension `split_dim`.
    pub fn all_to_all(
        &mut self,
        value: Value,
        split_dim: usize,
        concat_dim: usize,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        const NAME: &str = "stablehlo.all_to_all";
        let groups = groups.resolve(self.replicas)?;
        let mut spec = self.collective_operand(NAME, value, &[split_dim, concat_dim])?;
        let size = group_size(&groups);
        spec.dims[split_dim] = divide(NAME, &spec, split_dim, size)?;
        spec.dims[concat_dim] *= size as i64;
        Ok(self.push(Op::AllToAll { operand: value, split_dim, concat_dim, groups }, spec))
    }

    /// Sends `value` from replica `source` to replica `target` for each
    /// pair `(source, target)` (`stablehlo.collective_permute`). A replica
    /// sends and receives at most once; one that receives nothing gets
    /// zeros.
    pub fn collective_permute(
        &mut self,
        value: Value,
        pairs: &[(usize, usize)],
    ) -> Result<Value, GraphError> {
        const NAME: &str = "stablehlo.collective_permute";
        let refuse = |reason: String| GraphError::Operand { op: NAME.to_owned(), reason };
        let spec = self.spec(value)?.clone();
        if pairs.is_empty() {
            return Err(refuse("no pair (source, target)".to_owned()));
        }
        for (k, &(source, target)) in pairs.iter().enumerate() {
            if source >= self.replicas || target >= self.replicas {
                return Err(refuse(format!(
                    "pair ({source}, {target}) names a replica beyond the {} of the program",
                    self.replicas
                )));
            }
            if pairs[..k].iter().any(|&(s, t)| s == source || t == target) {
                return Err(refuse(format!(
                    "replica {source} sends, or replica {target} receives, more than once"
                )));
            }
        }
        Ok(self.push(Op::CollectivePermute { operand: value, pairs: pairs.to_vec() }, spec))
    }

    /// The value of the first replica of each group, on every replica of
    /// the group.
    ///
    /// libtpu does not implement `stablehlo.collective_broadcast` (torch_tpu
    /// broadcasts with an all-reduce for that reason), so the program
    /// gathers the group's values along a new leading dimension
    /// (`stablehlo.all_gather`) and keeps the first: exact for every type,
    /// for the price of moving every replica's value.
    pub fn collective_broadcast(
        &mut self,
        value: Value,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        let groups = groups.resolve(self.replicas)?;
        let spec = self.collective_operand("collective_broadcast", value, &[])?;
        Ok(self.push(Op::CollectiveBroadcast { operand: value, groups }, spec))
    }

    /// XLA's ragged all-to-all (`jax.lax.ragged_all_to_all`): slices of
    /// rows of `input` go to the other replicas of the group, which write
    /// them into a copy of their `output`.
    ///
    /// Element `j` of the four vectors (`s32` or `s64`, of one type, as long
    /// as a multiple of the group size `n`) concerns the replica of rank
    /// `j / (len / n)` in the group: this replica sends it rows
    /// `input_offsets[j] .. + send_sizes[j]`, which it writes at row
    /// `output_offsets[j]` of its result (an offset on the receiver), and
    /// receives `recv_sizes[j]` rows from it. Rows nobody writes keep the
    /// value of `output`. `input` and `output` differ in their first
    /// dimension only; the result has the type of `output`. Printed as the
    /// `ragged_all_to_all` custom call (typed FFI) JAX emits.
    #[allow(clippy::too_many_arguments)]
    pub fn ragged_all_to_all(
        &mut self,
        input: Value,
        output: Value,
        input_offsets: Value,
        send_sizes: Value,
        output_offsets: Value,
        recv_sizes: Value,
        groups: &Groups,
    ) -> Result<Value, GraphError> {
        const NAME: &str = "ragged_all_to_all";
        let refuse = |reason: String| GraphError::Operand { op: NAME.to_owned(), reason };
        let groups = groups.resolve(self.replicas)?;
        let data = self.collective_operand(NAME, input, &[0])?;
        let spec = self.collective_operand(NAME, output, &[0])?;
        if data.dtype != spec.dtype || data.dims[1..] != spec.dims[1..] {
            return Err(refuse(format!(
                "the input {} and the output {} differ in type or beyond their first dimension",
                tensor_type(&data),
                tensor_type(&spec)
            )));
        }
        let index = self.spec(input_offsets)?.clone();
        let size = group_size(&groups) as i64;
        let fits = matches!(index.dtype, DType::S32 | DType::S64)
            && index.dims.len() == 1
            && index.dims[0] > 0
            && index.dims[0] % size == 0;
        if !fits {
            return Err(refuse(format!(
                "offsets and sizes must be s32 or s64 vectors of a multiple of {size} \
                 elements, got {}",
                tensor_type(&index)
            )));
        }
        for vector in [send_sizes, output_offsets, recv_sizes] {
            let given = self.spec(vector)?;
            if given != &index {
                return Err(refuse(format!(
                    "offsets and sizes differ in type: {} and {}",
                    tensor_type(&index),
                    tensor_type(given)
                )));
            }
        }
        let operands = [input, output, input_offsets, send_sizes, output_offsets, recv_sizes];
        Ok(self.push(Op::RaggedAllToAll { operands, groups }, spec))
    }

    /// `value` converted to `dtype`, elementwise (`stablehlo.convert`).
    pub fn convert(&mut self, value: Value, dtype: DType) -> Result<Value, GraphError> {
        let spec = TensorSpec::new(dtype, self.spec(value)?.dims.clone());
        Ok(self.push(Op::Convert { operand: value }, spec))
    }

    /// `value` with dimensions `dims` (as many elements), in row-major order
    /// (`stablehlo.reshape`).
    pub fn reshape(&mut self, value: Value, dims: &[i64]) -> Result<Value, GraphError> {
        let from = self.collective_operand("stablehlo.reshape", value, &[])?;
        let count = |d: &[i64]| d.iter().product::<i64>();
        if dims.iter().any(|&d| d < 0) || count(dims) != count(&from.dims) {
            return Err(GraphError::Operand {
                op: "stablehlo.reshape".to_owned(),
                reason: format!("{} cannot become {dims:?}", tensor_type(&from)),
            });
        }
        let spec = TensorSpec::new(from.dtype, dims.to_vec());
        Ok(self.push(Op::Reshape { operand: value }, spec))
    }

    /// `value` with its dimensions in the order `permutation` gives:
    /// dimension `i` of the result is dimension `permutation[i]` of `value`
    /// (`stablehlo.transpose`).
    pub fn transpose(&mut self, value: Value, permutation: &[usize]) -> Result<Value, GraphError> {
        let from = self.collective_operand("stablehlo.transpose", value, &[])?;
        let mut seen = permutation.to_vec();
        seen.sort_unstable();
        if seen != (0..from.dims.len()).collect::<Vec<_>>() {
            return Err(GraphError::Operand {
                op: "stablehlo.transpose".to_owned(),
                reason: format!(
                    "{permutation:?} is not a permutation of {} dimensions",
                    from.dims.len()
                ),
            });
        }
        let dims: Vec<i64> = permutation.iter().map(|&p| from.dims[p]).collect();
        let spec = TensorSpec::new(from.dtype, dims);
        Ok(self.push(Op::Transpose { operand: value, permutation: permutation.to_vec() }, spec))
    }

    /// `lhs + rhs`, elementwise, of one type (`stablehlo.add`).
    pub fn add(&mut self, lhs: Value, rhs: Value) -> Result<Value, GraphError> {
        self.binary("stablehlo.add", lhs, rhs)
    }

    /// `lhs * rhs`, elementwise, of one type (`stablehlo.multiply`).
    pub fn multiply(&mut self, lhs: Value, rhs: Value) -> Result<Value, GraphError> {
        self.binary("stablehlo.multiply", lhs, rhs)
    }

    /// An array of type `spec` holding `value` everywhere
    /// (`stablehlo.constant`): rounded to the nearest value of a float type;
    /// an integer type needs an integer it can hold; a predicate is whether
    /// `value` is not zero.
    pub fn constant(&mut self, spec: TensorSpec, value: f64) -> Result<Value, GraphError> {
        let refuse =
            |reason: String| GraphError::Operand { op: "stablehlo.constant".to_owned(), reason };
        if !spec.is_static() {
            return Err(refuse(format!("{} has dynamic dimensions", tensor_type(&spec))));
        }
        let literal = literal(spec.dtype, value)
            .ok_or_else(|| refuse(format!("{value} is not a value of {}", spec.dtype)))?;
        Ok(self.push(Op::Constant { literal }, spec))
    }

    /// The elements `start[i] .. limit[i]` of each dimension `i`, by steps of
    /// `strides[i]` (`stablehlo.slice`).
    pub fn slice(
        &mut self,
        value: Value,
        start: &[i64],
        limit: &[i64],
        strides: &[i64],
    ) -> Result<Value, GraphError> {
        let from = self.collective_operand("stablehlo.slice", value, &[])?;
        let rank = from.dims.len();
        let fits = start.len() == rank
            && limit.len() == rank
            && strides.len() == rank
            && (0..rank).all(|i| {
                0 <= start[i] && start[i] <= limit[i] && limit[i] <= from.dims[i] && strides[i] > 0
            });
        if !fits {
            return Err(GraphError::Operand {
                op: "stablehlo.slice".to_owned(),
                reason: format!(
                    "{start:?}..{limit:?} by {strides:?} is not inside {}",
                    tensor_type(&from)
                ),
            });
        }
        let dims: Vec<i64> =
            (0..rank).map(|i| (limit[i] - start[i] + strides[i] - 1) / strides[i]).collect();
        let spec = TensorSpec::new(from.dtype, dims);
        let op = Op::Slice {
            operand: value,
            start: start.to_vec(),
            limit: limit.to_vec(),
            strides: strides.to_vec(),
        };
        Ok(self.push(op, spec))
    }

    /// `value` with `low[i]` elements of value `fill` before dimension `i` and
    /// `high[i]` after it (`stablehlo.pad`, without interior padding).
    pub fn pad(
        &mut self,
        value: Value,
        low: &[i64],
        high: &[i64],
        fill: f64,
    ) -> Result<Value, GraphError> {
        let refuse =
            |reason: String| GraphError::Operand { op: "stablehlo.pad".to_owned(), reason };
        let from = self.collective_operand("stablehlo.pad", value, &[])?;
        let rank = from.dims.len();
        if low.len() != rank || high.len() != rank || low.iter().chain(high).any(|&p| p < 0) {
            return Err(refuse(format!("{low:?} / {high:?} do not pad {}", tensor_type(&from))));
        }
        let literal = literal(from.dtype, fill)
            .ok_or_else(|| refuse(format!("{fill} is not a value of {}", from.dtype)))?;
        let dims: Vec<i64> = (0..rank).map(|i| low[i] + from.dims[i] + high[i]).collect();
        let spec = TensorSpec::new(from.dtype, dims);
        Ok(self.push(
            Op::Pad { operand: value, low: low.to_vec(), high: high.to_vec(), literal },
            spec,
        ))
    }

    /// `value` broadcast to dimensions `dims`: dimension `i` of `value`
    /// becomes dimension `map[i]` of the result, which it must equal or be 1
    /// (`stablehlo.broadcast_in_dim`).
    pub fn broadcast_in_dim(
        &mut self,
        value: Value,
        map: &[usize],
        dims: &[i64],
    ) -> Result<Value, GraphError> {
        let from = self.collective_operand("stablehlo.broadcast_in_dim", value, &[])?;
        let mut targets = map.to_vec();
        targets.sort_unstable();
        targets.dedup();
        let fits = map.len() == from.dims.len()
            && targets.len() == map.len()
            && dims.iter().all(|&d| d >= 0)
            && map
                .iter()
                .zip(&from.dims)
                .all(|(&m, &d)| m < dims.len() && (d == 1 || d == dims[m]));
        if !fits {
            return Err(GraphError::Operand {
                op: "stablehlo.broadcast_in_dim".to_owned(),
                reason: format!("{} cannot go to {dims:?} through {map:?}", tensor_type(&from)),
            });
        }
        let spec = TensorSpec::new(from.dtype, dims.to_vec());
        Ok(self.push(Op::BroadcastInDim { operand: value, map: map.to_vec() }, spec))
    }

    /// The values one after the other along dimension `dim`; they must agree
    /// in type and in every other dimension (`stablehlo.concatenate`).
    pub fn concatenate(&mut self, values: &[Value], dim: usize) -> Result<Value, GraphError> {
        let refuse =
            |reason: String| GraphError::Operand { op: "stablehlo.concatenate".to_owned(), reason };
        let Some(&first) = values.first() else {
            return Err(refuse("nothing to concatenate".to_owned()));
        };
        let mut spec = self.collective_operand("stablehlo.concatenate", first, &[dim])?;
        spec.dims[dim] = 0;
        for &value in values {
            let given = self.collective_operand("stablehlo.concatenate", value, &[dim])?;
            let fits = given.dtype == spec.dtype
                && given.dims.len() == spec.dims.len()
                && (0..spec.dims.len()).all(|i| i == dim || given.dims[i] == spec.dims[i]);
            if !fits {
                return Err(refuse(format!(
                    "{} does not fit along dimension {dim}",
                    tensor_type(&given)
                )));
            }
            spec.dims[dim] += given.dims[dim];
        }
        Ok(self.push(Op::Concatenate { operands: values.to_vec(), dim }, spec))
    }

    /// `value` with the order of the elements along each of `dims` reversed
    /// (`stablehlo.reverse`).
    pub fn reverse(&mut self, value: Value, dims: &[usize]) -> Result<Value, GraphError> {
        let spec = self.collective_operand("stablehlo.reverse", value, dims)?;
        Ok(self.push(Op::Reverse { operand: value, dims: dims.to_vec() }, spec))
    }

    /// An array of type `spec` whose elements are their index along `dim`
    /// (`stablehlo.iota`).
    pub fn iota(&mut self, spec: TensorSpec, dim: usize) -> Result<Value, GraphError> {
        if !spec.is_static() || dim >= spec.dims.len() {
            return Err(GraphError::Operand {
                op: "stablehlo.iota".to_owned(),
                reason: format!("{} has no static dimension {dim}", tensor_type(&spec)),
            });
        }
        Ok(self.push(Op::Iota { dim }, spec))
    }

    fn binary(&mut self, name: &'static str, lhs: Value, rhs: Value) -> Result<Value, GraphError> {
        let spec = self.spec(lhs)?.clone();
        let given = self.spec(rhs)?;
        if given != &spec {
            return Err(GraphError::OperandType {
                kernel: name.to_owned(),
                index: 1,
                expected: tensor_type(&spec),
                given: tensor_type(given),
            });
        }
        Ok(self.push(Op::Binary { name, lhs, rhs }, spec))
    }

    /// The type of `value`, which a collective named `op` takes along
    /// dimensions `dims`: they must exist, and every dimension be static.
    fn collective_operand(
        &self,
        op: &str,
        value: Value,
        dims: &[usize],
    ) -> Result<TensorSpec, GraphError> {
        let spec = self.spec(value)?.clone();
        let refuse = |reason: String| GraphError::Operand { op: op.to_owned(), reason };
        if !spec.is_static() {
            return Err(refuse(format!("{} has dynamic dimensions", tensor_type(&spec))));
        }
        if let Some(&dim) = dims.iter().find(|&&d| d >= spec.dims.len()) {
            return Err(refuse(format!("{} has no dimension {dim}", tensor_type(&spec))));
        }
        Ok(spec)
    }

    fn push(&mut self, op: Op, spec: TensorSpec) -> Value {
        self.nodes.push(Node::Op { op: Box::new(op), spec });
        let id = value_id();
        self.node_ids.push(id);
        Value(Source::Result { node: self.nodes.len() - 1, index: 0 }, id)
    }

    /// Calls `kernel` on `operands`, which must have the types it declares,
    /// and returns its results.
    pub fn call(
        &mut self,
        kernel: &MosaicCall,
        operands: &[Value],
    ) -> Result<Vec<Value>, GraphError> {
        if operands.len() != kernel.operands.len() {
            return Err(GraphError::OperandCount {
                kernel: kernel.kernel_name.clone(),
                expected: kernel.operands.len(),
                given: operands.len(),
            });
        }
        for (index, (&value, expected)) in operands.iter().zip(&kernel.operands).enumerate() {
            let given = self.spec(value)?;
            if given != expected {
                return Err(GraphError::OperandType {
                    kernel: kernel.kernel_name.clone(),
                    index,
                    expected: tensor_type(expected),
                    given: tensor_type(given),
                });
            }
        }
        let id = match self.kernels.iter().position(|k| k == kernel) {
            Some(id) => id,
            None => {
                self.kernels.push(kernel.clone());
                self.kernels.len() - 1
            }
        };
        let node = self.nodes.len();
        self.nodes.push(Node::Call { kernel: id, operands: operands.to_vec() });
        let value_id = value_id();
        self.node_ids.push(value_id);
        Ok((0..kernel.results.len())
            .map(|index| Value(Source::Result { node, index }, value_id))
            .collect())
    }

    /// Makes `value` the next output of the program; returns its position.
    pub fn output(&mut self, value: Value) -> Result<usize, GraphError> {
        self.spec(value)?;
        self.outputs.push(value);
        Ok(self.outputs.len() - 1)
    }

    /// Types of the outputs, in order.
    pub fn output_specs(&self) -> Vec<TensorSpec> {
        self.outputs.iter().filter_map(|&v| self.spec(v).ok().cloned()).collect()
    }

    /// Lets output `output` reuse the buffer of `argument`, which must be an
    /// argument of the same type (`jax.jit(donate_argnums=...)`). The caller
    /// then gives the argument up when it runs the program.
    pub fn donate(&mut self, argument: Value, output: usize) -> Result<(), GraphError> {
        let refuse =
            |reason: &str| GraphError::Donation { argument, output, reason: reason.to_owned() };
        let Source::Argument(index) = argument.0 else {
            return Err(refuse("only arguments can be donated"));
        };
        let given = self.spec(argument)?;
        let target = self.outputs.get(output).ok_or_else(|| refuse("no such output"))?;
        if self.spec(*target)? != given {
            return Err(refuse("the types differ"));
        }
        if self.donations.iter().any(|&(a, o)| a == index || o == output) {
            return Err(refuse("the argument or the output already has a donation"));
        }
        self.donations.push((index, output));
        Ok(())
    }

    /// Pairs `(argument, output)` declared by [`Graph::donate`].
    pub fn donations(&self) -> &[(usize, usize)] {
        &self.donations
    }

    /// Kernel calls in the program.
    pub fn call_count(&self) -> usize {
        self.nodes.iter().filter(|n| matches!(n, Node::Call { .. })).count()
    }

    /// Distinct kernels among the calls.
    pub fn kernel_count(&self) -> usize {
        self.kernels.len()
    }

    /// Prints the program as a StableHLO module: `@main` runs the calls in
    /// order, each distinct kernel is a private function wrapping its
    /// `tpu_custom_call`.
    pub fn to_stablehlo(&self, module_name: &str) -> String {
        let args: Vec<String> = self
            .arguments
            .iter()
            .enumerate()
            .map(|(i, t)| match self.donations.iter().find(|&&(a, _)| a == i) {
                Some((_, output)) => {
                    format!("%arg{i}: {} {{tf.aliasing_output = {output} : i32}}", tensor_type(t))
                }
                None => format!("%arg{i}: {}", tensor_type(t)),
            })
            .collect();
        let output_types: Vec<String> = self.output_specs().iter().map(tensor_type).collect();

        let mut out = String::new();
        // `write!` into a `String` cannot fail.
        let _ = writeln!(out, "{}", module_header(module_name, self.replicas));
        let _ = writeln!(
            out,
            "  func.func public @main({}) -> {} {{",
            args.join(", "),
            result_list(&output_types)
        );
        for (i, node) in self.nodes.iter().enumerate() {
            match node {
                Node::Call { kernel: id, operands } => {
                    let kernel = &self.kernels[*id];
                    let operands: Vec<String> = operands.iter().map(|&v| self.name(v)).collect();
                    let operand_types: Vec<String> =
                        kernel.operands.iter().map(tensor_type).collect();
                    let result_types: Vec<String> =
                        kernel.results.iter().map(tensor_type).collect();
                    let defined = match kernel.results.len() {
                        0 => String::new(),
                        1 => format!("%{i} = "),
                        n => format!("%{i}:{n} = "),
                    };
                    let _ = writeln!(
                        out,
                        "    {defined}func.call @{}({}) : ({}) -> {}",
                        function_name(*id, kernel),
                        operands.join(", "),
                        operand_types.join(", "),
                        result_list(&result_types)
                    );
                }
                Node::Op { op, spec } => {
                    let _ = writeln!(out, "    {}", self.op_text(i, op, spec));
                }
            }
        }
        if self.outputs.is_empty() {
            let _ = writeln!(out, "    return");
        } else {
            let values: Vec<String> = self.outputs.iter().map(|&v| self.name(v)).collect();
            let _ = writeln!(out, "    return {} : {}", values.join(", "), output_types.join(", "));
        }
        let _ = writeln!(out, "  }}");
        for (id, kernel) in self.kernels.iter().enumerate() {
            let params: Vec<String> = kernel
                .operands
                .iter()
                .enumerate()
                .map(|(i, t)| format!("%arg{i}: {}", tensor_type(t)))
                .collect();
            let names: Vec<String> =
                (0..kernel.operands.len()).map(|i| format!("%arg{i}")).collect();
            let result_types: Vec<String> = kernel.results.iter().map(tensor_type).collect();
            let _ = writeln!(
                out,
                "  func.func private @{}({}) -> {} {{",
                function_name(id, kernel),
                params.join(", "),
                result_list(&result_types)
            );
            let _ = writeln!(out, "    {}", kernel.custom_call_op("0", &names));
            let _ = writeln!(
                out,
                "    return {} : {}",
                kernel.result_values("0").join(", "),
                result_types.join(", ")
            );
            let _ = writeln!(out, "  }}");
        }
        let _ = writeln!(out, "}}");
        out
    }

    /// The lines of node `i`, operation `op` of result type `spec`, in
    /// `@main` (indented after the first line). Collectives are printed as
    /// `jax.pmap` printed them: generic form, replica groups, no channel.
    fn op_text(&self, i: usize, op: &Op, spec: &TensorSpec) -> String {
        let ty = tensor_type(spec);
        match op {
            Op::AllReduce { operand, reduce, groups } => format!(
                "%{i} = \"stablehlo.all_reduce\"({}) {} {{replica_groups = {}}} : ({ty}) -> {ty}",
                self.name(*operand),
                reducer(i, *reduce, spec.dtype),
                groups_attr(groups)
            ),
            Op::AllGather { operand, dim, groups } => format!(
                "%{i} = \"stablehlo.all_gather\"({}) {{all_gather_dim = {dim} : i64, \
                 replica_groups = {}}} : ({}) -> {ty}",
                self.name(*operand),
                groups_attr(groups),
                self.type_of(*operand)
            ),
            Op::ReduceScatter { operand, dim, reduce, groups } => format!(
                "%{i} = \"stablehlo.reduce_scatter\"({}) {} {{replica_groups = {}, \
                 scatter_dimension = {dim} : i64}} : ({}) -> {ty}",
                self.name(*operand),
                reducer(i, *reduce, spec.dtype),
                groups_attr(groups),
                self.type_of(*operand)
            ),
            Op::AllToAll { operand, split_dim, concat_dim, groups } => format!(
                "%{i} = \"stablehlo.all_to_all\"({}) {{concat_dimension = {concat_dim} : i64, \
                 replica_groups = {}, split_count = {} : i64, split_dimension = {split_dim} \
                 : i64}} : ({}) -> {ty}",
                self.name(*operand),
                groups_attr(groups),
                group_size(groups),
                self.type_of(*operand)
            ),
            Op::CollectivePermute { operand, pairs } => {
                let rows: Vec<String> = pairs.iter().map(|(s, t)| format!("[{s}, {t}]")).collect();
                format!(
                    "%{i} = \"stablehlo.collective_permute\"({}) {{source_target_pairs = \
                     dense<[{}]> : tensor<{}x2xi64>}} : ({ty}) -> {ty}",
                    self.name(*operand),
                    rows.join(", "),
                    pairs.len()
                )
            }
            Op::CollectiveBroadcast { operand, groups } => {
                let mut one = spec.clone();
                one.dims.insert(0, 1);
                let mut every = spec.clone();
                every.dims.insert(0, group_size(groups) as i64);
                let rank = one.dims.len();
                let limits: Vec<String> = one.dims.iter().map(i64::to_string).collect();
                let (one, every) = (tensor_type(&one), tensor_type(&every));
                format!(
                    "%bcast{i}_one = stablehlo.reshape {} : ({ty}) -> {one}\n    \
                     %bcast{i}_all = \"stablehlo.all_gather\"(%bcast{i}_one) {{all_gather_dim \
                     = 0 : i64, replica_groups = {}}} : ({one}) -> {every}\n    \
                     %bcast{i}_first = \"stablehlo.slice\"(%bcast{i}_all) {{limit_indices = \
                     array<i64: {}>, start_indices = array<i64: {}>, strides = array<i64: {}>}} \
                     : ({every}) -> {one}\n    \
                     %{i} = stablehlo.reshape %bcast{i}_first : ({one}) -> {ty}",
                    self.name(*operand),
                    groups_attr(groups),
                    limits.join(", "),
                    vec!["0"; rank].join(", "),
                    vec!["1"; rank].join(", ")
                )
            }
            Op::RaggedAllToAll { operands, groups } => {
                let names: Vec<String> = operands.iter().map(|&v| self.name(v)).collect();
                let types: Vec<String> = operands.iter().map(|&v| self.type_of(v)).collect();
                // XLA's translation reads `channel_id` unconditionally (it
                // crashes without one) and makes a channel of it only if it
                // is positive: 0 keeps the collective cross-replica.
                format!(
                    "%{i} = stablehlo.custom_call @ragged_all_to_all({}) {{api_version = 4 : \
                     i32, backend_config = {{channel_id = 0 : i64, replica_groups = {}}}}} : \
                     ({}) -> {ty}",
                    names.join(", "),
                    groups_attr(groups),
                    types.join(", ")
                )
            }
            Op::Convert { operand } => format!(
                "%{i} = stablehlo.convert {} : ({}) -> {ty}",
                self.name(*operand),
                self.type_of(*operand)
            ),
            Op::Binary { name, lhs, rhs } => {
                format!("%{i} = {name} {}, {} : {ty}", self.name(*lhs), self.name(*rhs))
            }
            Op::Constant { literal } => {
                format!("%{i} = stablehlo.constant dense<{literal}> : {ty}")
            }
            Op::Reshape { operand } => format!(
                "%{i} = stablehlo.reshape {} : ({}) -> {ty}",
                self.name(*operand),
                self.type_of(*operand)
            ),
            Op::Transpose { operand, permutation } => {
                let dims: Vec<String> = permutation.iter().map(|p| p.to_string()).collect();
                format!(
                    "%{i} = stablehlo.transpose {}, dims = [{}] : ({}) -> {ty}",
                    self.name(*operand),
                    dims.join(", "),
                    self.type_of(*operand)
                )
            }
            Op::Slice { operand, start, limit, strides } => {
                let ranges: Vec<String> = (0..start.len())
                    .map(|d| format!("{}:{}:{}", start[d], limit[d], strides[d]))
                    .collect();
                format!(
                    "%{i} = stablehlo.slice {} [{}] : ({}) -> {ty}",
                    self.name(*operand),
                    ranges.join(", "),
                    self.type_of(*operand)
                )
            }
            Op::Pad { operand, low, high, literal } => {
                let scalar = format!("tensor<{}>", spec.dtype.stablehlo_name());
                format!(
                    "%pad{i} = stablehlo.constant dense<{literal}> : {scalar}\n    \
                     %{i} = stablehlo.pad {}, %pad{i}, low = {}, high = {}, interior = {} : \
                     ({}, {scalar}) -> {ty}",
                    self.name(*operand),
                    list(low),
                    list(high),
                    list(&vec![0; low.len()]),
                    self.type_of(*operand)
                )
            }
            Op::BroadcastInDim { operand, map } => format!(
                "%{i} = stablehlo.broadcast_in_dim {}, dims = {} : ({}) -> {ty}",
                self.name(*operand),
                list(map),
                self.type_of(*operand)
            ),
            Op::Concatenate { operands, dim } => {
                let names: Vec<String> = operands.iter().map(|&v| self.name(v)).collect();
                let types: Vec<String> = operands.iter().map(|&v| self.type_of(v)).collect();
                format!(
                    "%{i} = stablehlo.concatenate {}, dim = {dim} : ({}) -> {ty}",
                    names.join(", "),
                    types.join(", ")
                )
            }
            Op::Reverse { operand, dims } => {
                format!(
                    "%{i} = stablehlo.reverse {}, dims = {} : {ty}",
                    self.name(*operand),
                    list(dims)
                )
            }
            Op::Iota { dim } => format!("%{i} = stablehlo.iota dim = {dim} : {ty}"),
        }
    }

    /// The printed type of `value`.
    fn type_of(&self, value: Value) -> String {
        self.spec(value).map(tensor_type).unwrap_or_default()
    }

    /// The SSA name of `value` in `@main`.
    fn name(&self, value: Value) -> String {
        match value.0 {
            Source::Argument(i) => format!("%arg{i}"),
            Source::Result { node, index } => {
                let results = match &self.nodes[node] {
                    Node::Call { kernel, .. } => self.kernels[*kernel].results.len(),
                    Node::Op { .. } => 1,
                };
                if results == 1 { format!("%{node}") } else { format!("%{node}#{index}") }
            }
        }
    }
}

/// Refuses a reduction `op` of `dtype` values in operation `name`.
fn check_reduce(name: &str, op: ReduceOp, dtype: DType) -> Result<(), GraphError> {
    if op.accepts(dtype) {
        Ok(())
    } else {
        Err(GraphError::Operand {
            op: name.to_owned(),
            reason: format!("{op:?} needs integers or predicates, got {dtype}"),
        })
    }
}

/// Dimension `dim` of `spec` cut into `parts`, which must divide it.
fn divide(name: &str, spec: &TensorSpec, dim: usize, parts: usize) -> Result<i64, GraphError> {
    let extent = spec.dims[dim];
    if extent % parts as i64 == 0 {
        Ok(extent / parts as i64)
    } else {
        Err(GraphError::Operand {
            op: name.to_owned(),
            reason: format!(
                "dimension {dim} of {} is not a multiple of the group size {parts}",
                tensor_type(spec)
            ),
        })
    }
}

/// `[a, b, c]`, the list of an attribute such as `dims` or `low`.
fn list<T: std::fmt::Display>(values: &[T]) -> String {
    let values: Vec<String> = values.iter().map(T::to_string).collect();
    format!("[{}]", values.join(", "))
}

/// Size of each group (checked groups have one).
fn group_size(groups: &[Vec<usize>]) -> usize {
    groups.first().map_or(1, Vec::len)
}

/// `replica_groups` as StableHLO prints it: `dense<[[0, 1], [2, 3]]> :
/// tensor<2x2xi64>`.
fn groups_attr(groups: &[Vec<usize>]) -> String {
    let rows: Vec<String> = groups
        .iter()
        .map(|g| format!("[{}]", g.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")))
        .collect();
    format!("dense<[{}]> : tensor<{}x{}xi64>", rows.join(", "), groups.len(), group_size(groups))
}

/// The region of node `i` that combines two `dtype` values with `op`.
fn reducer(i: usize, op: ReduceOp, dtype: DType) -> String {
    let scalar = format!("tensor<{}>", dtype.stablehlo_name());
    let p = format!("{}{i}", op.short_name());
    format!(
        "({{\n    ^bb0(%{p}_a: {scalar}, %{p}_b: {scalar}):\n      \
         %{p} = {} %{p}_a, %{p}_b : {scalar}\n      \
         stablehlo.return %{p} : {scalar}\n    }})",
        op.stablehlo_op()
    )
}

/// `value` as the literal of a `dtype` array: floats as their bits in
/// hexadecimal, which MLIR reads exactly; `None` if an integer type cannot
/// hold it.
fn literal(dtype: DType, value: f64) -> Option<String> {
    match dtype {
        DType::F32 => Some(format!("0x{:08X}", (value as f32).to_bits())),
        DType::BF16 => Some(format!("0x{:04X}", Bf16::from_f32(value as f32).0)),
        DType::F16 => Some(format!("0x{:04X}", F16::from_f32(value as f32).0)),
        DType::Pred => Some((value != 0.0).to_string()),
        _ => {
            let bits = dtype.bit_width() as i32;
            let (low, high) = if dtype.is_signed_integer() {
                (-(2f64.powi(bits - 1)), 2f64.powi(bits - 1))
            } else {
                (0.0, 2f64.powi(bits))
            };
            // Infinities and NaN have no integral part either.
            (value.fract() == 0.0 && value >= low && value < high)
                .then(|| (value as i128).to_string())
        }
    }
}

/// The private function of kernel number `id`, named after the kernel for
/// readability.
fn function_name(id: usize, kernel: &MosaicCall) -> String {
    let name: String = kernel
        .kernel_name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect();
    format!("k{id}_{name}")
}

#[cfg(test)]
mod tests {
    use tpu_types::spec;

    use super::*;

    fn add() -> MosaicCall {
        let t = spec::f32([8, 128]);
        MosaicCall::new("add", b"A".to_vec(), vec![t.clone(), t.clone()], vec![t])
    }

    fn update() -> MosaicCall {
        let (row, cache) = (spec::f32([8, 128]), spec::f32([64, 128]));
        let mut call = MosaicCall::new(
            "update",
            b"U".to_vec(),
            vec![row.clone(), cache.clone()],
            vec![cache, row],
        );
        call.aliases = vec![(1, 0)];
        call
    }

    #[test]
    fn values_cannot_cross_graphs_or_diverging_clones() {
        let mut a = Graph::new();
        let shared = a.argument(TensorSpec::new(DType::F32, [8, 128]));
        let mut b = Graph::new();
        b.argument(TensorSpec::new(DType::S32, [16, 128]));
        assert_eq!(b.spec(shared), Err(GraphError::UnknownValue(shared)));
        assert_eq!(b.output(shared), Err(GraphError::UnknownValue(shared)));
        let mut clone = a.clone();
        assert_eq!(clone.spec(shared), a.spec(shared));
        let left = a.argument(TensorSpec::new(DType::F32, [8, 128]));
        let right = clone.argument(TensorSpec::new(DType::F32, [8, 128]));
        assert_ne!(left, right);
        assert!(clone.spec(left).is_err());
        assert!(a.spec(right).is_err());
        let left = a.convert(shared, DType::S32).unwrap();
        let right = clone.convert(shared, DType::S32).unwrap();
        assert!(clone.spec(left).is_err());
        assert!(a.spec(right).is_err());
    }

    #[test]
    fn calls_share_one_function_per_kernel() {
        let mut g = Graph::new();
        let x = g.argument(spec::f32([8, 128]));
        let y = g.argument(spec::f32([8, 128]));
        let cache = g.argument(spec::f32([64, 128]));
        let [z] = g.call(&add(), &[x, y]).unwrap().try_into().unwrap();
        let [z] = g.call(&add(), &[z, y]).unwrap().try_into().unwrap();
        let [cache_out, echo] = g.call(&update(), &[z, cache]).unwrap().try_into().unwrap();
        assert_eq!(g.output(echo), Ok(0));
        assert_eq!(g.output(cache_out), Ok(1));
        g.donate(cache, 1).unwrap();
        assert_eq!((g.call_count(), g.kernel_count()), (3, 2));

        let text = g.to_stablehlo("m");
        assert!(text.contains(
            "func.func public @main(%arg0: tensor<8x128xf32>, %arg1: tensor<8x128xf32>, \
             %arg2: tensor<64x128xf32> {tf.aliasing_output = 1 : i32}) \
             -> (tensor<8x128xf32>, tensor<64x128xf32>) {"
        ));
        assert!(text.contains(
            "    %0 = func.call @k0_add(%arg0, %arg1) : (tensor<8x128xf32>, tensor<8x128xf32>) \
             -> tensor<8x128xf32>\n"
        ));
        assert!(text.contains("    %1 = func.call @k0_add(%0, %arg1) :"));
        assert!(text.contains(
            "    %2:2 = func.call @k1_update(%1, %arg2) : (tensor<8x128xf32>, \
             tensor<64x128xf32>) -> (tensor<64x128xf32>, tensor<8x128xf32>)\n"
        ));
        assert!(text.contains("    return %2#1, %2#0 : tensor<8x128xf32>, tensor<64x128xf32>\n"));
        assert_eq!(text.matches("func.func private @k0_add(").count(), 1);
        assert!(text.contains(
            "  func.func private @k1_update(%arg0: tensor<8x128xf32>, %arg1: tensor<64x128xf32>) \
             -> (tensor<64x128xf32>, tensor<8x128xf32>) {\n    %0:2 = stablehlo.custom_call \
             @tpu_custom_call(%arg0, %arg1)"
        ));
        assert!(text.contains(
            "operand_index = 1, operand_tuple_indices = []>], result_layouts = [dense<[1, 0]> : \
             tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>]}"
        ));
        assert!(text.contains("    return %0#0, %0#1 : tensor<64x128xf32>, tensor<8x128xf32>\n"));
    }

    #[test]
    fn replicated_programs_sum_over_devices() {
        let mut g = Graph::replicated(4);
        let x = g.argument(spec::f32([8, 128]));
        let residual = g.argument(spec::bf16([8, 128]));
        let [y] = g.call(&add(), &[x, x]).unwrap().try_into().unwrap();
        let total = g.all_reduce_sum(y).unwrap();
        let widened = g.convert(residual, DType::F32).unwrap();
        let sum = g.add(total, widened).unwrap();
        let narrowed = g.convert(sum, DType::BF16).unwrap();
        g.output(narrowed).unwrap();
        assert!(g.add(total, residual).is_err());
        assert_eq!(g.call_count(), 1);
        let text = g.to_stablehlo("m");
        assert!(text.contains("mhlo.num_replicas = 4 : i32"));
        assert!(text.contains(
            "    %1 = \"stablehlo.all_reduce\"(%0) ({\n    ^bb0(%sum1_a: tensor<f32>, \
             %sum1_b: tensor<f32>):\n      %sum1 = stablehlo.add %sum1_a, %sum1_b : \
             tensor<f32>\n      stablehlo.return %sum1 : tensor<f32>\n    }) {replica_groups \
             = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>} : (tensor<8x128xf32>) -> \
             tensor<8x128xf32>\n"
        ));
        assert!(text.contains(
            "    %2 = stablehlo.convert %arg1 : (tensor<8x128xbf16>) -> tensor<8x128xf32>\n"
        ));
        assert!(text.contains("    %3 = stablehlo.add %1, %2 : tensor<8x128xf32>\n"));
        assert!(text.contains("    return %4 : tensor<8x128xbf16>\n"));
    }

    /// Every collective on 8 replicas. The expected lines were parsed and
    /// verified with jaxlib's StableHLO, and the module compiled and run on
    /// 8 CPU replicas of XLA, results checked against numpy.
    #[test]
    fn collectives_print_like_jax() {
        let shuffled = Groups::Explicit(vec![vec![4, 0, 1, 3], vec![5, 2, 6, 7]]);
        let mut g = Graph::replicated(8);
        let x = g.argument(spec::s32([8, 128]));
        let max = g.all_reduce(x, ReduceOp::Max, &shuffled).unwrap();
        let gathered = g.all_gather(max, 1, &shuffled).unwrap();
        let scattered = g.reduce_scatter(gathered, 1, ReduceOp::Xor, &Groups::All).unwrap();
        let swapped = g.all_to_all(scattered, 0, 1, &shuffled).unwrap();
        let ring: Vec<(usize, usize)> = (0..8).map(|r| (r, (r + 1) % 8)).collect();
        let shifted = g.collective_permute(swapped, &ring).unwrap();
        let first = g.collective_broadcast(shifted, &shuffled).unwrap();
        let data = g.argument(spec::f32([12, 128]));
        let init = g.argument(spec::f32([13, 128]));
        let offsets = [g.argument(spec::s32([8])), g.argument(spec::s32([8]))];
        let sizes = [g.argument(spec::s32([8])), g.argument(spec::s32([8]))];
        let strided = Groups::Explicit(vec![vec![0, 2, 4, 6], vec![1, 3, 5, 7]]);
        let ragged = g
            .ragged_all_to_all(data, init, offsets[0], sizes[0], offsets[1], sizes[1], &strided)
            .unwrap();
        let eighth = g.constant(spec::f32([13, 128]), 0.125).unwrap();
        let scaled = g.multiply(ragged, eighth).unwrap();
        assert_eq!(g.spec(gathered).unwrap(), &spec::s32([8, 512]));
        assert_eq!(g.spec(scattered).unwrap(), &spec::s32([8, 64]));
        assert_eq!(g.spec(swapped).unwrap(), &spec::s32([2, 256]));
        g.output(first).unwrap();
        g.output(scaled).unwrap();
        let text = g.to_stablehlo("m");
        assert!(text.contains(
            "    %0 = \"stablehlo.all_reduce\"(%arg0) ({\n    ^bb0(%max0_a: tensor<i32>, \
             %max0_b: tensor<i32>):\n      %max0 = stablehlo.maximum %max0_a, %max0_b : \
             tensor<i32>\n      stablehlo.return %max0 : tensor<i32>\n    }) {replica_groups \
             = dense<[[4, 0, 1, 3], [5, 2, 6, 7]]> : tensor<2x4xi64>} : (tensor<8x128xi32>) -> \
             tensor<8x128xi32>\n"
        ));
        assert!(text.contains(
            "    %1 = \"stablehlo.all_gather\"(%0) {all_gather_dim = 1 : i64, replica_groups = \
             dense<[[4, 0, 1, 3], [5, 2, 6, 7]]> : tensor<2x4xi64>} : (tensor<8x128xi32>) -> \
             tensor<8x512xi32>\n"
        ));
        assert!(text.contains(
            "    %2 = \"stablehlo.reduce_scatter\"(%1) ({\n    ^bb0(%xor2_a: tensor<i32>, \
             %xor2_b: tensor<i32>):\n      %xor2 = stablehlo.xor %xor2_a, %xor2_b : \
             tensor<i32>\n      stablehlo.return %xor2 : tensor<i32>\n    }) {replica_groups \
             = dense<[[0, 1, 2, 3, 4, 5, 6, 7]]> : tensor<1x8xi64>, scatter_dimension = 1 : \
             i64} : (tensor<8x512xi32>) -> tensor<8x64xi32>\n"
        ));
        assert!(text.contains(
            "    %3 = \"stablehlo.all_to_all\"(%2) {concat_dimension = 1 : i64, replica_groups = \
             dense<[[4, 0, 1, 3], [5, 2, 6, 7]]> : tensor<2x4xi64>, split_count = 4 : i64, \
             split_dimension = 0 : i64} : (tensor<8x64xi32>) -> tensor<2x256xi32>\n"
        ));
        assert!(text.contains(
            "    %4 = \"stablehlo.collective_permute\"(%3) {source_target_pairs = dense<[[0, 1], \
             [1, 2], [2, 3], [3, 4], [4, 5], [5, 6], [6, 7], [7, 0]]> : tensor<8x2xi64>} : \
             (tensor<2x256xi32>) -> tensor<2x256xi32>\n"
        ));
        assert!(text.contains(
            "    %bcast5_one = stablehlo.reshape %4 : (tensor<2x256xi32>) -> \
             tensor<1x2x256xi32>\n    %bcast5_all = \"stablehlo.all_gather\"(%bcast5_one) \
             {all_gather_dim = 0 : i64, replica_groups = dense<[[4, 0, 1, 3], [5, 2, 6, 7]]> : \
             tensor<2x4xi64>} : (tensor<1x2x256xi32>) -> tensor<4x2x256xi32>\n    \
             %bcast5_first = \"stablehlo.slice\"(%bcast5_all) {limit_indices = array<i64: 1, \
             2, 256>, start_indices = array<i64: 0, 0, 0>, strides = array<i64: 1, 1, 1>} : \
             (tensor<4x2x256xi32>) -> tensor<1x2x256xi32>\n    %5 = stablehlo.reshape \
             %bcast5_first : (tensor<1x2x256xi32>) -> tensor<2x256xi32>\n"
        ));
        assert!(text.contains(
            "    %6 = stablehlo.custom_call @ragged_all_to_all(%arg1, %arg2, %arg3, %arg5, \
             %arg4, %arg6) {api_version = 4 : i32, backend_config = {channel_id = 0 : i64, \
             replica_groups = dense<[[0, 2, 4, 6], [1, 3, 5, 7]]> : tensor<2x4xi64>}} : \
             (tensor<12x128xf32>, \
             tensor<13x128xf32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>, tensor<8xi32>) \
             -> tensor<13x128xf32>\n"
        ));
        assert!(text.contains(
            "    %7 = stablehlo.constant dense<0x3E000000> : tensor<13x128xf32>\n    \
             %8 = stablehlo.multiply %6, %7 : tensor<13x128xf32>\n"
        ));
        assert!(text.contains("    return %5, %8 : tensor<2x256xi32>, tensor<13x128xf32>\n"));
    }

    #[test]
    fn collectives_check_groups_and_shapes() {
        let mut g = Graph::replicated(4);
        let x = g.argument(spec::f32([6, 128]));
        let resolve = |groups: Vec<Vec<usize>>| Groups::Explicit(groups).resolve(4);
        assert!(matches!(resolve(vec![]), Err(GraphError::Groups { .. })));
        assert!(matches!(resolve(vec![vec![0, 1], vec![2]]), Err(GraphError::Groups { .. })));
        assert!(matches!(resolve(vec![vec![0, 1], vec![2, 4]]), Err(GraphError::Groups { .. })));
        assert!(matches!(resolve(vec![vec![0, 1], vec![1, 2]]), Err(GraphError::Groups { .. })));
        assert!(matches!(resolve(vec![vec![0, 1]]), Err(GraphError::Groups { .. })));
        assert_eq!(resolve(vec![vec![3, 1], vec![0, 2]]), Ok(vec![vec![3, 1], vec![0, 2]]));
        assert_eq!(Groups::All.resolve(3), Ok(vec![vec![0, 1, 2]]));
        assert!(matches!(
            g.all_reduce(x, ReduceOp::And, &Groups::All),
            Err(GraphError::Operand { .. })
        ));
        assert!(matches!(g.all_gather(x, 2, &Groups::All), Err(GraphError::Operand { .. })));
        // 6 rows do not split in 4, but do in 2.
        assert!(matches!(
            g.reduce_scatter(x, 0, ReduceOp::Sum, &Groups::All),
            Err(GraphError::Operand { .. })
        ));
        let pairs = Groups::Explicit(vec![vec![0, 1], vec![2, 3]]);
        let y = g.reduce_scatter(x, 0, ReduceOp::Sum, &pairs).unwrap();
        assert_eq!(g.spec(y).unwrap(), &spec::f32([3, 128]));
        assert!(matches!(g.all_to_all(x, 0, 1, &Groups::All), Err(GraphError::Operand { .. })));
        let z = g.all_to_all(x, 1, 0, &Groups::All).unwrap();
        assert_eq!(g.spec(z).unwrap(), &spec::f32([24, 32]));
        assert!(matches!(g.collective_permute(x, &[]), Err(GraphError::Operand { .. })));
        assert!(matches!(g.collective_permute(x, &[(0, 4)]), Err(GraphError::Operand { .. })));
        assert!(matches!(
            g.collective_permute(x, &[(0, 1), (2, 1)]),
            Err(GraphError::Operand { .. })
        ));
        assert!(g.collective_permute(x, &[(0, 1), (1, 0)]).is_ok());
        let ints = g.argument(spec::s32([4]));
        let longs = g.argument(spec::s32([6]));
        let out = g.argument(spec::f32([8, 128]));
        let narrow = g.argument(spec::f32([8, 64]));
        assert!(g.ragged_all_to_all(x, out, ints, ints, ints, ints, &Groups::All).is_ok());
        for (output, vector) in [(narrow, ints), (out, longs), (out, x)] {
            assert!(matches!(
                g.ragged_all_to_all(x, output, vector, ints, ints, ints, &Groups::All),
                Err(GraphError::Operand { .. })
            ));
        }
    }

    #[test]
    fn constants_are_exact() {
        assert_eq!(literal(DType::F32, 0.125).as_deref(), Some("0x3E000000"));
        assert_eq!(literal(DType::F32, -1.0).as_deref(), Some("0xBF800000"));
        assert_eq!(literal(DType::BF16, 1.0).as_deref(), Some("0x3F80"));
        assert_eq!(literal(DType::F16, 1.0).as_deref(), Some("0x3C00"));
        assert_eq!(literal(DType::S32, -3.0).as_deref(), Some("-3"));
        assert_eq!(literal(DType::U8, 255.0).as_deref(), Some("255"));
        assert_eq!(literal(DType::Pred, 2.0).as_deref(), Some("true"));
        assert_eq!(literal(DType::U8, 256.0), None);
        assert_eq!(literal(DType::S8, -129.0), None);
        assert_eq!(literal(DType::S32, 0.5), None);
        assert_eq!(literal(DType::S32, f64::NAN), None);
        let mut g = Graph::new();
        assert!(matches!(g.constant(spec::s8([2]), 300.0), Err(GraphError::Operand { .. })));
    }

    #[test]
    fn checks_operands_and_donations() {
        let mut g = Graph::new();
        let x = g.argument(spec::f32([8, 128]));
        let wide = g.argument(spec::f32([64, 128]));
        assert!(matches!(g.call(&add(), &[x]), Err(GraphError::OperandCount { .. })));
        assert!(matches!(
            g.call(&add(), &[x, wide]),
            Err(GraphError::OperandType { index: 1, .. })
        ));
        let [z] = g.call(&add(), &[x, x]).unwrap().try_into().unwrap();
        g.output(z).unwrap();
        assert!(matches!(g.donate(z, 0), Err(GraphError::Donation { .. })));
        assert!(matches!(g.donate(wide, 0), Err(GraphError::Donation { .. })));
        g.donate(x, 0).unwrap();
        assert!(matches!(g.donate(x, 0), Err(GraphError::Donation { .. })));
        assert_eq!(g.output_specs(), vec![spec::f32([8, 128])]);
    }

    #[test]
    fn layout_operations_print_as_stablehlo() {
        let mut g = Graph::new();
        let x = g.argument(spec::f32([3, 5]));
        let padded = g.pad(x, &[0, 1], &[5, 2], -1.0).unwrap();
        let window = g.slice(padded, &[1, 0], &[7, 8], &[2, 1]).unwrap();
        let row = g.argument(spec::s32([8]));
        let wide = g.broadcast_in_dim(row, &[1], &[3, 8]).unwrap();
        let flipped = g.reverse(wide, &[0, 1]).unwrap();
        let index = g.iota(spec::s32([3, 8]), 1).unwrap();
        let both = g.concatenate(&[flipped, index], 0).unwrap();
        assert_eq!(g.spec(padded).unwrap(), &spec::f32([8, 8]));
        assert_eq!(g.spec(window).unwrap(), &spec::f32([3, 8]));
        assert_eq!(g.spec(both).unwrap(), &spec::s32([6, 8]));
        assert!(g.slice(x, &[0, 0], &[4, 5], &[1, 1]).is_err());
        assert!(g.broadcast_in_dim(row, &[0], &[3, 8]).is_err());
        assert!(g.concatenate(&[x, index], 0).is_err());
        g.output(window).unwrap();
        g.output(both).unwrap();
        let text = g.to_stablehlo("m");
        for line in [
            "    %pad0 = stablehlo.constant dense<0xBF800000> : tensor<f32>\n    %0 = \
             stablehlo.pad %arg0, %pad0, low = [0, 1], high = [5, 2], interior = [0, 0] : \
             (tensor<3x5xf32>, tensor<f32>) -> tensor<8x8xf32>\n",
            "    %1 = stablehlo.slice %0 [1:7:2, 0:8:1] : (tensor<8x8xf32>) -> tensor<3x8xf32>\n",
            "    %2 = stablehlo.broadcast_in_dim %arg1, dims = [1] : (tensor<8xi32>) -> \
             tensor<3x8xi32>\n",
            "    %3 = stablehlo.reverse %2, dims = [0, 1] : tensor<3x8xi32>\n",
            "    %4 = stablehlo.iota dim = 1 : tensor<3x8xi32>\n",
            "    %5 = stablehlo.concatenate %3, %4, dim = 0 : (tensor<3x8xi32>, tensor<3x8xi32>) \
             -> tensor<6x8xi32>\n",
        ] {
            assert!(text.contains(line), "{line} not in\n{text}");
        }
    }
}
