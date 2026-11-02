//! An all-reduce written as one Mosaic kernel with remote DMAs, whose sums
//! do not depend on where a value sits in the array.
//!
//! XLA's all-reduce adds the devices' values in an order that depends on the
//! position in the array (identical rows sum differently), so a row of a
//! batch is not rounded as the same row alone. Here the order in which the
//! parts are added depends on the column only ([`AllReduce::addition_order`]),
//! so every row is added the same way wherever it sits, and every device
//! gets the same bits.

use std::ops::Range;

use tpu_types::{DType, TensorSpec, spec};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::kernel::{Args, Kernel};
use crate::remote::RemoteDma;
use crate::spec::{OperandSpec, ScratchSpec};
use crate::values::{DmaSemaphore, DmaSemaphoreGrid, Ix, Ref, Scalar, Semaphore, Tile, VmemBuffer};

/// Where an [`AllReduce`] kernel reads the logical id of its device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IdSource {
    /// `tpu.device_id` ([`KernelBuilder::device_id`]).
    #[default]
    DeviceId,
    /// An `s32[1]` SMEM input, the first one, holding the id (each core
    /// gets its own, `Runtime::upload_shards`), as `examples/ring_copy` is
    /// told its peer.
    Input,
}

/// How an [`AllReduce`] moves the parts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AllReduceStrategy {
    /// Every device copies its whole part to every other and adds all of
    /// them in device order: one round of DMAs, `n - 1` parts sent by each
    /// device.
    OneShot,
    /// Device `c` gathers column block `c` of every part and adds them in
    /// device order (a reduce-scatter), then copies its block of the result
    /// to every other (an all-gather): two rounds, `2 (n - 1) / n` of a part
    /// sent by each device. The width must be a multiple of `128 n`.
    TwoShot,
    /// A ring over neighbours only ([`AllReduce::ring_order`]): `n - 1` steps
    /// of reduce-scatter, each device adding its part of a column block to
    /// the partial sum it received and passing it on, then `n - 1` steps of
    /// all-gather of the rounded blocks. By default each block goes both
    /// ways, part of its columns each way, and moves in row chunks that
    /// overlap one another. Each device sends `2 (n - 1) / n` of a part,
    /// over its two links only. The width must be a multiple of `128 n`.
    #[default]
    Ring,
}

/// Elements of a chunk of the sum: 16 `f32` vector registers.
const CHUNK_ELEMENTS: i64 = 16 * 8 * 128;
/// Rows of a ring's pipelined chunk, when [`AllReduce::row_chunks`] is not
/// given: at least this many.
const RING_CHUNK_ROWS: i64 = 32;
/// Most row chunks a ring pipelines.
const MAX_RING_CHUNKS: i64 = 8;
/// VMEM the kernel may use without asking for more (libtpu gives 16 MiB).
const DEFAULT_VMEM: i64 = 12 << 20;
/// Most VMEM the kernel may ask for (a v5e has 128 MiB).
const MAX_VMEM: i64 = 112 << 20;

/// The sum over `devices` devices of each one's `f32[rows, width]` part, as
/// one kernel run on all of them (a replicated program, replica `r` on core
/// `r` with logical id `r`): every device gets the same bits, each column
/// added in a fixed order of the devices ([`AllReduce::addition_order`]).
/// With [`AllReduce::residual`], the kernel also adds a residual and rounds
/// to its type: `round(((p_a + p_b) + ..) + residual)`, the end of a
/// projection split over devices by inputs.
///
/// [`AllReduceStrategy::Ring`] (the default when the width is a multiple of
/// `128 devices`, else [`AllReduceStrategy::OneShot`]) cuts the width in
/// `devices` column blocks, block `b` starting at ring position `b`:
///
/// 1. each device signals the barrier semaphore of its two neighbours and
///    waits for theirs, so that they run the kernel before data moves;
/// 2. reduce-scatter: at step `s`, the device at position `p` sends the
///    partial sum of block `p - s` to the next device's VMEM slot `s`, then
///    waits for slot `s` from the previous one, adds its own part of block
///    `p - s - 1` and sends that on at step `s + 1`; after `n - 1` steps it
///    holds block `p + 1`, adds the residual and rounds it;
/// 3. all-gather: the rounded block goes around the ring in `n - 1` steps,
///    straight into the next device's output, and each device forwards what
///    it received.
///
/// With both ways (the default when a block is at least two tiles wide),
/// the first `ceil(tiles / 2)` tiles of each block go to the next device
/// and the others the opposite way, block `b` then starting at position `b`
/// and going down. Each step's DMA is cut in row chunks
/// ([`AllReduce::row_chunks`]), so that chunk `j` of step `s + 1` starts as
/// soon as chunk `j` of step `s` is added, while the next chunk travels.
///
/// [`AllReduceStrategy::OneShot`] and [`AllReduceStrategy::TwoShot`] wait
/// for every device at the barrier and add in device order `0, 1, ..`:
/// one-shot copies each part to slot `id` of a VMEM scratch `f32[devices,
/// rows, width]` on every other device then adds the slots; two-shot sends
/// column block `c` of the parts to device `c` only, which adds its block
/// (and the residual's), rounds it, and copies it into the output of every
/// other device.
///
/// Inputs: the id (with [`IdSource::Input`]), the part, the residual (with
/// [`AllReduce::residual`]), all in VMEM. Output: the sum, `f32` or the
/// residual's type. `rows` must be a multiple of 8 (16 for a `bf16`
/// residual), `width` of 128.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AllReduce {
    devices: i64,
    rows: i64,
    width: i64,
    residual: Option<DType>,
    id_source: IdSource,
    strategy: Option<AllReduceStrategy>,
    collective_id: u32,
    ring_order: Option<Vec<i64>>,
    both_ways: Option<bool>,
    row_chunks: Option<i64>,
}

/// What the strategies share: the operands, the device's id, and the shape
/// of a chunk of the sums.
struct Operands {
    part: Ref,
    residual: Option<Ref>,
    out: Ref,
    slots: VmemBuffer,
    sends: DmaSemaphoreGrid,
    receives: DmaSemaphoreGrid,
    me: Scalar,
    chunk_rows: i64,
}

/// One way around a ring: the step to the next device (`+1` or `-1` ring
/// positions) and the columns of each block it carries.
#[derive(Clone, Copy, Debug)]
struct Way {
    step: i64,
    offset: i64,
    width: i64,
}

/// A device's ring position and its neighbours' logical ids.
#[derive(Clone, Copy)]
struct Neighbours {
    position: Scalar,
    next: Scalar,
    previous: Scalar,
}

impl AllReduce {
    /// The sum of `f32[rows, width]` parts over `devices` devices, with
    /// [`IdSource::DeviceId`], the default strategy and collective id 0.
    pub fn new(devices: i64, rows: i64, width: i64) -> Self {
        Self {
            devices,
            rows,
            width,
            residual: None,
            id_source: IdSource::DeviceId,
            strategy: None,
            collective_id: 0,
            ring_order: None,
            both_ways: None,
            row_chunks: None,
        }
    }

    /// Also adds a `dtype[rows, width]` residual (`f32` or `bf16`) to the sum,
    /// in `f32`, and rounds the result to `dtype`.
    pub fn residual(mut self, dtype: DType) -> Self {
        self.residual = Some(dtype);
        self
    }

    /// Where the kernel reads its device's id.
    pub fn id_source(mut self, source: IdSource) -> Self {
        self.id_source = source;
        self
    }

    /// How the parts travel (by default [`AllReduceStrategy::Ring`] when the
    /// width allows it, else [`AllReduceStrategy::OneShot`]).
    pub fn strategy(mut self, strategy: AllReduceStrategy) -> Self {
        self.strategy = Some(strategy);
        self
    }

    /// The id of the barrier semaphore (Pallas' `collective_id`).
    pub fn collective_id(mut self, id: u32) -> Self {
        self.collective_id = id;
        self
    }

    /// The logical ids of the devices in ring order, a permutation of `0..n`
    /// (by default `0, 1, .., n - 1`): the device after `order[p]` is
    /// `order[p + 1]`. A ring whose neighbours are neighbours on the chips'
    /// interconnect moves every block one hop at a time.
    pub fn ring_order(mut self, order: Vec<i64>) -> Self {
        self.ring_order = Some(order);
        self
    }

    /// Whether the ring goes both ways, part of each block's columns each way
    /// (by default when a block is at least two tiles of 128 columns wide).
    pub fn both_ways(mut self, both: bool) -> Self {
        self.both_ways = Some(both);
        self
    }

    /// Row chunks each ring step's DMA is cut in, pipelined: a divisor of
    /// `rows` leaving whole tiles (by default chunks of at least 32 rows, at
    /// most 8 of them).
    pub fn row_chunks(mut self, chunks: i64) -> Self {
        self.row_chunks = Some(chunks);
        self
    }

    /// The strategy the kernel uses.
    pub fn effective_strategy(&self) -> AllReduceStrategy {
        match self.strategy {
            Some(strategy) => strategy,
            None if self.devices >= 1 && self.width % (128 * self.devices) == 0 => {
                AllReduceStrategy::Ring
            }
            None => AllReduceStrategy::OneShot,
        }
    }

    /// The type of the result.
    pub fn output_spec(&self) -> TensorSpec {
        TensorSpec::new(self.output_dtype(), [self.rows, self.width])
    }

    /// For each range of columns, the logical ids of the devices in the order
    /// their parts are added there: every element of those columns is
    /// `((p[d0] + p[d1]) + p[d2]) + ..` (then `+ residual`, rounded). The
    /// ranges cover the width.
    pub fn addition_order(&self) -> Vec<(Range<i64>, Vec<i64>)> {
        let n = self.devices.max(1);
        if self.effective_strategy() != AllReduceStrategy::Ring {
            return vec![(0..self.width, (0..n).collect())];
        }
        let order = self.order();
        let block = self.width / n;
        let mut ranges = Vec::new();
        for b in 0..n {
            for way in self.ways() {
                let start = b * block + way.offset;
                let devices =
                    (0..n).map(|i| order[(b + way.step * i).rem_euclid(n) as usize]).collect();
                ranges.push((start..start + way.width, devices));
            }
        }
        ranges
    }

    /// VMEM the kernel's operands and scratch take, in bytes.
    pub fn vmem_bytes(&self) -> i64 {
        let elements = self.rows * self.width;
        let out = self.output_dtype().size_in_bytes() as i64;
        let residual = if self.residual.is_some() { out } else { 0 };
        let scratch = match self.effective_strategy() {
            AllReduceStrategy::OneShot => 4 * self.devices,
            // A slot per device of a block each, and the device's block.
            AllReduceStrategy::TwoShot => 4 + out,
            // A slot per step of a block each.
            AllReduceStrategy::Ring => 4,
        };
        elements * (4 + residual + out + scratch)
    }

    /// Records the kernel.
    pub fn kernel(&self) -> Result<Kernel, KernelError> {
        self.validate()?;
        let n = self.devices;
        let strategy = self.effective_strategy();
        let part = spec::f32([self.rows, self.width]);
        let mut name = String::from("rdma_all_reduce");
        if self.residual.is_some() {
            name.push_str("_residual");
        }
        name.push_str(match strategy {
            AllReduceStrategy::OneShot => "",
            AllReduceStrategy::TwoShot => "_two_shot",
            AllReduceStrategy::Ring => "_ring",
        });
        let mut def = Kernel::builder(name);
        if self.id_source == IdSource::Input {
            def = def.input(OperandSpec::smem(spec::s32([1])));
        }
        def = def.input(OperandSpec::vmem(part));
        if let Some(dtype) = self.residual {
            def = def.input(OperandSpec::vmem(TensorSpec::new(dtype, [self.rows, self.width])));
        }
        def = def.output(OperandSpec::vmem(self.output_spec()));
        def = match strategy {
            AllReduceStrategy::OneShot => def
                .scratch(ScratchSpec::Vmem(spec::f32([n, self.rows, self.width])))
                .scratch(ScratchSpec::DmaSemaphoreGrid(vec![n]))
                .scratch(ScratchSpec::DmaSemaphoreGrid(vec![n])),
            AllReduceStrategy::TwoShot => def
                .scratch(ScratchSpec::Vmem(spec::f32([n, self.rows, self.width / n])))
                .scratch(ScratchSpec::DmaSemaphoreGrid(vec![2, n]))
                .scratch(ScratchSpec::DmaSemaphoreGrid(vec![2, n]))
                .scratch(ScratchSpec::Vmem(TensorSpec::new(
                    self.output_dtype(),
                    [self.rows, self.width / n],
                ))),
            AllReduceStrategy::Ring => {
                // Slots per way (one per reduce-scatter step); a send
                // semaphore per way and chunk, used one step after the
                // other; a receive semaphore per way, phase, step and chunk.
                let ways = self.ways();
                let (steps, chunks) = ((n - 1).max(1), self.ring_chunks());
                let slots = |way: &Way| spec::f32([steps, self.rows, way.width]);
                let mut def = def
                    .scratch(ScratchSpec::Vmem(slots(&ways[0])))
                    .scratch(ScratchSpec::DmaSemaphoreGrid(vec![ways.len() as i64, chunks]))
                    .scratch(ScratchSpec::DmaSemaphoreGrid(vec![
                        ways.len() as i64,
                        2,
                        steps,
                        chunks,
                    ]));
                for way in &ways[1..] {
                    def = def.scratch(ScratchSpec::Vmem(slots(way)));
                }
                def
            }
        };
        if n > 1 {
            def = def.collective_id(self.collective_id);
        }
        let bytes = self.vmem_bytes();
        if bytes > MAX_VMEM {
            return Err(KernelError::Shape(format!(
                "an all-reduce of {n} parts of f32[{}, {}] needs {bytes} bytes of VMEM",
                self.rows, self.width
            )));
        }
        if bytes > DEFAULT_VMEM {
            // Room for Mosaic's own scratch, in whole MiB.
            def = def.vmem_limit((((bytes >> 20) + 5) << 20) as u64);
        }
        let this = self.clone();
        def.build(move |k, args| this.body(k, args))
    }

    fn output_dtype(&self) -> DType {
        self.residual.unwrap_or(DType::F32)
    }

    fn tile_rows(&self) -> i64 {
        if self.output_dtype() == DType::BF16 { 16 } else { 8 }
    }

    /// The ring order, `0, 1, ..` unless given.
    fn order(&self) -> Vec<i64> {
        match &self.ring_order {
            Some(order) => order.clone(),
            None => (0..self.devices.max(1)).collect(),
        }
    }

    /// The ways around the ring and the columns of a block each carries.
    fn ways(&self) -> Vec<Way> {
        let block = self.width / self.devices.max(1);
        let tiles = block / 128;
        if self.both_ways.unwrap_or(tiles >= 2) && tiles >= 2 {
            let first = (tiles + 1) / 2 * 128;
            vec![
                Way { step: 1, offset: 0, width: first },
                Way { step: -1, offset: first, width: block - first },
            ]
        } else {
            vec![Way { step: 1, offset: 0, width: block }]
        }
    }

    /// Row chunks of a ring step.
    fn ring_chunks(&self) -> i64 {
        if let Some(chunks) = self.row_chunks {
            return chunks;
        }
        let tile = self.tile_rows();
        (1..=(self.rows / RING_CHUNK_ROWS).clamp(1, MAX_RING_CHUNKS))
            .rev()
            .find(|&k| self.rows % k == 0 && (self.rows / k) % tile == 0)
            .unwrap_or(1)
    }

    fn validate(&self) -> Result<(), KernelError> {
        let tile_rows = self.tile_rows();
        let strategy = self.effective_strategy();
        let lanes = match strategy {
            AllReduceStrategy::OneShot => 128,
            AllReduceStrategy::TwoShot | AllReduceStrategy::Ring => 128 * self.devices.max(1),
        };
        if !(1..=1024).contains(&self.devices)
            || self.rows < 1
            || self.rows % tile_rows != 0
            || self.width < lanes
            || self.width % lanes != 0
        {
            return Err(KernelError::Shape(format!(
                "an all-reduce ({strategy:?}) over {} devices of [{}, {}] parts: rows must be a \
                 multiple of {tile_rows} and the width of {lanes}",
                self.devices, self.rows, self.width
            )));
        }
        if let Some(dtype) = self.residual
            && !matches!(dtype, DType::F32 | DType::BF16)
        {
            return Err(KernelError::UnsupportedDType { op: "all-reduce residual", dtype });
        }
        if strategy != AllReduceStrategy::Ring {
            return Ok(());
        }
        let chunks = self.ring_chunks();
        if chunks < 1 || self.rows % chunks != 0 || (self.rows / chunks) % tile_rows != 0 {
            return Err(KernelError::Shape(format!(
                "{chunks} row chunks of {} rows do not leave whole tiles of {tile_rows} rows",
                self.rows
            )));
        }
        let mut order = self.order();
        order.sort_unstable();
        if order != (0..self.devices).collect::<Vec<_>>() {
            return Err(KernelError::Operand(format!(
                "ring order {:?} is not a permutation of the {} devices",
                self.ring_order, self.devices
            )));
        }
        if self.both_ways == Some(true) && self.ways().len() < 2 {
            return Err(KernelError::Shape(format!(
                "a block of {} columns is too narrow to go both ways",
                self.width / self.devices
            )));
        }
        Ok(())
    }

    fn body(&self, k: &mut KernelBuilder<'_>, args: &mut Args) -> Result<(), KernelError> {
        let first = usize::from(self.id_source == IdSource::Input);
        let me = match self.id_source {
            IdSource::DeviceId => k.device_id(),
            IdSource::Input => k.smem_load(&args.smem_input(0)?, &[0.into()])?,
        };
        let operands = Operands {
            part: args.input(first)?,
            residual: match self.residual {
                Some(_) => Some(args.input(first + 1)?),
                None => None,
            },
            out: args.output(0)?,
            slots: args.take_vmem(0)?,
            sends: args.take_dma_semaphore_grid(1)?,
            receives: args.take_dma_semaphore_grid(2)?,
            me,
            chunk_rows: if self.rows % 16 == 0 { 16 } else { 8 },
        };
        if self.devices == 1 {
            // Nothing to exchange: the part, plus the residual.
            return self.one_shot(k, &operands);
        }
        match self.effective_strategy() {
            AllReduceStrategy::Ring => {
                let mut slots = vec![];
                for i in 1..self.ways().len() {
                    slots.push(args.take_vmem(2 + i)?);
                }
                self.ring(k, &operands, &slots)
            }
            strategy => {
                // Every device waits for all the others to run the kernel.
                let n = self.devices as i32;
                let barrier: Semaphore = k.barrier_semaphore()?;
                for d in 1..n {
                    let peer = self.peer(k, me, d);
                    k.signal_remote(barrier, 1, peer);
                }
                k.wait_signal(barrier, n - 1);
                if strategy == AllReduceStrategy::TwoShot {
                    let block = args.take_vmem(3)?;
                    self.two_shot(k, &operands, &block)
                } else {
                    self.one_shot(k, &operands)
                }
            }
        }
    }

    /// The first column of `device`'s block, with [`AllReduceStrategy::TwoShot`].
    fn column(&self, k: &mut KernelBuilder<'_>, device: Scalar) -> Scalar {
        let column = k.imul(device, (self.width / self.devices) as i32);
        k.multiple_of(column, 128)
    }

    /// Device `id + d` (modulo the device count).
    fn peer(&self, k: &mut KernelBuilder<'_>, me: Scalar, d: i32) -> Scalar {
        let peer = k.iadd(me, d);
        k.irem(peer, self.devices as i32)
    }

    fn one_shot(&self, k: &mut KernelBuilder<'_>, ops: &Operands) -> Result<(), KernelError> {
        let n = self.devices as i32;
        // Copy `d` goes to device `id + d`, into its slot `id`, and counts on
        // its receive semaphore `d`; the copy from device `id - d` counts on
        // ours.
        let mut copies = Vec::new();
        for d in 1..n {
            let peer = self.peer(k, ops.me, d);
            let send = k.dma_semaphore_grid_at(&ops.sends, &[d.into()])?;
            let receive = k.dma_semaphore_grid_at(&ops.receives, &[d.into()])?;
            let slot = ops.slots.at([Ix::at(ops.me)]);
            copies.push(k.copy_remote(ops.part, slot, send, receive, peer)?);
        }
        for copy in copies {
            let _ = k.wait_remote(copy);
        }
        let lanes = chunk_lanes(ops.chunk_rows, self.width);
        self.for_chunks(k, ops.chunk_rows, self.width, lanes, |k, row, lane| {
            let window = [Ix::ds(row, ops.chunk_rows), Ix::ds(lane, lanes)];
            let sum = self.sum_slots(k, ops, window, window)?;
            let sum = self.finish(k, ops, sum, window)?;
            k.store(&ops.out.at(window), sum)
        })
    }

    fn two_shot(
        &self,
        k: &mut KernelBuilder<'_>,
        ops: &Operands,
        block: &VmemBuffer,
    ) -> Result<(), KernelError> {
        let n = self.devices as i32;
        let width = self.width / self.devices;
        // Reduce-scatter: column block `id + d` of the part goes to device
        // `id + d`, into its slot `id`.
        let mut copies = Vec::new();
        for d in 1..n {
            let peer = self.peer(k, ops.me, d);
            let send = k.dma_semaphore_grid_at(&ops.sends, &[0.into(), d.into()])?;
            let receive = k.dma_semaphore_grid_at(&ops.receives, &[0.into(), d.into()])?;
            let start = self.column(k, peer);
            let source = ops.part.at([Ix::All, Ix::ds(start, width)]);
            let slot = ops.slots.at([Ix::at(ops.me)]);
            copies.push(k.copy_remote(source, slot, send, receive, peer)?);
        }
        for copy in copies {
            let _ = k.wait_remote(copy);
        }
        // This device's block of the result, into the block buffer and the
        // output.
        let own = self.column(k, ops.me);
        let lanes = chunk_lanes(ops.chunk_rows, width);
        self.for_chunks(k, ops.chunk_rows, width, lanes, |k, row, lane| {
            let rows = Ix::ds(row, ops.chunk_rows);
            let at = k.iadd(own, lane);
            let at = k.multiple_of(at, 128);
            let in_array = [rows, Ix::ds(at, lanes)];
            let in_block = [rows, Ix::ds(lane, lanes)];
            let sum = self.sum_slots(k, ops, in_array, in_block)?;
            let sum = self.finish(k, ops, sum, in_array)?;
            k.store(&block.at(in_block), sum)?;
            k.store(&ops.out.at(in_array), sum)
        })?;
        // All-gather: the block goes to the same columns of every other
        // device's output.
        let mut copies = Vec::new();
        for d in 1..n {
            let peer = self.peer(k, ops.me, d);
            let send = k.dma_semaphore_grid_at(&ops.sends, &[1.into(), d.into()])?;
            let receive = k.dma_semaphore_grid_at(&ops.receives, &[1.into(), d.into()])?;
            let target = ops.out.at([Ix::All, Ix::ds(own, width)]);
            copies.push(k.copy_remote(block, target, send, receive, peer)?);
        }
        for copy in copies {
            let _ = k.wait_remote(copy);
        }
        Ok(())
    }

    /// This device's ring position and its neighbours, from its id.
    fn neighbours(&self, k: &mut KernelBuilder<'_>, me: Scalar) -> Neighbours {
        let n = self.devices as i32;
        let Some(order) = &self.ring_order else {
            return Neighbours {
                position: me,
                next: self.peer(k, me, 1),
                previous: self.peer(k, me, n - 1),
            };
        };
        // Tables of the order, read with chains of selects.
        let len = order.len();
        let positions: Vec<(i64, i64)> =
            order.iter().enumerate().map(|(p, &id)| (id, p as i64)).collect();
        let next: Vec<(i64, i64)> = (0..len).map(|p| (p as i64, order[(p + 1) % len])).collect();
        let previous: Vec<(i64, i64)> =
            (0..len).map(|p| (p as i64, order[(p + len - 1) % len])).collect();
        let position = lookup(k, me, &positions);
        Neighbours {
            position,
            next: lookup(k, position, &next),
            previous: lookup(k, position, &previous),
        }
    }

    /// The send semaphore of chunk `j` of `way`, and the receive semaphore of
    /// that chunk at `step` of `phase` (0: reduce-scatter, 1: all-gather).
    fn ring_semaphores(
        k: &mut KernelBuilder<'_>,
        ops: &Operands,
        way: usize,
        phase: i64,
        step: i64,
        j: i64,
    ) -> Result<(DmaSemaphore, DmaSemaphore), KernelError> {
        let (way, phase, step, j) = (way as i32, phase as i32, step as i32, j as i32);
        let send = k.dma_semaphore_grid_at(&ops.sends, &[way.into(), j.into()])?;
        let receive = k.dma_semaphore_grid_at(
            &ops.receives,
            &[way.into(), phase.into(), step.into(), j.into()],
        )?;
        Ok((send, receive))
    }

    /// Block `position + shift`, modulo the device count.
    fn ring_block(&self, k: &mut KernelBuilder<'_>, position: Scalar, shift: i64) -> Scalar {
        let shift = shift.rem_euclid(self.devices);
        if shift == 0 {
            return position;
        }
        let block = k.iadd(position, shift as i32);
        k.irem(block, self.devices as i32)
    }

    /// The first column of `way`'s share of `block`.
    fn ring_column(&self, k: &mut KernelBuilder<'_>, way: Way, block: Scalar) -> Scalar {
        let column = k.imul(block, (self.width / self.devices) as i32);
        let column = if way.offset > 0 { k.iadd(column, way.offset as i32) } else { column };
        k.multiple_of(column, 128)
    }

    fn ring(
        &self,
        k: &mut KernelBuilder<'_>,
        ops: &Operands,
        more_slots: &[VmemBuffer],
    ) -> Result<(), KernelError> {
        let ways = self.ways();
        let slots: Vec<&VmemBuffer> = std::iter::once(&ops.slots).chain(more_slots).collect();
        let steps = self.devices - 1;
        let chunks = self.ring_chunks();
        let chunk_rows = self.rows / chunks;
        let rows = |j: i64| Ix::ds((j * chunk_rows) as i32, chunk_rows);
        let at = self.neighbours(k, ops.me);

        // Both neighbours write into this device's VMEM: they wait for it.
        let barrier = k.barrier_semaphore()?;
        k.signal_remote(barrier, 1, at.previous);
        k.signal_remote(barrier, 1, at.next);
        k.wait_signal(barrier, 2);

        let towards = |way: &Way| if way.step > 0 { at.next } else { at.previous };
        let mut flight: Vec<Vec<Option<RemoteDma<'_>>>> =
            ways.iter().map(|_| (0..chunks).map(|_| None).collect()).collect();
        let missing = || KernelError::Operand("a ring step lost its DMA".to_owned());

        // Reduce-scatter, step 0: this device's own share of its block.
        for (w, way) in ways.iter().enumerate() {
            let column = self.ring_column(k, *way, at.position);
            for j in 0..chunks {
                let source = ops.part.at([rows(j), Ix::ds(column, way.width)]);
                let target = slots[w].at([Ix::at(0), rows(j), Ix::All]);
                let (send, receive) = Self::ring_semaphores(k, ops, w, 0, 0, j)?;
                flight[w][j as usize] =
                    Some(k.copy_remote(source, target, send, receive, towards(way))?);
            }
        }
        // Step `s` brings the partial sum of block `position - (s + 1) step`
        // into slot `s`: add this device's part, pass it on in slot `s + 1`,
        // or, at the last step, finish the block this device holds and
        // start its all-gather.
        for s in 0..steps {
            for (w, way) in ways.iter().enumerate() {
                let block = self.ring_block(k, at.position, -way.step * (s + 1));
                let column = self.ring_column(k, *way, block);
                for j in 0..chunks {
                    let dma = flight[w][j as usize].take().ok_or_else(missing)?;
                    let _ = k.wait_remote(dma);
                    let in_array = [rows(j), Ix::ds(column, way.width)];
                    let slot = slots[w].at([Ix::at(s as i32), rows(j), Ix::All]);
                    let partial = k.load(&slot)?;
                    let own = k.load(&ops.part.at(in_array))?;
                    let sum = k.add(partial, own)?;
                    let next = if s + 1 < steps {
                        k.store(&slot, sum)?;
                        let target = slots[w].at([Ix::at((s + 1) as i32), rows(j), Ix::All]);
                        let (send, receive) = Self::ring_semaphores(k, ops, w, 0, s + 1, j)?;
                        k.copy_remote(slot, target, send, receive, towards(way))?
                    } else {
                        let sum = self.finish(k, ops, sum, in_array)?;
                        k.store(&ops.out.at(in_array), sum)?;
                        let (send, receive) = Self::ring_semaphores(k, ops, w, 1, 0, j)?;
                        let view = ops.out.at(in_array);
                        k.copy_remote(view.clone(), view, send, receive, towards(way))?
                    };
                    flight[w][j as usize] = Some(next);
                }
            }
        }
        // All-gather: step `t` brings block `position - t step` into the
        // output, which goes on to the next device at step `t + 1`.
        for t in 0..steps {
            for (w, way) in ways.iter().enumerate() {
                let column = if t + 1 < steps {
                    let block = self.ring_block(k, at.position, -way.step * t);
                    Some(self.ring_column(k, *way, block))
                } else {
                    None
                };
                for j in 0..chunks {
                    let dma = flight[w][j as usize].take().ok_or_else(missing)?;
                    let _ = k.wait_remote(dma);
                    if let Some(column) = column {
                        let view = ops.out.at([rows(j), Ix::ds(column, way.width)]);
                        let (send, receive) = Self::ring_semaphores(k, ops, w, 1, t + 1, j)?;
                        flight[w][j as usize] =
                            Some(k.copy_remote(view.clone(), view, send, receive, towards(way))?);
                    }
                }
            }
        }
        Ok(())
    }

    /// Runs `body(row, lane)` over the `chunk_rows x lanes` chunks of a
    /// `rows x width` array, the offsets proven multiples of the tiles.
    fn for_chunks(
        &self,
        k: &mut KernelBuilder<'_>,
        chunk_rows: i64,
        width: i64,
        lanes: i64,
        body: impl FnOnce(&mut KernelBuilder<'_>, Scalar, Scalar) -> Result<(), KernelError>,
    ) -> Result<(), KernelError> {
        let across = (width / lanes) as i32;
        let chunks = (self.rows / chunk_rows) as i32 * across;
        k.fori_loop(0, chunks, (), |k, i, ()| {
            let row = k.idiv(i, across);
            let row = k.imul(row, chunk_rows as i32);
            let row = k.multiple_of(row, chunk_rows as i32);
            let lane = k.irem(i, across);
            let lane = k.imul(lane, lanes as i32);
            let lane = k.multiple_of(lane, 128);
            body(k, row, lane)
        })
    }

    /// `((p0 + p1) + p2) + ..` at `in_array` of the parts: this device's
    /// own part goes into its slot, at `in_slot`, then the slots are added.
    fn sum_slots(
        &self,
        k: &mut KernelBuilder<'_>,
        ops: &Operands,
        in_array: [Ix; 2],
        in_slot: [Ix; 2],
    ) -> Result<Tile, KernelError> {
        let own = k.load(&ops.part.at(in_array))?;
        if self.devices == 1 {
            return Ok(own);
        }
        let slot = |device: Ix| [device, in_slot[0], in_slot[1]];
        k.store(&ops.slots.at(slot(Ix::at(ops.me))), own)?;
        let mut sum = k.load(&ops.slots.at(slot(Ix::at(0))))?;
        for device in 1..self.devices as i32 {
            let value = k.load(&ops.slots.at(slot(Ix::at(device))))?;
            sum = k.add(sum, value)?;
        }
        Ok(sum)
    }

    /// `sum + residual` at `in_array`, rounded to the output type, or `sum`.
    fn finish(
        &self,
        k: &mut KernelBuilder<'_>,
        ops: &Operands,
        sum: Tile,
        in_array: [Ix; 2],
    ) -> Result<Tile, KernelError> {
        let Some(residual) = ops.residual else {
            return Ok(sum);
        };
        let residual = k.load(&residual.at(in_array))?;
        let residual = k.cast(residual, DType::F32)?;
        let sum = k.add(sum, residual)?;
        k.cast(sum, self.output_dtype())
    }
}

/// The value paired with `key` in `pairs` (the first pair's when none
/// matches), as a chain of selects.
fn lookup(k: &mut KernelBuilder<'_>, key: Scalar, pairs: &[(i64, i64)]) -> Scalar {
    let Some(&(_, first)) = pairs.first() else {
        return k.constant(0);
    };
    let mut value = k.constant(first as i32);
    for &(from, to) in &pairs[1..] {
        let hit = k.eq(key, from as i32);
        value = k.select(hit, to as i32, value);
    }
    value
}

/// Lanes of a chunk of `rows` rows of a `width`-wide array: the widest
/// multiple of 128 that divides `width` and keeps the chunk within
/// [`CHUNK_ELEMENTS`].
fn chunk_lanes(rows: i64, width: i64) -> i64 {
    (1..=(CHUNK_ELEMENTS / rows / 128).max(1))
        .rev()
        .map(|m| m * 128)
        .find(|&lanes| width % lanes == 0)
        .unwrap_or(128)
}
