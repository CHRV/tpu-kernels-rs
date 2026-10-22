//! Declarations of a kernel's grid, operands and scratch buffers.

use std::fmt;
use std::rc::Rc;

use mosaic_ir::attributes::DimensionSemantics;
use tpu_types::TensorSpec;

use crate::KernelError;
use crate::index_map::IndexBuilder;
use crate::values::Scalar;

/// Iteration space of a kernel (Kiln's `GridSpec`, Pallas' `grid=`).
///
/// The body runs once per grid point; [`crate::KernelBuilder::program_id`]
/// gives the current point. An empty grid runs the body once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Grid {
    /// Number of iterations along each axis.
    pub bounds: Vec<i64>,
    /// Semantics of each axis; empty means all `Arbitrary`, as in Pallas.
    pub semantics: Vec<DimensionSemantics>,
}

impl Grid {
    /// A grid with the given bounds. Axes are `Arbitrary` (run in order)
    /// unless [`Grid::semantics`] marks them `Parallel`.
    pub fn new(bounds: impl Into<Vec<i64>>) -> Self {
        Self { bounds: bounds.into(), semantics: Vec::new() }
    }

    /// Sets the semantics of each axis. Only axes whose iterations are
    /// independent may be `Parallel`; reductions must stay `Arbitrary`.
    pub fn semantics(mut self, semantics: impl Into<Vec<DimensionSemantics>>) -> Self {
        self.semantics = semantics.into();
        self
    }

    /// Number of axes.
    pub fn rank(&self) -> usize {
        self.bounds.len()
    }
}

/// Function from grid indices to block indices (Pallas' `index_map`).
///
/// It runs once, at build time, and records an index map function in the
/// kernel module. The returned indices count blocks, not elements.
#[derive(Clone)]
pub struct IndexMap(
    #[allow(clippy::type_complexity)]
    Rc<dyn Fn(&mut IndexBuilder<'_>, &[Scalar]) -> Result<Vec<Scalar>, KernelError>>,
);

impl IndexMap {
    /// Index map computed by `f` from the grid indices.
    pub fn new(
        f: impl Fn(&mut IndexBuilder<'_>, &[Scalar]) -> Result<Vec<Scalar>, KernelError> + 'static,
    ) -> Self {
        Self(Rc::new(f))
    }

    /// Block `i` of the result is grid index `axes[i]`, e.g. `[0, 2]` maps
    /// `(i, j, k)` to block `(i, k)`.
    pub fn axes(axes: impl Into<Vec<usize>>) -> Self {
        let axes = axes.into();
        Self::new(move |_, grid| {
            axes.iter()
                .map(|&axis| {
                    grid.get(axis).copied().ok_or_else(|| {
                        KernelError::IndexMap(format!(
                            "axis {axis} is out of range for a rank {} grid",
                            grid.len()
                        ))
                    })
                })
                .collect()
        })
    }

    pub(crate) fn invoke(
        &self,
        builder: &mut IndexBuilder<'_>,
        grid: &[Scalar],
    ) -> Result<Vec<Scalar>, KernelError> {
        (self.0)(builder, grid)
    }
}

impl fmt::Debug for IndexMap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("IndexMap(..)")
    }
}

/// How an operand is presented to the kernel body.
#[derive(Clone, Debug)]
pub enum Placement {
    /// The whole array is copied to VMEM before the body runs (and back for
    /// outputs). The body sees a [`crate::Ref`].
    Whole,
    /// One block per grid point is copied to VMEM, chosen by the index map;
    /// Mosaic pipelines the copies. The body sees a [`crate::Ref`] of the
    /// block shape.
    Blocked {
        /// Block shape.
        block: Vec<i64>,
        /// Grid indices to block indices.
        index_map: IndexMap,
    },
    /// The operand stays in HBM; the body moves data with DMAs through an
    /// [`crate::HbmRef`].
    Hbm,
    /// The whole array is in SMEM, the scalar memory; the body sees an
    /// [`crate::SmemRef`]. Only kernels without a grid support it.
    Smem,
}

/// Declaration of one kernel input or output (Kiln's `InSpec` / `OutSpec`).
#[derive(Clone, Debug)]
pub struct OperandSpec {
    /// Shape and element type of the whole array, as passed to the call.
    pub array: TensorSpec,
    /// How the body sees it.
    pub placement: Placement,
}

impl OperandSpec {
    /// The whole array in VMEM.
    pub fn vmem(array: TensorSpec) -> Self {
        Self { array, placement: Placement::Whole }
    }

    /// One `block` of the array per grid point, selected by `index_map`.
    pub fn blocked(array: TensorSpec, block: impl Into<Vec<i64>>, index_map: IndexMap) -> Self {
        Self { array, placement: Placement::Blocked { block: block.into(), index_map } }
    }

    /// The array left in HBM, accessed with DMAs.
    pub fn hbm(array: TensorSpec) -> Self {
        Self { array, placement: Placement::Hbm }
    }

    /// The whole array in SMEM.
    pub fn smem(array: TensorSpec) -> Self {
        Self { array, placement: Placement::Smem }
    }

    /// Shape the body sees: the block shape, or the whole array.
    pub fn visible_dims(&self) -> &[i64] {
        match &self.placement {
            Placement::Blocked { block, .. } => block,
            Placement::Whole | Placement::Hbm | Placement::Smem => &self.array.dims,
        }
    }
}

/// A scratch buffer living for one kernel invocation (Kiln's `ScratchSpec`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScratchSpec {
    /// A VMEM buffer; the body receives a [`crate::VmemBuffer`]. Its contents
    /// persist across grid iterations, which makes it an accumulator.
    Vmem(TensorSpec),
    /// A DMA semaphore; the body receives a [`crate::DmaSemaphore`].
    DmaSemaphore,
    /// An array of DMA semaphores; the body receives a
    /// [`crate::DmaSemaphores`].
    DmaSemaphores(i64),
    /// A signalling semaphore; the body receives a [`crate::Semaphore`].
    Semaphore,
    /// An array of signalling semaphores; the body receives a
    /// [`crate::Semaphores`].
    Semaphores(i64),
    /// A multi-dimensional array of DMA semaphores (Kiln's
    /// `AllocaDmaSemaphore({2, 3})`); the body receives a
    /// [`crate::DmaSemaphoreGrid`].
    DmaSemaphoreGrid(Vec<i64>),
    /// A multi-dimensional array of signalling semaphores; the body receives
    /// a [`crate::SemaphoreGrid`].
    SemaphoreGrid(Vec<i64>),
    /// A buffer in SMEM; the body receives a [`crate::SmemRef`].
    Smem(TensorSpec),
}
