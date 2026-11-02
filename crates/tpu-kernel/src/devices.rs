//! Addressing devices: the logical id of the device running a kernel, meshes
//! of devices with named axes, and the peers remote DMAs and signals go to
//! (Pallas' `device_id` with `DeviceIdType.LOGICAL` or `MESH`).
//!
//! A logical id is a device's position in the device assignment of the
//! call: in `tpu-runtime`, replica `r` runs on core `r` and has id `r`. A
//! [`Mesh`] names the ids by coordinates, row-major as in a
//! `jax.sharding.Mesh`: on a `(dp, tp) = (2, 4)` mesh, device `dp * 4 + tp`.
//!
//! Peers given by mesh coordinates lower as Pallas lowers them, op for op:
//! [`KernelBuilder::axis_index`] is `(device_id / minor) % size`, and a peer
//! is linearized again, with fresh constants, at every use (the start of a
//! DMA, its wait, a signal).

use std::marker::PhantomData;

use mosaic_ir::dialects::tpu::DeviceIdOp;
use mosaic_ir::pliron::r#type::TypeHandle;
use mosaic_ir::pliron::value::Value;
use mosaic_ir::types::{MemRefType, MemorySpace, scalar_type};

use crate::KernelError;
use crate::builder::KernelBuilder;
use crate::values::{
    HbmRef, HbmView, Ix, Ref, Scalar, ScalarArg, VmemAccess, VmemBuffer, VmemSlice,
};

/// The devices running a kernel as a mesh with named axes, like the
/// `jax.sharding.Mesh` a Pallas kernel is `shard_map`ped over. Device `id`
/// has the coordinates of `id` in the mixed radix of the axis sizes, the
/// last axis varying fastest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mesh {
    names: Vec<String>,
    shape: Vec<i64>,
}

impl Mesh {
    /// A mesh of `(name, size)` axes, outermost first, e.g.
    /// `[("dp", 2), ("tp", 4)]`. Names must be distinct, sizes positive,
    /// and the number of devices must fit an `i32`.
    pub fn new<S: Into<String>>(
        axes: impl IntoIterator<Item = (S, i64)>,
    ) -> Result<Self, KernelError> {
        let (names, shape): (Vec<String>, Vec<i64>) =
            axes.into_iter().map(|(name, size)| (name.into(), size)).unzip();
        if names.is_empty() {
            return Err(KernelError::Operand("a mesh needs at least one axis".to_owned()));
        }
        if let Some(size) = shape.iter().find(|&&size| size < 1) {
            return Err(KernelError::Operand(format!("mesh axis of size {size}")));
        }
        if names.iter().enumerate().any(|(i, name)| names[..i].contains(name)) {
            return Err(KernelError::Operand(format!("mesh axes {names:?} repeat a name")));
        }
        let devices = shape.iter().try_fold(1i64, |n, &size| n.checked_mul(size));
        if devices.is_none_or(|n| n > i64::from(i32::MAX)) {
            return Err(KernelError::Operand(format!("a mesh of {shape:?} devices is too large")));
        }
        Ok(Self { names, shape })
    }

    /// The axis names, outermost first.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// The axis sizes, outermost first.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// Number of devices: the product of the axis sizes.
    pub fn devices(&self) -> i64 {
        self.shape.iter().product()
    }

    /// Position of axis `name`.
    pub fn axis(&self, name: &str) -> Result<usize, KernelError> {
        self.names.iter().position(|n| n == name).ok_or_else(|| {
            KernelError::Operand(format!("no axis {name:?} in a mesh of {:?}", self.names))
        })
    }

    /// Size of axis `name` (`jax.lax.axis_size`).
    pub fn axis_size(&self, name: &str) -> Result<i64, KernelError> {
        Ok(self.shape[self.axis(name)?])
    }

    /// How far apart two devices are in logical id when they differ by one
    /// along each axis: the product of the sizes of the later axes.
    pub fn strides(&self) -> Vec<i64> {
        let mut strides = vec![1; self.shape.len()];
        for axis in (0..self.shape.len().saturating_sub(1)).rev() {
            strides[axis] = strides[axis + 1] * self.shape[axis + 1];
        }
        strides
    }

    /// The logical id of the device at `coordinates`, one per axis (on the
    /// host).
    pub fn device(&self, coordinates: &[i64]) -> Result<i64, KernelError> {
        if coordinates.len() != self.shape.len()
            || coordinates.iter().zip(&self.shape).any(|(c, &size)| !(0..size).contains(c))
        {
            return Err(KernelError::Index(format!(
                "coordinates {coordinates:?} outside a mesh of {:?}",
                self.shape
            )));
        }
        Ok(coordinates.iter().zip(self.strides()).map(|(c, s)| c * s).sum())
    }

    /// The coordinates of device `device`, one per axis (on the host).
    pub fn coordinates(&self, device: i64) -> Result<Vec<i64>, KernelError> {
        if !(0..self.devices()).contains(&device) {
            return Err(KernelError::Index(format!(
                "device {device} outside a mesh of {} devices",
                self.devices()
            )));
        }
        Ok(self.strides().iter().zip(&self.shape).map(|(s, size)| device / s % size).collect())
    }

    /// The device at `coordinates`, one per axis (Pallas' `device_id` as a
    /// tuple, `DeviceIdType.MESH`).
    pub fn at<C: Into<ScalarArg>>(
        &self,
        coordinates: impl IntoIterator<Item = C>,
    ) -> Result<Peer, KernelError> {
        let coordinates: Vec<Option<ScalarArg>> =
            coordinates.into_iter().map(|c| Some(c.into())).collect();
        if coordinates.len() != self.shape.len() {
            return Err(KernelError::Index(format!(
                "{} coordinates for a mesh of {} axes",
                coordinates.len(),
                self.shape.len()
            )));
        }
        Ok(Peer(Address::Mesh { mesh: self.clone(), coordinates, named: false }))
    }

    /// The device at `coordinate` along `axis` and at this device's own
    /// coordinates along the other axes (Pallas' `device_id={axis: c}`).
    pub fn along(&self, axis: &str, coordinate: impl Into<ScalarArg>) -> Result<Peer, KernelError> {
        self.with([(axis, coordinate.into())])
    }

    /// The device at the given coordinates along the named axes and at this
    /// device's own along the others (Pallas' `device_id` as a dict).
    pub fn with<'n, C: Into<ScalarArg>>(
        &self,
        coordinates: impl IntoIterator<Item = (&'n str, C)>,
    ) -> Result<Peer, KernelError> {
        let mut given = vec![None; self.shape.len()];
        for (name, coordinate) in coordinates {
            let axis = self.axis(name)?;
            if given[axis].is_some() {
                return Err(KernelError::Index(format!("axis {name:?} is given twice")));
            }
            given[axis] = Some(coordinate.into());
        }
        Ok(Peer(Address::Mesh { mesh: self.clone(), coordinates: given, named: true }))
    }
}

/// A device that a kernel signals or copies to: a logical id (from an `i32`,
/// a [`Scalar`] or a [`ScalarArg`]), or mesh coordinates ([`Mesh::at`],
/// [`Mesh::along`], [`Mesh::with`]).
#[derive(Clone, Debug)]
pub struct Peer(Address);

#[derive(Clone, Debug)]
enum Address {
    /// `DeviceIdType.LOGICAL`.
    Logical(ScalarArg),
    /// `DeviceIdType.MESH`: a coordinate per axis, `None` for the device's
    /// own; `named` for the dict form, whose literal coordinates Pallas
    /// materializes in the order of the axis names.
    Mesh { mesh: Mesh, coordinates: Vec<Option<ScalarArg>>, named: bool },
}

impl From<ScalarArg> for Peer {
    fn from(id: ScalarArg) -> Self {
        Peer(Address::Logical(id))
    }
}

impl From<Scalar> for Peer {
    fn from(id: Scalar) -> Self {
        Peer(Address::Logical(id.into()))
    }
}

impl From<i32> for Peer {
    fn from(id: i32) -> Self {
        Peer(Address::Logical(id.into()))
    }
}

/// One side of a remote DMA: an HBM array or part of one, or a VMEM ref,
/// scratch buffer or part of one. The target names the peer's instance of
/// the memref, at the same address as the local one (the peers run the same
/// kernel).
///
/// A VMEM side borrows its buffer until the DMA is waited for, so the buffer
/// cannot go into a local DMA meanwhile. Reading a target before
/// [`KernelBuilder::wait_remote`] is the kernel's responsibility, as with
/// several handles of one semaphore.
#[derive(Clone, Debug)]
pub struct RemoteView<'a> {
    side: Side,
    _borrow: PhantomData<&'a ()>,
}

#[derive(Clone, Debug)]
enum Side {
    Hbm(HbmView),
    Vmem { access: VmemAccess, index: Vec<Ix> },
}

// Every conversion works for any shorter borrow, so that the two sides of a
// DMA (say an input `Ref` and a slice of a scratch buffer) agree on one.
impl From<HbmRef> for RemoteView<'_> {
    fn from(array: HbmRef) -> Self {
        RemoteView { side: Side::Hbm(array.into()), _borrow: PhantomData }
    }
}

impl From<HbmView> for RemoteView<'_> {
    fn from(view: HbmView) -> Self {
        RemoteView { side: Side::Hbm(view), _borrow: PhantomData }
    }
}

impl From<Ref> for RemoteView<'_> {
    fn from(r: Ref) -> Self {
        RemoteView {
            side: Side::Vmem { access: r.access, index: Vec::new() },
            _borrow: PhantomData,
        }
    }
}

impl<'a, 'b: 'a> From<&'b VmemBuffer> for RemoteView<'a> {
    fn from(buffer: &'b VmemBuffer) -> Self {
        RemoteView {
            side: Side::Vmem { access: buffer.access, index: Vec::new() },
            _borrow: PhantomData,
        }
    }
}

impl<'a, 'b: 'a> From<VmemSlice<'b>> for RemoteView<'a> {
    fn from(slice: VmemSlice<'b>) -> Self {
        RemoteView {
            side: Side::Vmem { access: slice.access, index: slice.index },
            _borrow: PhantomData,
        }
    }
}

impl KernelBuilder<'_> {
    /// The logical id of the device running the kernel (`tpu.device_id`):
    /// its position in the device assignment, what [`Peer`]s from an `i32`
    /// name. Reading it does not make the kernel communicate.
    pub fn device_id(&mut self) -> Scalar {
        let op = DeviceIdOp::new(self.ctx);
        Scalar { value: self.push(op).result(self.ctx) }
    }

    /// This device's coordinate along `axis` of `mesh`
    /// (`jax.lax.axis_index`): `(device_id / minor) % size`, `minor` the
    /// product of the sizes of the later axes.
    pub fn axis_index(&mut self, mesh: &Mesh, axis: &str) -> Result<Scalar, KernelError> {
        let axis = mesh.axis(axis)?;
        Ok(self.axis_coordinate(mesh, axis))
    }

    /// The logical id of `peer` (Pallas' `device_id_to_logical`): `peer`
    /// itself, or its mesh coordinates linearized.
    pub fn logical_id(&mut self, peer: impl Into<Peer>) -> Scalar {
        self.peer_id(&peer.into())
    }

    fn axis_coordinate(&mut self, mesh: &Mesh, axis: usize) -> Scalar {
        // Pallas emits the size before the divisor, and divides even by 1.
        let device = self.device_id();
        let size = self.constant(mesh.shape[axis] as i32);
        let minor = self.constant(mesh.strides()[axis] as i32);
        let major = self.idiv(device, minor);
        self.irem(major, size)
    }

    /// Materializes the literal parts of `peer` where Pallas materializes
    /// the literal operands of a primitive: before its lowering rule runs,
    /// in the order the operands are flattened. A wait for a send emits
    /// them only to drop them.
    pub(crate) fn peer_literals(&mut self, peer: &Peer) {
        match &peer.0 {
            Address::Logical(id) => {
                self.scalar(*id);
            }
            Address::Mesh { mesh, coordinates, named } => {
                self.mesh_literals(mesh, coordinates, *named);
            }
        }
    }

    /// The coordinates of a mesh peer that are known, the literal ones
    /// materialized (a dict is flattened in the order of its keys).
    fn mesh_literals(
        &mut self,
        mesh: &Mesh,
        coordinates: &[Option<ScalarArg>],
        named: bool,
    ) -> Vec<Option<Scalar>> {
        let mut order: Vec<usize> = (0..coordinates.len()).collect();
        if named {
            order.sort_by(|&a, &b| mesh.names[a].cmp(&mesh.names[b]));
        }
        let mut values: Vec<Option<Scalar>> = coordinates
            .iter()
            .map(|c| match c {
                Some(ScalarArg::Value(v)) => Some(*v),
                _ => None,
            })
            .collect();
        for axis in order {
            if let Some(ScalarArg::Const(c)) = coordinates[axis] {
                values[axis] = Some(self.constant(c));
            }
        }
        values
    }

    /// The logical id of `peer`, as the lowering of a primitive that takes
    /// it computes it: literals first, then the missing mesh coordinates
    /// (`axis_index`, in axis order), then `sum(c * stride)` from `0`.
    pub(crate) fn peer_id(&mut self, peer: &Peer) -> Scalar {
        let (mesh, coordinates, named) = match &peer.0 {
            Address::Logical(id) => return self.scalar(*id),
            Address::Mesh { mesh, coordinates, named } => (mesh, coordinates, *named),
        };
        let values = self.mesh_literals(mesh, coordinates, named);
        let coordinates: Vec<Scalar> = values
            .into_iter()
            .enumerate()
            .map(|(axis, value)| match value {
                Some(value) => value,
                None => self.axis_coordinate(mesh, axis),
            })
            .collect();
        let mut total: Option<Scalar> = None;
        for (coordinate, stride) in coordinates.into_iter().zip(mesh.strides()) {
            let stride = self.constant(stride as i32);
            let term = self.imul(coordinate, stride);
            let sum = match total {
                Some(sum) => sum,
                None => self.constant(0),
            };
            total = Some(self.iadd(sum, term));
        }
        // A mesh has at least one axis, so the sum has a term.
        total.unwrap_or_else(|| self.constant(0))
    }

    /// `view` as a memref value for a DMA, with its type.
    pub(crate) fn remote_side(
        &mut self,
        view: &RemoteView<'_>,
    ) -> Result<(Value, TypeHandle), KernelError> {
        match &view.side {
            Side::Hbm(hbm) => self.memref_view(hbm.base.value, hbm.base.memref_ty, &hbm.index),
            Side::Vmem { access, index } => {
                let dims = self.dims_of(access.tile_ty);
                let elem = scalar_type(self.ctx, access.dtype);
                let memref_ty: TypeHandle =
                    MemRefType::get(self.ctx, dims, elem, MemorySpace::Vmem).into();
                self.memref_view(access.value, memref_ty, index)
            }
        }
    }
}
