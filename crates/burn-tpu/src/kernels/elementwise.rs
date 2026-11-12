//! One kernel for any elementwise computation.

use tpu_hlo::{Graph, Value};
use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::Grid;
use tpu_kiln::{Float, FloatDType, In, KilnError, Kx, Signature, SmemIn, Spec, Target, Tile};
use tpu_types::{DType, TensorSpec};

use super::{Compute, LANES, Lanes, cached, kernel_name, rows_map};
use crate::Error;

/// `body` applied elementwise to `inputs`, arrays of one shape; each input
/// is stored as its own dtype (one [`Compute::storage`] of `K`), the result
/// as `out` when `O` takes that dtype, else in `O`'s 32-bit type. The result
/// has that shape.
///
/// The kernel sees the inputs as `[rows, 128]` blocks ([`Lanes`]), casts each
/// block to the compute type `K` after loading it, and `body` gets one tile of
/// each, in order, and gives the tile of the result, which is cast to the
/// storage type before it is stored: `|_, t| t[0] + t[1]`. `key` names what
/// `body` computes, constants included (`"add"`, `"mul_scalar_0x40000000"`):
/// two bodies with one key are one kernel.
pub(crate) fn map<K: Compute, O: Compute>(
    g: &mut Graph,
    key: &str,
    inputs: &[Value],
    out: DType,
    body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>]) -> Tile<'c, 2, O>,
) -> Result<Value, Error> {
    map_with::<K, O>(g, key, inputs, &[], out, |kx, tiles, _| body(kx, tiles))
}

/// [`map`] with `scalars` too: `f32[1]` arrays the kernel takes in SMEM,
/// which `body` gets as `f32` tiles of the shape of the others, after the
/// tiles of `inputs`. Their values are not in the kernel, which is the same
/// for every value: `key` must not name them.
pub(crate) fn map_with<K: Compute, O: Compute>(
    g: &mut Graph,
    key: &str,
    inputs: &[Value],
    scalars: &[Value],
    out: DType,
    body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>], &[Tile<'c, 2, Float>]) -> Tile<'c, 2, O>,
) -> Result<Value, Error> {
    for &scalar in scalars {
        let spec = g.spec(scalar)?;
        if spec.dtype != DType::F32 || spec.dims != [1] {
            return Err(Error::Lowering(format!(
                "elementwise `{key}`: scalar operand {spec:?}, expected f32[1]"
            )));
        }
    }
    let Some(&first) = inputs.first() else {
        return Err(Error::Lowering(format!("elementwise `{key}` without operands")));
    };
    let dims = g.spec(first)?.dims.clone();
    let mut storages = Vec::with_capacity(inputs.len());
    for &input in inputs {
        let spec = g.spec(input)?;
        let Some(storage) = K::storage(spec.dtype) else {
            return Err(Error::Lowering(format!(
                "elementwise `{key}`: operand {spec:?} is not stored as {}",
                K::NAME
            )));
        };
        if spec.dims != dims {
            return Err(Error::Lowering(format!(
                "elementwise `{key}`: operand {spec:?}, expected {dims:?}"
            )));
        }
        storages.push(storage);
    }
    let out_name = O::storage(out).unwrap_or_else(O::name);
    let out_dtype = out_name.dtype();
    let count: i64 = dims.iter().product();
    if count == 0 {
        return Ok(g.constant(TensorSpec::new(out_dtype, dims), 0.0)?);
    }
    let dtypes: Vec<DType> = storages.iter().map(|s| s.dtype()).chain([out_dtype]).collect();
    let lanes = Lanes::new(count, &dtypes);
    let laid = inputs.iter().map(|&v| lanes.lay_out(g, v)).collect::<Result<Vec<_>, _>>()?;
    // StableHLO's names tell signed from unsigned (`i32`, `ui32`); MLIR's
    // (`DType`'s `Display`) do not.
    let names: Vec<&str> = dtypes.iter().map(|d| d.stablehlo_name()).collect();
    let full_key = format!("map_{key}_{}_{}_s{}", names.join("_"), lanes.rows, scalars.len());
    let call = cached(&full_key, || {
        let mut kernel = Signature::new(kernel_name(&full_key));
        kernel.grid(Grid::new([lanes.rows / lanes.block]).semantics([Parallel]));
        let block = [lanes.block, LANES];
        let ins: Vec<In<2, K>> = storages
            .iter()
            .map(|&storage| {
                kernel.input_blocked(Spec::new(storage, [lanes.rows, LANES]), block, rows_map())
            })
            .collect();
        let smem: Vec<SmemIn<1, Float>> =
            scalars.iter().map(|_| kernel.input_smem(Spec::new(FloatDType::F32, [1]))).collect();
        let out =
            kernel.output_blocked(Spec::new(out_name, [lanes.rows, LANES]), block, rows_map());
        kernel.build(|kx, args| {
            let tiles = ins
                .iter()
                .zip(&storages)
                .map(|(&input, storage)| {
                    let tile = kx.open_in(args, input)?.load();
                    Ok(if storage.dtype() == K::DTYPE {
                        tile
                    } else {
                        K::cast_tile(tile, K::name())
                    })
                })
                .collect::<Result<Vec<_>, KilnError>>()?;
            let scalars = smem
                .iter()
                .map(|&input| {
                    let zeros = kx.full(block, FloatDType::F32, 0.0);
                    Ok(kx.open_smem(args, input)?.load([kx.int(0).into()]).broadcast_like(zeros))
                })
                .collect::<Result<Vec<_>, KilnError>>()?;
            let result = body(kx, &tiles, &scalars);
            let result =
                if out_dtype == O::DTYPE { result } else { O::cast_tile(result, out_name) };
            kx.open_out(args, out)?.store(result);
            Ok(())
        })
    })?;
    let operands: Vec<Value> = laid.iter().chain(scalars).copied().collect();
    let result = g.call(&call, &operands)?[0];
    lanes.gather(g, result, &dims)
}
