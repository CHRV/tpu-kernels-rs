//! One kernel for any elementwise computation.

use tpu_hlo::{Graph, Value};
use tpu_kernel::DimensionSemantics::Parallel;
use tpu_kernel::Grid;
use tpu_kiln::{In, KilnError, Kx, Signature, Spec, Tile};
use tpu_types::TensorSpec;

use super::{Compute, LANES, Lanes, cached, kernel_name, rows_map};
use crate::Error;

/// `body` applied elementwise to `inputs`, arrays of one shape and of the
/// dtype of `K`; the result has that shape and the dtype of `O`.
///
/// The kernel sees the inputs as `[rows, 128]` blocks ([`Lanes`]) and
/// `body` gets one tile of each, in order, and gives the tile of the
/// result: `|_, t| t[0] + t[1]`. `key` names what `body` computes,
/// constants included (`"add"`, `"mul_scalar_0x40000000"`): two bodies
/// with one key are one kernel.
pub(crate) fn map<K: Compute, O: Compute>(
    g: &mut Graph,
    key: &str,
    inputs: &[Value],
    body: impl for<'c> Fn(Kx<'c>, &[Tile<'c, 2, K>]) -> Tile<'c, 2, O>,
) -> Result<Value, Error> {
    let Some(&first) = inputs.first() else {
        return Err(Error::Lowering(format!("elementwise `{key}` without operands")));
    };
    let dims = g.spec(first)?.dims.clone();
    for &input in inputs {
        let spec = g.spec(input)?;
        if spec.dtype != K::DTYPE || spec.dims != dims {
            return Err(Error::Lowering(format!(
                "elementwise `{key}`: operand {spec:?}, expected {:?} of {dims:?}",
                K::DTYPE
            )));
        }
    }
    let count: i64 = dims.iter().product();
    if count == 0 {
        return Ok(g.constant(TensorSpec::new(O::DTYPE, dims), 0.0)?);
    }
    let lanes = Lanes::new(count);
    let laid = inputs.iter().map(|&v| lanes.lay_out(g, v)).collect::<Result<Vec<_>, _>>()?;
    // StableHLO's names tell signed from unsigned (`i32`, `ui32`); MLIR's
    // (`DType`'s `Display`) do not.
    let full_key = format!(
        "map_{key}_{}_{}_{}x{}",
        K::DTYPE.stablehlo_name(),
        O::DTYPE.stablehlo_name(),
        inputs.len(),
        lanes.rows
    );
    let call = cached(&full_key, || {
        let mut kernel = Signature::new(kernel_name(&full_key));
        kernel.grid(Grid::new([lanes.rows / lanes.block]).semantics([Parallel]));
        let block = [lanes.block, LANES];
        let ins: Vec<In<2, K>> = (0..inputs.len())
            .map(|_| {
                kernel.input_blocked(Spec::new(K::name(), [lanes.rows, LANES]), block, rows_map())
            })
            .collect();
        let out =
            kernel.output_blocked(Spec::new(O::name(), [lanes.rows, LANES]), block, rows_map());
        kernel.build(|kx, args| {
            let tiles = ins
                .iter()
                .map(|&input| Ok(kx.open_in(args, input)?.load()))
                .collect::<Result<Vec<_>, KilnError>>()?;
            kx.open_out(args, out)?.store(body(kx, &tiles));
            Ok(())
        })
    })?;
    let result = g.call(&call, &laid)?[0];
    lanes.gather(g, result, &dims)
}
