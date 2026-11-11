//! StableHLO wrapper for Mosaic kernels.
//!
//! libtpu runs a Mosaic kernel through an XLA custom call named
//! `tpu_custom_call`. The serialized kernel travels base64-encoded inside the
//! JSON `backend_config` of that call. This crate prints, in MLIR text form,
//! which PJRT accepts as a program in the `"mlir"` format (verified on TPU
//! v5e, see `reference/README.md`), the smallest StableHLO module that does
//! this ([`MosaicCall::to_stablehlo`]), and modules that chain several kernel
//! calls ([`Graph`]), so that one PJRT execution runs them all.
//!
//! It must not depend on the IR stack (pliron): kernels arrive serialized.

use std::fmt::Write as _;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use tpu_types::TensorSpec;

mod graph;

pub use graph::{Graph, GraphError, Groups, ReduceOp, Value};

/// Name of the XLA custom call target that executes Mosaic kernels.
pub const TPU_CUSTOM_CALL_TARGET: &str = "tpu_custom_call";

/// A single Mosaic kernel invocation, as seen from StableHLO.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MosaicCall {
    /// Kernel name, used by XLA for profiling and error messages.
    pub kernel_name: String,
    /// Serialized Mosaic module: textual or bytecode MLIR, already mangled
    /// with the `stable_mosaic.` prefix and carrying its version attribute.
    pub body: Vec<u8>,
    /// Types of the call operands, in kernel argument order.
    pub operands: Vec<TensorSpec>,
    /// Types of the call results.
    pub results: Vec<TensorSpec>,
    /// Whether libtpu must run Mosaic layout inference on the kernel. Kernels
    /// written with high-level `vector` ops (all of ours) need it.
    pub needs_layout_passes: bool,
    /// Whether the kernel talks to other devices (remote DMAs or semaphore
    /// signals).
    pub has_communication: bool,
    /// Id of the barrier semaphore shared by the devices of a kernel that
    /// uses one (Pallas' `collective_id`).
    pub collective_id: Option<u32>,
    /// Pairs `(operand, result)`: the result reuses the operand's buffer
    /// (Pallas' `input_output_aliases`). The operand is also marked as
    /// donated to that result in `@main`, as `jax.jit(donate_argnums=...)`
    /// does, so that XLA need not copy it.
    pub aliases: Vec<(usize, usize)>,
    /// Scoped VMEM the kernel may use, in bytes, instead of libtpu's
    /// default (Pallas' `vmem_limit_bytes`).
    pub vmem_limit_bytes: Option<u64>,
    /// Whether libtpu must legalize StableHLO ops in the kernel body
    /// (`jax_mosaic_allow_hlo`, Kiln's spliced StableHLO).
    pub needs_hlo_passes: bool,
}

impl MosaicCall {
    /// Creates a call with layout passes enabled.
    pub fn new(
        kernel_name: impl Into<String>,
        body: impl Into<Vec<u8>>,
        operands: Vec<TensorSpec>,
        results: Vec<TensorSpec>,
    ) -> Self {
        Self {
            kernel_name: kernel_name.into(),
            body: body.into(),
            operands,
            results,
            needs_layout_passes: true,
            has_communication: false,
            collective_id: None,
            aliases: Vec::new(),
            vmem_limit_bytes: None,
            needs_hlo_passes: false,
        }
    }

    /// JSON `backend_config` understood by libtpu's `tpu_custom_call`.
    pub fn backend_config(&self) -> String {
        let mut communication = String::new();
        if self.has_communication {
            communication.push_str(r#""has_communication": true, "#);
        }
        if let Some(id) = self.collective_id {
            let _ = write!(communication, r#""collective_id": {id}, "#);
        }
        // Where `jax._src.tpu_custom_call` writes it: before the
        // serialization format, and only when set.
        if self.needs_hlo_passes {
            communication.push_str(r#""needs_hlo_passes": true, "#);
        }
        // Written as `jax._src.tpu_custom_call` does, after the call's own
        // config: memory space 1 is VMEM.
        let scoped = match self.vmem_limit_bytes {
            Some(bytes) => format!(
                r#", "scoped_memory_configs": [{{"memory_space":1, "offset": 0, "size": {bytes}}}]"#
            ),
            None => String::new(),
        };
        format!(
            concat!(
                r#"{{"custom_call_config": {{"body": "{}", {}"#,
                r#""serialization_format": 1, "needs_layout_passes": {}}}{}}}"#
            ),
            BASE64.encode(&self.body),
            communication,
            self.needs_layout_passes,
            scoped,
        )
    }

    /// Prints a StableHLO module whose `@main` forwards its arguments to the
    /// kernel and returns its results.
    pub fn to_stablehlo(&self, module_name: &str) -> String {
        let mut out = String::new();
        // `write!` into a `String` cannot fail.
        let _ = writeln!(out, "{}", module_header(module_name, 1));
        let params = parameters(&self.operands, &self.aliases);
        self.write_function(&mut out, "public", "main", &params);
        let _ = writeln!(out, "}}");
        out
    }

    /// Writes `func.func {visibility} @{name}(params)`, whose body runs the
    /// kernel on its parameters and returns the results.
    pub(crate) fn write_function(
        &self,
        out: &mut String,
        visibility: &str,
        name: &str,
        params: &[String],
    ) {
        let names: Vec<String> = (0..self.operands.len()).map(|i| format!("%arg{i}")).collect();
        let result_types: Vec<String> = self.results.iter().map(tensor_type).collect();
        let _ = writeln!(
            out,
            "  func.func {visibility} @{name}({}) -> {} {{",
            params.join(", "),
            result_list(&result_types)
        );
        let _ = writeln!(out, "    {}", self.custom_call_op("0", &names));
        let _ = writeln!(
            out,
            "    return {} : {}",
            self.result_values("0").join(", "),
            result_types.join(", ")
        );
        let _ = writeln!(out, "  }}");
    }

    /// The `stablehlo.custom_call` op that runs the kernel on `operands`
    /// (SSA names), its results named after `%name`.
    pub(crate) fn custom_call_op(&self, name: &str, operands: &[String]) -> String {
        let operand_types: Vec<String> = self.operands.iter().map(tensor_type).collect();
        let result_types: Vec<String> = self.results.iter().map(tensor_type).collect();
        let defined = if self.results.len() == 1 {
            format!("%{name}")
        } else {
            format!("%{name}:{}", self.results.len())
        };
        let mut aliases = String::new();
        if !self.aliases.is_empty() {
            let pairs: Vec<String> = self
                .aliases
                .iter()
                .map(|&(operand, result)| {
                    // A single result is not a tuple: it has no index.
                    let index =
                        if self.results.len() == 1 { String::new() } else { result.to_string() };
                    format!(
                        "#stablehlo.output_operand_alias<output_tuple_indices = [{index}], \
                         operand_index = {operand}, operand_tuple_indices = []>"
                    )
                })
                .collect();
            aliases = format!(", output_operand_aliases = [{}]", pairs.join(", "));
        }
        // Row-major layouts for every operand and result, as JAX writes them:
        // without them XLA may hand the kernel an operand in another layout
        // (the result of a transpose, say), which Mosaic reads as row-major.
        let layouts = |specs: &[TensorSpec]| {
            let each: Vec<String> = specs.iter().map(|s| row_major_layout(s.dims.len())).collect();
            format!("[{}]", each.join(", "))
        };
        format!(
            "{defined} = stablehlo.custom_call @{TPU_CUSTOM_CALL_TARGET}({}) \
             {{backend_config = {}, kernel_name = {}, operand_layouts = {}{aliases}, \
             result_layouts = {}}} : ({}) -> {}",
            operands.join(", "),
            mlir_string(&self.backend_config()),
            mlir_string(&self.kernel_name),
            layouts(&self.operands),
            layouts(&self.results),
            operand_types.join(", "),
            result_list(&result_types),
        )
    }

    /// The SSA names of the results of an op defining `%name` with the
    /// kernel's results.
    pub(crate) fn result_values(&self, name: &str) -> Vec<String> {
        if self.results.len() == 1 {
            vec![format!("%{name}")]
        } else {
            (0..self.results.len()).map(|i| format!("%{name}#{i}")).collect()
        }
    }
}

/// The row-major layout of a rank-`rank` array as a custom call's
/// `operand_layouts` entry: its dimensions from minor to major, as JAX prints
/// them (`dense<[1, 0]> : tensor<2xindex>`, `dense<0> : tensor<1xindex>`).
fn row_major_layout(rank: usize) -> String {
    match rank {
        0 => "dense<> : tensor<0xindex>".to_owned(),
        1 => "dense<0> : tensor<1xindex>".to_owned(),
        _ => {
            let dims: Vec<String> = (0..rank).rev().map(|d| d.to_string()).collect();
            format!("dense<[{}]> : tensor<{rank}xindex>", dims.join(", "))
        }
    }
}

/// The parameters `%argI: type` of a function taking `specs`, with
/// `tf.aliasing_output` on those that `aliases` (pairs `(parameter, result)`)
/// give a result.
pub(crate) fn parameters(specs: &[TensorSpec], aliases: &[(usize, usize)]) -> Vec<String> {
    specs
        .iter()
        .enumerate()
        .map(|(i, t)| match aliases.iter().find(|&&(parameter, _)| parameter == i) {
            Some((_, result)) => {
                format!("%arg{i}: {} {{tf.aliasing_output = {result} : i32}}", tensor_type(t))
            }
            None => format!("%arg{i}: {}", tensor_type(t)),
        })
        .collect()
}

/// The first line of a module that `replicas` devices run.
pub(crate) fn module_header(module_name: &str, replicas: usize) -> String {
    format!(
        "module @{module_name} attributes {{mhlo.num_partitions = 1 : i32, \
         mhlo.num_replicas = {replicas} : i32}} {{"
    )
}

/// Prints a StableHLO ranked tensor type, e.g. `tensor<8x128xf32>`.
pub fn tensor_type(spec: &TensorSpec) -> String {
    if spec.dims.is_empty() {
        format!("tensor<{}>", spec.dtype.stablehlo_name())
    } else {
        format!("tensor<{}x{}>", spec.dims_mlir(), spec.dtype.stablehlo_name())
    }
}

pub(crate) fn result_list(types: &[String]) -> String {
    if types.len() == 1 { types[0].clone() } else { format!("({})", types.join(", ")) }
}

/// Quotes `s` as an MLIR string literal.
///
/// Quotes and backslashes are escaped, and bytes outside printable ASCII use
/// MLIR's two-digit hex escape (`\0A`).
pub fn mlir_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for byte in s.bytes() {
        match byte {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x20..=0x7e => out.push(char::from(byte)),
            _ => {
                let _ = write!(out, "\\{byte:02X}");
            }
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use tpu_types::spec;

    use super::*;

    #[test]
    fn mlir_string_escapes() {
        assert_eq!(mlir_string(r#"a"b\c"#), r#""a\"b\\c""#);
        assert_eq!(mlir_string("x\ny"), r#""x\0Ay""#);
    }

    #[test]
    fn backend_config_is_json_with_base64_body() {
        let call = MosaicCall::new("k", b"hi".to_vec(), vec![], vec![]);
        assert_eq!(
            call.backend_config(),
            r#"{"custom_call_config": {"body": "aGk=", "serialization_format": 1, "needs_layout_passes": true}}"#
        );
    }

    #[test]
    fn backend_config_declares_communication() {
        let mut call = MosaicCall::new("k", b"hi".to_vec(), vec![], vec![]);
        call.has_communication = true;
        call.collective_id = Some(3);
        assert_eq!(
            call.backend_config(),
            concat!(
                r#"{"custom_call_config": {"body": "aGk=", "has_communication": true, "#,
                r#""collective_id": 3, "serialization_format": 1, "needs_layout_passes": true}}"#
            )
        );
    }

    #[test]
    fn backend_config_asks_for_hlo_passes() {
        let mut call = MosaicCall::new("k", b"hi".to_vec(), vec![], vec![]);
        call.needs_hlo_passes = true;
        assert_eq!(
            call.backend_config(),
            concat!(
                r#"{"custom_call_config": {"body": "aGk=", "needs_hlo_passes": true, "#,
                r#""serialization_format": 1, "needs_layout_passes": true}}"#
            )
        );
    }

    #[test]
    fn backend_config_sets_the_scoped_vmem() {
        let mut call = MosaicCall::new("k", b"hi".to_vec(), vec![], vec![]);
        call.vmem_limit_bytes = Some(100 << 20);
        // `pltpu.CompilerParams(vmem_limit_bytes=100 << 20)` in jax 0.11.
        assert_eq!(
            call.backend_config(),
            concat!(
                r#"{"custom_call_config": {"body": "aGk=", "serialization_format": 1, "#,
                r#""needs_layout_passes": true}, "scoped_memory_configs": "#,
                r#"[{"memory_space":1, "offset": 0, "size": 104857600}]}"#
            )
        );
    }

    #[test]
    fn stablehlo_module_with_aliases() {
        let (small, cache) = (spec::f32([8, 128]), spec::f32([64, 128]));
        let mut call = MosaicCall::new(
            "kernel",
            b"B".to_vec(),
            vec![small.clone(), cache.clone()],
            vec![small, cache],
        );
        call.aliases = vec![(1, 1)];
        let text = call.to_stablehlo("m");
        // The same attributes as `jax.jit(pallas_call(..., input_output_aliases={1: 1}),
        // donate_argnums=(1,))`.
        assert!(text.contains("%arg1: tensor<64x128xf32> {tf.aliasing_output = 1 : i32})"));
        assert!(text.contains(
            "output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = \
             [1], operand_index = 1, operand_tuple_indices = []>], result_layouts = "
        ));
    }

    #[test]
    fn stablehlo_module_single_result() {
        let t = spec::f32([8, 128]);
        let call = MosaicCall::new("mul", b"B".to_vec(), vec![t.clone(), t.clone()], vec![t]);
        let text = call.to_stablehlo("m");
        assert!(text.contains(
            "func.func public @main(%arg0: tensor<8x128xf32>, %arg1: tensor<8x128xf32>) \
             -> tensor<8x128xf32> {"
        ));
        assert!(text.contains("stablehlo.custom_call @tpu_custom_call(%arg0, %arg1)"));
        // Operand and result layouts as JAX writes them (`reference/mosaic/add.stablehlo.mlir`).
        assert!(text.contains(
            r#"kernel_name = "mul", operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>], result_layouts = [dense<[1, 0]> : tensor<2xindex>]}"#
        ));
        assert!(text.contains("return %0 : tensor<8x128xf32>"));
    }
}
