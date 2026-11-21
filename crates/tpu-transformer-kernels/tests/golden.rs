//! The Mosaic and the StableHLO call of the kernels declared with
//! `#[tpu_kiln::kernel]` (`embed`, `embed_chunk`, `take_rows`, `copy_into`,
//! `rmsnorm`, `sum_parts`, `linear_partial`, `swiglu`, `insert_rows`), byte
//! for byte against `tests/golden/`.
//!
//! The files were written by the hand-written kernels these replaced (commit
//! 986f38a^), so a change of the macro or of a kernel that changes what
//! libtpu gets shows up here. `UPDATE_GOLDEN=1 cargo test -p
//! tpu-transformer-kernels --test golden` writes them again; review the diff
//! before committing it.
//!
//! The shapes are Qwen3.5-2B's (width 2048, MLP 6144, vocabulary 248320,
//! chunks of 128 rows, one token on 16, 8 cores for the split products),
//! plus a small one per kernel.

use std::fs;
use std::path::{Path, PathBuf};

use tpu_kernel::{Kernel, KernelError};
use tpu_transformer_kernels::Numerics;
use tpu_types::DType;

/// Qwen3.5-2B's hidden width.
const WIDTH: i64 = 2048;
/// Qwen3.5-2B's MLP width.
const MLP: i64 = 6144;
/// Qwen3.5-2B's vocabulary.
const VOCAB: i64 = 248320;
/// Tokens of a prompt chunk.
const CHUNK: i64 = 128;
/// Rows of the one-token kernels.
const ROWS: i64 = 16;
/// Qwen3.5-2B's `rms_norm_eps`.
const EPS: f32 = 1e-6;

/// Each case: the stem of its two files, and the kernel.
fn cases() -> Vec<(String, Result<Kernel, KernelError>)> {
    use tpu_transformer_kernels as k;
    let mut cases = Vec::new();
    let mut case = |name: String, kernel| cases.push((name, kernel));
    for (numerics, n) in [(Numerics::Bf16, "bf16"), (Numerics::F32, "f32")] {
        case(format!("embed_v{VOCAB}_w{WIDTH}_{n}"), k::embed(VOCAB, WIDTH, numerics));
        case(
            format!("embed_chunk_c{CHUNK}_v{VOCAB}_w{WIDTH}_{n}"),
            k::embed_chunk(CHUNK, VOCAB, WIDTH, numerics),
        );
        case(format!("take_rows_c{CHUNK}_w{WIDTH}_{n}"), k::take_rows(CHUNK, WIDTH, numerics));
        case(format!("rmsnorm_r{ROWS}_w{WIDTH}_{n}"), k::rmsnorm(ROWS, WIDTH, EPS, numerics));
        case(format!("rmsnorm_r{CHUNK}_w{WIDTH}_{n}"), k::rmsnorm(CHUNK, WIDTH, EPS, numerics));
        // The sum after the products out of the heads and the MLP, 8 cores.
        case(
            format!("sum_parts_cores8_r{ROWS}_w{WIDTH}_{n}"),
            k::sum_parts(8, ROWS, WIDTH, numerics),
        );
        // `down_proj` on 8 cores: 6144 / 8 inputs each.
        case(
            format!("linear_partial_r{ROWS}_k768_n{WIDTH}_{n}"),
            k::linear_partial(ROWS, 768, WIDTH, numerics),
        );
        case(format!("swiglu_r{ROWS}_k{WIDTH}_n{MLP}_{n}"), k::swiglu(ROWS, WIDTH, MLP, numerics));
        // The features of a 960x686 image (630 tokens, padded to 640).
        case(
            format!("insert_rows_c{CHUNK}_w{WIDTH}_fr640_{n}"),
            k::insert_rows(CHUNK, WIDTH, 640, numerics),
        );
    }
    // The chunk and split shapes in `bf16` only.
    let bf16 = Numerics::Bf16;
    case(format!("sum_parts_cores8_r{CHUNK}_w{WIDTH}_bf16"), k::sum_parts(8, CHUNK, WIDTH, bf16));
    // `o_proj` on 8 cores: 8 heads of 256 lanes, one per core.
    case(
        format!("linear_partial_r{CHUNK}_k256_n{WIDTH}_bf16"),
        k::linear_partial(CHUNK, 256, WIDTH, bf16),
    );
    case(format!("swiglu_r{CHUNK}_k{WIDTH}_n{MLP}_bf16"), k::swiglu(CHUNK, WIDTH, MLP, bf16));
    // Small shapes.
    case("embed_v256_w256_bf16".into(), k::embed(256, 256, bf16));
    case("embed_chunk_c32_v512_w256_f32".into(), k::embed_chunk(32, 512, 256, Numerics::F32));
    case("take_rows_c32_w256_bf16".into(), k::take_rows(32, 256, bf16));
    case("rmsnorm_r8_w128_f32".into(), k::rmsnorm(8, 128, 1e-5, Numerics::F32));
    case("sum_parts_cores2_r16_w256_f32".into(), k::sum_parts(2, 16, 256, Numerics::F32));
    case("linear_partial_r16_k128_n256_bf16".into(), k::linear_partial(16, 128, 256, bf16));
    case("swiglu_r16_k128_n256_f32".into(), k::swiglu(16, 128, 256, Numerics::F32));
    case("insert_rows_c128_w256_fr16_bf16".into(), k::insert_rows(CHUNK, 256, 16, bf16));
    // `copy_into` as `Server` uses it with 4 slots: the convolution state
    // (2 * 2048 + 2048 lanes), the DeltaNet memory (16 heads of 128 x 128,
    // `f32`), the key-value cache (`max_len` 1024, 2 heads of 256 lanes); and
    // an integer array, the other arm of its dtype dispatch.
    case("copy_into_r16_w6144_t64_bf16".into(), k::copy_into(ROWS, 6144, 4 * ROWS, DType::BF16));
    case("copy_into_r2048_w128_t8192_f32".into(), k::copy_into(2048, 128, 4 * 2048, DType::F32));
    case("copy_into_r1024_w512_t4096_f32".into(), k::copy_into(1024, 512, 4 * 1024, DType::F32));
    case("copy_into_r16_w128_t64_s32".into(), k::copy_into(ROWS, 128, 4 * ROWS, DType::S32));
    cases
}

fn golden_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden")
}

/// Why `actual` is not `expected`: the first line where they differ, cut
/// around the first differing character (the StableHLO call carries the
/// Mosaic in one long base64 line).
fn first_difference(expected: &str, actual: &str) -> String {
    let (mut e, mut a) = (expected.lines(), actual.lines());
    for line in 1.. {
        match (e.next(), a.next()) {
            (Some(x), Some(y)) if x == y => continue,
            (x, y) => {
                let (x, y) = (x.unwrap_or(""), y.unwrap_or(""));
                let column = x.chars().zip(y.chars()).take_while(|(p, q)| p == q).count();
                let start = column.saturating_sub(60);
                let show =
                    |l: &str| format!("{:?}", l.chars().skip(start).take(160).collect::<String>());
                return format!(
                    "line {line}, column {}:\n  golden: {}\n  now:    {}",
                    column + 1,
                    show(x),
                    show(y)
                );
            }
        }
    }
    unreachable!()
}

/// Compares `actual` with the golden file `name`, or writes it when updating;
/// returns the mismatch, if any.
fn check(name: &str, actual: &str, update: bool) -> Option<String> {
    let path = golden_dir().join(name);
    if update {
        fs::write(&path, actual).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
        return None;
    }
    match fs::read_to_string(&path) {
        Err(e) => {
            Some(format!("{name}: cannot read {} ({e}); UPDATE_GOLDEN=1 writes it", path.display()))
        }
        Ok(expected) if expected == actual => None,
        // The same lines but another ending (a missing final newline).
        Ok(expected) if expected.lines().eq(actual.lines()) => {
            Some(format!("{name}: differs at the end of the file only"))
        }
        Ok(expected) => Some(format!("{name}: {}", first_difference(&expected, actual))),
    }
}

#[test]
fn kernels_match_their_golden_files() {
    let update = std::env::var_os("UPDATE_GOLDEN").is_some_and(|v| v == "1");
    if update {
        fs::create_dir_all(golden_dir()).unwrap();
    }
    let mut failures = Vec::new();
    let mut expected_files = Vec::new();
    for (stem, kernel) in cases() {
        let kernel = kernel.unwrap_or_else(|e| panic!("building {stem}: {e}"));
        let lowered = tpu_runtime::lower(&kernel, Default::default())
            .unwrap_or_else(|e| panic!("lowering {stem}: {e}"));
        for (suffix, text) in
            [("mosaic.mlir", &lowered.mosaic), ("stablehlo.mlir", &lowered.stablehlo)]
        {
            let name = format!("{stem}.{suffix}");
            failures.extend(check(&name, text, update));
            expected_files.push(name);
        }
    }
    // A golden file no case writes is a case that was dropped by mistake.
    for entry in fs::read_dir(golden_dir()).unwrap() {
        let name = entry.unwrap().file_name().to_string_lossy().into_owned();
        if !expected_files.contains(&name) {
            failures.push(format!("{name}: no case writes it (delete it if that is intended)"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} problems with the {} golden files (UPDATE_GOLDEN=1 rewrites them):\n{}",
        failures.len(),
        expected_files.len(),
        failures.join("\n")
    );
}
