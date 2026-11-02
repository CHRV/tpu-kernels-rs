//! Generation from a prompt, on the TPU named by `TPU_LIBRARY_PATH`.
//!
//! ```text
//! generate DIR "The capital of France is" [--tokens 16] [--max-len 256]
//!     [--temperature T [--top-k K] [--top-p P] [--seed S]] [--stepwise]
//!     [--speculative] [--image FILE | --video DIR --fps F] [--f32] [--cores N [--xla-sum | --ordered-sum]]
//! generate DIR --prompts tools/qwen35/prompts.txt [...]
//! ```
//!
//! Greedy by default, `bf16` activations (`--f32` for the `f32` ones that
//! match transformers in float32). Prints the new token ids, the text, and the five best
//! logits of the first new token, the format `tools/qwen35/reference.py`
//! prints too. `--stepwise` reads the prompt one token at a time instead of
//! in chunks, which must give the same tokens; `--speculative` decodes with
//! the multi-token prediction head (greedy only), which must too. With
//! `--image` (PNG or JPEG), each prompt is `<|vision_start|>`, the image,
//! `<|vision_end|>`, then the text, as `tools/qwen35/reference_image.py`
//! builds it. With `--video`, the frames are the image files of `DIR` in
//! name order, from a source at `F` frames per second; the frames transformers
//! would sample are kept, and the prompt is written the way its processor
//! writes it (`tools/qwen35/reference_video.py`).
//!
//! `--cores N` splits the model over the first `N` cores (tensor
//! parallelism, `Model::load`): greedy decoding must give the tokens of one
//! core, up to near ties.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use qwen35::{
    CoreSum, GenerateOptions, Image, ImageEmbedding, Model, Numerics, Sampling, Segment, Tokenizer,
    Video, frame_times, sample_frames,
};
use tpu_runtime::Runtime;

type Failure = Box<dyn std::error::Error>;

fn flag<T: FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// `(new tokens, prompt)` pairs: the prompt argument, or the lines of the
/// `--prompts` file (`NEW_TOKENS<TAB>PROMPT`, `#` for comments).
fn prompts(args: &[String]) -> Result<Vec<(usize, String)>, Failure> {
    let Some(file) = args.iter().position(|a| a == "--prompts").and_then(|i| args.get(i + 1))
    else {
        let prompt = args.get(1).ok_or("usage: generate DIR PROMPT")?;
        return Ok(vec![(flag(args, "--tokens", 16), prompt.clone())]);
    };
    let mut prompts = Vec::new();
    for line in std::fs::read_to_string(file)?.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (tokens, prompt) = line.split_once('\t').ok_or("a prompt line needs a tab")?;
        prompts.push((tokens.parse()?, prompt.to_owned()));
    }
    Ok(prompts)
}

fn run() -> Result<(), Failure> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.first().ok_or("usage: generate DIR PROMPT")?);
    let max_len = flag(&args, "--max-len", 256usize);
    let mut options = GenerateOptions {
        max_new: flag(&args, "--tokens", 16),
        sampling: Sampling {
            temperature: flag(&args, "--temperature", 0.0),
            top_k: flag(&args, "--top-k", 0),
            top_p: flag(&args, "--top-p", 1.0),
            seed: flag(&args, "--seed", 0),
        },
        chunked_prompt: !args.iter().any(|a| a == "--stepwise"),
        speculative: args.iter().any(|a| a == "--speculative"),
    };

    let tokenizer = Tokenizer::from_dir(&dir)?;
    let started = Instant::now();
    let numerics = if args.iter().any(|a| a == "--f32") { Numerics::F32 } else { Numerics::Bf16 };
    let runtime = Runtime::from_env()?.with_cores(flag(&args, "--cores", 1))?;
    let sum = if args.iter().any(|a| a == "--xla-sum") {
        CoreSum::AllReduce
    } else if args.iter().any(|a| a == "--ordered-sum") {
        CoreSum::Ordered
    } else {
        CoreSum::Rdma
    };
    let model = Model::load_split(runtime, &dir, max_len, numerics, sum)?;
    println!("loaded in {:.1}s ({numerics:?})", started.elapsed().as_secs_f32());
    let mib = |bytes: usize| bytes as f64 / f64::from(1 << 20);
    println!(
        "device memory: weights {:.0} MiB, one generation's state {:.0} MiB at max_len {max_len}",
        mib(model.weight_bytes()),
        mib(model.new_state()?.bytes())
    );
    let value = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1));
    let media = match (value("--image"), value("--video")) {
        (Some(path), _) => Some(Media::Image(encode_image(&model, path)?)),
        (None, Some(dir)) => {
            let (embedding, times) = encode_video(&model, dir, flag(&args, "--fps", 24.0))?;
            Some(Media::Video(embedding, times))
        }
        (None, None) => None,
    };
    for (new_tokens, prompt) in prompts(&args)? {
        println!("=== prompt: {}", prompt.chars().take(60).collect::<String>());
        options.max_new = new_tokens;
        report(&model, &tokenizer, &tokenizer.encode(&prompt)?, media.as_ref(), &options)?;
    }
    Ok(())
}

/// What the prompt shows the model.
enum Media {
    Image(ImageEmbedding),
    /// A video and the time of each pair of frames.
    Video(ImageEmbedding, Vec<f64>),
}

/// Reads the frames of a video from the image files of `dir`, keeps the
/// ones transformers samples, and runs the vision tower on them.
fn encode_video(model: &Model, dir: &str, fps: f64) -> Result<(ImageEmbedding, Vec<f64>), Failure> {
    let mut paths: Vec<_> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "png" || x == "jpg"))
        .collect();
    paths.sort();
    let indices = sample_frames(paths.len(), fps);
    let frames = indices
        .iter()
        .map(|&i| {
            let decoded = image::open(&paths[i])?.to_rgb8();
            let (width, height) = (decoded.width() as usize, decoded.height() as usize);
            Ok(Image::new(width, height, decoded.into_raw())?)
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let video = Video { frames, indices: indices.clone(), fps };
    let times = frame_times(&video);
    let started = Instant::now();
    let embedding = model.encode_video(&video)?;
    let (rows, columns) = embedding.grid();
    println!(
        "video of {} frames, sampled {indices:?}: {} pairs of {rows}x{columns} patches, {} tokens \
         each, encoded in {:.1} ms",
        paths.len(),
        embedding.frames(),
        embedding.tokens(),
        1000.0 * started.elapsed().as_secs_f32()
    );
    Ok((embedding, times))
}

/// Reads an image file and runs the vision tower on it.
fn encode_image(model: &Model, path: &str) -> Result<ImageEmbedding, Failure> {
    let decoded = image::open(path)?.to_rgb8();
    let (width, height) = (decoded.width() as usize, decoded.height() as usize);
    let picture = Image::new(width, height, decoded.into_raw())?;
    // The first encoding compiles the tower's kernels for this size.
    let started = Instant::now();
    model.encode_image(&picture)?;
    let compiled = started.elapsed();
    let started = Instant::now();
    let embedding = model.encode_image(&picture)?;
    let (rows, columns) = embedding.grid();
    println!(
        "image {width}x{height}: {rows}x{columns} patches, {} tokens, encoded in {:.1} ms \
         ({:.1} ms the first time, compiling)",
        embedding.tokens(),
        1000.0 * started.elapsed().as_secs_f32(),
        1000.0 * compiled.as_secs_f32()
    );
    Ok(embedding)
}

fn report(
    model: &Model,
    tokenizer: &Tokenizer,
    ids: &[u32],
    media: Option<&Media>,
    options: &GenerateOptions,
) -> Result<(), Failure> {
    let c = model.config();
    let (start, end) = (c.vision_start_token_id, c.vision_end_token_id);
    let generation = match media {
        Some(Media::Image(image)) => {
            let mut after = vec![end];
            after.extend_from_slice(ids);
            let segments = [Segment::Text(&[start]), Segment::Image(image), Segment::Text(&after)];
            model.generate_segments(&segments, options)?
        }
        Some(Media::Video(video, times)) => {
            // `<|vision_start|>`, then `<T seconds><|vision_start|>` pair
            // `<|vision_end|>` for each pair, then `<|vision_end|>`.
            let mut texts = Vec::new();
            for (i, time) in times.iter().enumerate() {
                let mut text = if i == 0 { vec![start] } else { vec![end] };
                text.extend(tokenizer.encode(&format!("<{time:.1} seconds>"))?);
                text.push(start);
                texts.push(text);
            }
            let mut after = vec![end, end];
            after.extend_from_slice(ids);
            let mut segments = Vec::new();
            for (i, text) in texts.iter().enumerate() {
                segments.push(Segment::Text(text));
                segments.push(Segment::Video(video, i));
            }
            segments.push(Segment::Text(&after));
            model.generate_segments(&segments, options)?
        }
        None => model.generate(ids, options)?,
    };
    let tokens = &generation.tokens;
    let prompt_ms = 1000.0 * generation.prompt_time.as_secs_f32();
    let decode_ms = 1000.0 * generation.decode_time.as_secs_f32();
    println!(
        "{} prompt tokens in {prompt_ms:.1} ms; {} new tokens, {:.1} ms per token after the first",
        generation.prompt_tokens,
        tokens.len(),
        decode_ms / tokens.len().saturating_sub(1).max(1) as f32
    );
    if generation.drafted > 0 {
        println!("speculative: {} of {} guesses accepted", generation.accepted, generation.drafted);
    }
    println!("prompt ids: {ids:?}");
    println!("tokens: {tokens:?}");
    println!("text: {:?}", tokenizer.decode(tokens)?);
    let mut ranked: Vec<(usize, f32)> =
        generation.first_logits.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top: Vec<String> = ranked.iter().take(5).map(|(i, v)| format!("{i}:{v:.3}")).collect();
    println!("top5: {}", top.join(" "));
    Ok(())
}

fn main() -> ExitCode {
    run().map(|()| ExitCode::SUCCESS).unwrap_or_else(|e| {
        eprintln!("error: {e}");
        ExitCode::FAILURE
    })
}
