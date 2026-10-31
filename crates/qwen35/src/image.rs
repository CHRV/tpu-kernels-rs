//! Images for the vision tower, prepared the way the checkpoint's
//! `Qwen2VLImageProcessorFast` prepares them: resized to a multiple of 32
//! pixels, normalized to `[-1, 1]`, and cut into 16-pixel patches in the
//! order of the 2x2 blocks the patch merger joins.

use crate::error::{Error, Result};

/// Pixels per side of a patch.
pub const PATCH: usize = 16;
/// Patches per side of a block that becomes one token.
pub const MERGE: usize = 2;
/// Frames a patch spans: a still image is repeated to fill them.
const FRAMES: usize = 2;
/// Values of a patch: 3 channels, [`FRAMES`] frames, `PATCH * PATCH` pixels.
pub const PATCH_VALUES: usize = 3 * FRAMES * PATCH * PATCH;
/// `size.shortest_edge` and `size.longest_edge` of the processor config:
/// bounds on the pixel count.
const MIN_PIXELS: usize = 65_536;
const MAX_PIXELS: usize = 16_777_216;

/// An RGB image, 8 bits per channel, rows top to bottom.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    /// Pixels per row.
    pub width: usize,
    /// Rows.
    pub height: usize,
    /// `height * width * 3` bytes, `r, g, b` for each pixel.
    pub rgb: Vec<u8>,
}

impl Image {
    /// Checks the size of `rgb`.
    pub fn new(width: usize, height: usize, rgb: Vec<u8>) -> Result<Self> {
        if width == 0 || height == 0 || rgb.len() != width * height * 3 {
            return Err(Error::Request(format!(
                "{} bytes for a {width}x{height} RGB image",
                rgb.len()
            )));
        }
        Ok(Self { width, height, rgb })
    }
}

/// A video as the frames to show the model: `frames[i]` is frame
/// `indices[i]` of a source played at `fps` frames per second.
#[derive(Clone, Debug, PartialEq)]
pub struct Video {
    /// The frames, all of the same size.
    pub frames: Vec<Image>,
    /// Their frame numbers in the source, for the timestamps.
    pub indices: Vec<usize>,
    /// Frames per second of the source.
    pub fps: f64,
}

/// Frames a video sample aims at per second, and its bounds
/// (`Qwen3VLVideoProcessor`).
const VIDEO_FPS: f64 = 2.0;
const MIN_FRAMES: usize = 4;
const MAX_FRAMES: usize = 768;
/// `size.shortest_edge` and `size.longest_edge` of the video processor.
const VIDEO_MIN_PIXELS: usize = 4096;
const VIDEO_MAX_PIXELS: usize = 25_165_824;

/// The frames the processor keeps of a video of `total` frames at `fps`:
/// two per second, at least 4 and at most 768 (and at most `total`), evenly
/// spread (`sample_frames` of transformers).
pub fn sample_frames(total: usize, fps: f64) -> Vec<usize> {
    if total == 0 {
        return Vec::new();
    }
    let wanted = (total as f64 / fps * VIDEO_FPS) as usize;
    let count = wanted.clamp(MIN_FRAMES, MAX_FRAMES).min(total);
    if count == 1 {
        return vec![0];
    }
    (0..count)
        .map(|i| round_half_even(i as f64 * (total - 1) as f64 / (count - 1) as f64) as usize)
        .collect()
}

/// The time of each pair of frames the patches span: the mean of the
/// times of its first and last frame, the last frame repeated when the count
/// is odd (`_calculate_timestamps` of transformers).
pub fn frame_times(video: &Video) -> Vec<f64> {
    let mut indices = video.indices.clone();
    if let Some(&last) = indices.last()
        && !indices.len().is_multiple_of(FRAMES)
    {
        indices.push(last);
    }
    indices
        .chunks(FRAMES)
        .map(|pair| (pair[0] as f64 / video.fps + pair[FRAMES - 1] as f64 / video.fps) / 2.0)
        .collect()
}

/// An image, or a video, cut into patches.
pub(crate) struct Patches {
    /// `f32[count, PATCH_VALUES]`, each patch `(channel, frame, row,
    /// column)`.
    pub(crate) values: Vec<f32>,
    /// Pairs of frames: 1 for an image.
    pub(crate) frames: usize,
    /// Patches per column and per row.
    pub(crate) grid: (usize, usize),
    /// The `(row, column)` of each patch, in patches.
    pub(crate) positions: Vec<(usize, usize)>,
}

/// Python's `round`: halves go to the even neighbour.
fn round_half_even(x: f64) -> f64 {
    let rounded = x.round();
    if (x - x.trunc()).abs() == 0.5 { 2.0 * (x / 2.0).round() } else { rounded }
}

/// The size the processor resizes a `height x width` image to: multiples
/// of `factor` close to it, with a pixel count in `[MIN_PIXELS,
/// MAX_PIXELS]` (`smart_resize` of transformers).
pub fn smart_resize(height: usize, width: usize, factor: usize) -> Result<(usize, usize)> {
    let (h, w, f) = (height as f64, width as f64, factor as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error::Request(format!("a {width}x{height} image is too elongated")));
    }
    let mut h_bar = (round_half_even(h / f) * f).max(f);
    let mut w_bar = (round_half_even(w / f) * f).max(f);
    if h_bar * w_bar > MAX_PIXELS as f64 {
        let beta = (h * w / MAX_PIXELS as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f).max(f);
        w_bar = ((w / beta / f).floor() * f).max(f);
    } else if h_bar * w_bar < MIN_PIXELS as f64 {
        let beta = (MIN_PIXELS as f64 / (h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// The bicubic kernel of PIL and torchvision's antialiased resize (`a =
/// -0.5`).
fn cubic(x: f64) -> f64 {
    let a = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * a
    } else {
        0.0
    }
}

/// For each of `to` output positions, the first input position and the
/// normalized weights of the inputs it reads, when `from` positions are
/// resampled to `to` with antialiasing.
fn resample_weights(from: usize, to: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = from as f64 / to as f64;
    let stretch = scale.max(1.0);
    let support = 2.0 * stretch;
    (0..to)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let first = ((center - support + 0.5).floor().max(0.0)) as usize;
            let last = ((center + support + 0.5).floor() as usize).min(from);
            let weights: Vec<f64> =
                (first..last).map(|j| cubic((j as f64 - center + 0.5) / stretch)).collect();
            let total: f64 = weights.iter().sum();
            (first, weights.iter().map(|w| w / total).collect())
        })
        .collect()
}

/// `image` resized to `width x height` with an antialiased bicubic filter,
/// as `f32` RGB values in `[0, 255]`: rows, then columns, then channels.
fn resize(image: &Image, width: usize, height: usize) -> Vec<f32> {
    if (width, height) == (image.width, image.height) {
        return image.rgb.iter().map(|&v| f32::from(v)).collect();
    }
    // Horizontal pass, then vertical, each rounded to 8 bits like the
    // `uint8` images the processor resizes.
    let columns = resample_weights(image.width, width);
    let mut wide = vec![0u8; image.height * width * 3];
    for y in 0..image.height {
        for (x, (first, weights)) in columns.iter().enumerate() {
            for c in 0..3 {
                let sum: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(n, w)| w * f64::from(image.rgb[(y * image.width + first + n) * 3 + c]))
                    .sum();
                wide[(y * width + x) * 3 + c] = sum.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    let rows = resample_weights(image.height, height);
    let mut out = vec![0f32; height * width * 3];
    for (y, (first, weights)) in rows.iter().enumerate() {
        for x in 0..width {
            for c in 0..3 {
                let sum: f64 = weights
                    .iter()
                    .enumerate()
                    .map(|(n, w)| w * f64::from(wide[((first + n) * width + x) * 3 + c]))
                    .sum();
                out[(y * width + x) * 3 + c] = sum.round().clamp(0.0, 255.0) as f32;
            }
        }
    }
    out
}

/// Resizes, normalizes and cuts `image` into patches: one pair of frames,
/// both the image.
pub(crate) fn patches(image: &Image) -> Result<Patches> {
    let (height, width) = smart_resize(image.height, image.width, PATCH * MERGE)?;
    let pixels = resize(image, width, height);
    Ok(cut(&[&pixels, &pixels], width, height))
}

/// The size the video processor resizes `frames` frames of `height x
/// width` to (its `smart_resize`, whose pixel bounds count every frame).
fn video_size(frames: usize, height: usize, width: usize) -> Result<(usize, usize)> {
    let f = (PATCH * MERGE) as f64;
    let (mut h, mut w) = (height as f64, width as f64);
    if h < f || w < f {
        let scale = (f / h).max(f / w);
        h = (h * scale).floor();
        w = (w * scale).floor();
    }
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error::Request(format!("a {width}x{height} video is too elongated")));
    }
    let t = frames as f64;
    let mut h_bar = round_half_even(h / f) * f;
    let mut w_bar = round_half_even(w / f) * f;
    let t_bar = round_half_even(t / FRAMES as f64) * FRAMES as f64;
    if t_bar * h_bar * w_bar > VIDEO_MAX_PIXELS as f64 {
        let beta = (t * h * w / VIDEO_MAX_PIXELS as f64).sqrt();
        h_bar = ((h / beta / f).floor() * f).max(f);
        w_bar = ((w / beta / f).floor() * f).max(f);
    } else if t_bar * h_bar * w_bar < VIDEO_MIN_PIXELS as f64 {
        let beta = (VIDEO_MIN_PIXELS as f64 / (t * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() * f;
        w_bar = (w * beta / f).ceil() * f;
    }
    Ok((h_bar as usize, w_bar as usize))
}

/// Resizes, normalizes and cuts the frames of `video` into patches, a pair
/// of frames per temporal step (the last frame repeated if they are odd).
pub(crate) fn video_patches(video: &Video) -> Result<Patches> {
    let first =
        video.frames.first().ok_or_else(|| Error::Request("a video needs frames".into()))?;
    if video.frames.len() < FRAMES
        || video.frames.iter().any(|f| (f.width, f.height) != (first.width, first.height))
    {
        return Err(Error::Request("a video needs two or more frames of one size".into()));
    }
    let (height, width) = video_size(video.frames.len(), first.height, first.width)?;
    let mut frames: Vec<Vec<f32>> =
        video.frames.iter().map(|frame| resize(frame, width, height)).collect();
    if !frames.len().is_multiple_of(FRAMES)
        && let Some(last) = frames.last().cloned()
    {
        frames.push(last);
    }
    let mut all = Patches { values: Vec::new(), frames: 0, grid: (0, 0), positions: Vec::new() };
    for pair in frames.chunks(FRAMES) {
        let part = cut(&[&pair[0], &pair[1]], width, height);
        all.values.extend(part.values);
        all.positions.extend(part.positions);
        all.grid = part.grid;
        all.frames += 1;
    }
    Ok(all)
}

/// Patches of a pair of resized frames (`f32` RGB in `[0, 255]`), in
/// 2x2-block order, normalized.
fn cut(frames: &[&Vec<f32>; FRAMES], width: usize, height: usize) -> Patches {
    let (grid_h, grid_w) = (height / PATCH, width / PATCH);
    let mut values = Vec::with_capacity(grid_h * grid_w * PATCH_VALUES);
    let mut positions = Vec::with_capacity(grid_h * grid_w);
    for block_row in 0..grid_h / MERGE {
        for block_column in 0..grid_w / MERGE {
            for inner_row in 0..MERGE {
                for inner_column in 0..MERGE {
                    let row = block_row * MERGE + inner_row;
                    let column = block_column * MERGE + inner_column;
                    positions.push((row, column));
                    for c in 0..3 {
                        for pixels in frames {
                            for py in 0..PATCH {
                                for px in 0..PATCH {
                                    let (y, x) = (row * PATCH + py, column * PATCH + px);
                                    let v = pixels[(y * width + x) * 3 + c];
                                    // `(v / 255 - mean) / std`, mean and std 0.5.
                                    values.push((v * (1.0 / 255.0) - 0.5) / 0.5);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Patches { values, frames: 1, grid: (grid_h, grid_w), positions }
}

/// The learned position embedding of each patch: the `side x side` table
/// (`f32[side * side, width]`) resampled bilinearly, corners aligned, to the
/// patch grid.
pub(crate) fn position_embeddings(
    table: &[f32],
    side: usize,
    width: usize,
    patches: &Patches,
) -> Vec<f32> {
    let (grid_h, grid_w) = patches.grid;
    // As transformers computes them, in `f32`.
    let taps = |index: usize, size: usize| -> [(usize, f32); 2] {
        let source = index as f32 * (side - 1) as f32 / (size.max(2) - 1) as f32;
        let floor = source.floor();
        let fraction = source - floor;
        let low = (floor as usize).min(side - 1);
        let high = (low + 1).min(side - 1);
        [(low, 1.0 - fraction), (high, fraction)]
    };
    let mut out = Vec::with_capacity(patches.positions.len() * width);
    for &(row, column) in &patches.positions {
        let mut embedding = vec![0f32; width];
        for (r, wr) in taps(row, grid_h) {
            for (c, wc) in taps(column, grid_w) {
                let weight = wr * wc;
                let entry = &table[(r * side + c) * width..(r * side + c + 1) * width];
                for (e, &t) in embedding.iter_mut().zip(entry) {
                    *e += weight * t;
                }
            }
        }
        out.extend(embedding);
    }
    out
}

/// The three M-RoPE positions (time, row, column) of an image's tokens that
/// start at position `start`, in token order, and the position the text
/// after the image starts at.
pub(crate) fn token_positions(start: usize, grid: (usize, usize)) -> (Vec<[usize; 3]>, usize) {
    let (rows, columns) = (grid.0 / MERGE, grid.1 / MERGE);
    let positions =
        (0..rows).flat_map(|r| (0..columns).map(move |c| [start, start + r, start + c])).collect();
    (positions, start + rows.max(columns))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_matches_transformers() {
        // Values from `transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`
        // with factor 32, min_pixels 65536 and max_pixels 16777216.
        assert_eq!(smart_resize(448, 320, 32).unwrap(), (448, 320));
        assert_eq!(smart_resize(500, 375, 32).unwrap(), (512, 384));
        assert_eq!(smart_resize(100, 100, 32).unwrap(), (256, 256));
        assert_eq!(smart_resize(48, 80, 32).unwrap(), (224, 352));
        // 13.5 rounds to the even 14.
        assert_eq!(smart_resize(432, 432, 32).unwrap(), (448, 448));
        assert_eq!(smart_resize(1080, 1920, 32).unwrap(), (1088, 1920));
    }

    #[test]
    fn same_size_resize_is_exact() {
        let image = Image::new(2, 1, vec![1, 2, 3, 250, 251, 252]).unwrap();
        assert_eq!(resize(&image, 2, 1), vec![1.0, 2.0, 3.0, 250.0, 251.0, 252.0]);
    }

    #[test]
    fn patches_come_in_merge_blocks() {
        let (w, h) = (256usize, 256usize);
        let rgb: Vec<u8> = (0..w * h * 3).map(|i| (i % 251) as u8).collect();
        let patches = patches(&Image::new(w, h, rgb).unwrap()).unwrap();
        assert_eq!(patches.grid, (16, 16));
        assert_eq!(&patches.positions[..6], &[(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3)]);
        assert_eq!(patches.values.len(), 256 * PATCH_VALUES);
        // Patch 2 is the block's second row: pixel (16, 0), red channel.
        let pixel = (((16 * w) * 3) % 251) as f32;
        assert_eq!(patches.values[2 * PATCH_VALUES], (pixel * (1.0 / 255.0) - 0.5) / 0.5);
    }

    #[test]
    fn frames_are_sampled_like_transformers() {
        // `np.linspace(0, total - 1, n).round()`, n = total / fps * 2 within
        // [4, 768].
        assert_eq!(sample_frames(30, 30.0), vec![0, 10, 19, 29]);
        assert_eq!(
            sample_frames(300, 30.0),
            vec![
                0, 16, 31, 47, 63, 79, 94, 110, 126, 142, 157, 173, 189, 205, 220, 236, 252, 268,
                283, 299
            ]
        );
        assert_eq!(sample_frames(13, 4.0), vec![0, 2, 5, 7, 10, 12]);
        assert_eq!(sample_frames(3, 30.0), vec![0, 1, 2]);
    }

    #[test]
    fn pairs_of_frames_get_their_mean_time() {
        let frame = Image::new(1, 1, vec![0, 0, 0]).unwrap();
        let video = Video { frames: vec![frame; 3], indices: vec![0, 2, 4], fps: 4.0 };
        assert_eq!(frame_times(&video), vec![0.25, 1.0]);
    }

    #[test]
    fn positions_follow_the_merged_grid() {
        let (positions, next) = token_positions(5, (4, 6));
        assert_eq!(positions.len(), 6);
        assert_eq!(positions[0], [5, 5, 5]);
        assert_eq!(positions[4], [5, 6, 6]);
        assert_eq!(next, 8);
    }
}
