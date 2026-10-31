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

/// An image cut into patches.
pub(crate) struct Patches {
    /// `f32[count, PATCH_VALUES]`, each patch `(channel, frame, row,
    /// column)`.
    pub(crate) values: Vec<f32>,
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

/// Resizes, normalizes and cuts `image` into patches.
pub(crate) fn patches(image: &Image) -> Result<Patches> {
    let (height, width) = smart_resize(image.height, image.width, PATCH * MERGE)?;
    let pixels = resize(image, width, height);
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
                        for _frame in 0..FRAMES {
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
    Ok(Patches { values, grid: (grid_h, grid_w), positions })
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
    fn positions_follow_the_merged_grid() {
        let (positions, next) = token_positions(5, (4, 6));
        assert_eq!(positions.len(), 6);
        assert_eq!(positions[0], [5, 5, 5]);
        assert_eq!(positions[4], [5, 6, 6]);
        assert_eq!(next, 8);
    }
}
