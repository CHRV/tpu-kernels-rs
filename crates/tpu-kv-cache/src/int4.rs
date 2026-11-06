//! Symmetric per-token, per-128-channel KV compression. This is independent
//! of checkpoint weight quantization. Words and scale bits use little endian.
use tpu_types::{Bf16, DType};

use crate::{KvLayout, Result, bad};

/// Channels sharing one float32 scale in the int4 KV format.
pub const INT4_GROUP: usize = 128;

pub(crate) fn encode(layout: KvLayout, bytes: &[u8]) -> Result<Vec<u8>> {
    let width = layout.width();
    let elem = layout.dtype().size_in_bytes();
    if bytes.len() != width * elem {
        return Err(bad("invalid uncompressed KV row size"));
    }
    let values: Vec<f32> = bytes
        .chunks_exact(elem)
        .map(|b| match layout.dtype() {
            DType::BF16 => Bf16(u16::from_le_bytes([b[0], b[1]])).to_f32(),
            DType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            _ => unreachable!("KvLayout validates source dtype"),
        })
        .collect();
    if values.iter().any(|v| !v.is_finite()) {
        return Err(bad("int4 KV cannot encode non-finite values"));
    }
    let mut words = vec![0u32; layout.stored_row_bytes() / 4];
    for (g, group) in values.chunks_exact(INT4_GROUP).enumerate() {
        let maximum = group.iter().fold(0f32, |m, x| m.max(x.abs()));
        let scale = (maximum / 7.).max(f32::MIN_POSITIVE);
        words[width / 8 + g] = scale.to_bits();
        for (j, value) in group.iter().enumerate() {
            let i = g * INT4_GROUP + j;
            let q = (value / scale).round().clamp(-7., 7.) as i32;
            words[i / 8] |= ((q & 15) as u32) << ((i % 8) * 4);
        }
    }
    Ok(words.iter().flat_map(|w| w.to_le_bytes()).collect())
}

/// Decodes a stored int4 row to float32, for reference comparisons and inspection.
pub fn decode_int4_row(layout: KvLayout, bytes: &[u8]) -> Result<Vec<f32>> {
    if !layout.is_int4() || bytes.len() != layout.stored_row_bytes() {
        return Err(bad("invalid int4 KV row layout or byte count"));
    }
    let words: Vec<u32> =
        bytes.chunks_exact(4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    Ok((0..layout.width())
        .map(|i| {
            let q = ((words[i / 8] >> ((i % 8) * 4)) & 15) as i32;
            let q = (q << 28) >> 28;
            q as f32 * f32::from_bits(words[layout.width() / 8 + i / INT4_GROUP])
        })
        .collect())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use tpu_types::{HostArray, TensorSpec};

    #[test]
    fn signed_nibbles_scales_and_bounded_error_across_groups() {
        let layout = KvLayout::new(16, 512, 3, DType::F32).unwrap().with_int4().unwrap();
        let values: Vec<_> = (0..512)
            .map(|i| {
                let scale = 0.25 * (i / 128 + 1) as f32;
                (((i * 17) % 31) as f32 - 15.) * scale
            })
            .collect();
        let a = HostArray::f32([1, 512], &values).unwrap();
        let packed = encode(layout, a.bytes()).unwrap();
        let decoded = decode_int4_row(layout, &packed).unwrap();
        for (i, (&x, &y)) in values.iter().zip(&decoded).enumerate() {
            let maximum =
                values[i / 128 * 128..(i / 128 + 1) * 128].iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!((x - y).abs() <= maximum / 14. + 1e-5);
            assert!(x == 0. || y == 0. || x.signum() == y.signum());
        }
        assert_eq!(packed.len(), 272);
        assert_eq!(layout.page_bytes(), 9216);
        assert_eq!(layout.storage_spec(3), TensorSpec::new(DType::S32, vec![3, 1152]));
    }
    #[test]
    fn zero_bf16_rows_and_non_finite_input() {
        let layout = KvLayout::new(16, 128, 1, DType::BF16).unwrap().with_int4().unwrap();
        let a = HostArray::bf16([1, 128], &[0.; 128]).unwrap();
        let packed = encode(layout, a.bytes()).unwrap();
        assert_eq!(decode_int4_row(layout, &packed).unwrap(), vec![0.; 128]);
        let a = HostArray::bf16([1, 128], &[f32::NAN; 128]).unwrap();
        assert!(encode(layout, a.bytes()).is_err());
        assert!(decode_int4_row(layout, &packed[..packed.len() - 1]).is_err());
    }
}
