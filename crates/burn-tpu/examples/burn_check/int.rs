//! Cases of `src/lower/int.rs`.

use burn_backend::{Backend, BoolStore, TensorData};

use crate::{boolean, int};

case_list!(
    bitwise_binary,
    bitwise_scalar,
    bitwise_not,
    shifts,
    shift_scalars,
    shifts_unsigned,
    narrow_ints,
);

/// `i8` and `i16` tensors: their sums and products stay in range, so that
/// every backend gives the same values.
fn narrow_ints<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let small: Vec<i8> = (0..231).map(|i: i32| ((i * 37 + 11) % 21 - 10) as i8).collect();
    let other: Vec<i8> = (0..231).map(|i: i32| ((i * 53 + 5) % 21 - 10) as i8).collect();
    let wide: Vec<i16> = (0..231).map(|i: i32| ((i * 37 + 11) % 601 - 300) as i16).collect();
    let wider: Vec<i16> = (0..231).map(|i: i32| ((i * 53 + 5) % 601 - 300) as i16).collect();
    let x = B::int_from_data(TensorData::new(small, [33, 7]), d);
    let y = B::int_from_data(TensorData::new(other, [33, 7]), d);
    let p = B::int_from_data(TensorData::new(wide, [33, 7]), d);
    let q = B::int_from_data(TensorData::new(wider, [33, 7]), d);
    vec![
        int::<B>(B::int_add(x.clone(), y.clone())),
        int::<B>(B::int_mul(x.clone(), y.clone())),
        int::<B>(B::int_sum_dim(x.clone(), 1)),
        int::<B>(B::int_max_dim(x.clone(), 0)),
        boolean::<B>(B::int_lower(x, y, BoolStore::Native)),
        int::<B>(B::int_add(p.clone(), q.clone())),
        int::<B>(B::int_sum_dim(p, 1)),
        int::<B>(B::int_min_dim(q, 0)),
    ]
}

/// `[5, 7]` integers over the whole `i32` range.
fn ints(seed: i32) -> TensorData {
    let values: Vec<i32> =
        (0..35).map(|i: i32| i.wrapping_mul(1_103_515_245).wrapping_add(seed)).collect();
    TensorData::new(values, [5, 7])
}

/// Shift amounts of both signs, from -3 to 36: beyond the width of 32-bit values.
fn amounts() -> TensorData {
    let values: Vec<i32> = (0..35).map(|i: i32| i * 7 % 40 - 3).collect();
    TensorData::new(values, [5, 7])
}

fn bitwise_binary<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = B::int_from_data(ints(1), d);
    let b = B::int_from_data(ints(2), d);
    vec![
        int::<B>(B::bitwise_and(a.clone(), b.clone())),
        int::<B>(B::bitwise_or(a.clone(), b.clone())),
        int::<B>(B::bitwise_xor(a, b)),
    ]
}

fn bitwise_scalar<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_from_data(ints(3), d);
    vec![
        int::<B>(B::bitwise_and_scalar(x.clone(), 0x0f0f.into())),
        int::<B>(B::bitwise_or_scalar(x.clone(), 0x50.into())),
        int::<B>(B::bitwise_xor_scalar(x, (-7).into())),
    ]
}

fn bitwise_not<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    vec![int::<B>(B::bitwise_not(B::int_from_data(ints(4), d)))]
}

fn shifts<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_from_data(ints(5), d);
    let n = B::int_from_data(amounts(), d);
    vec![
        int::<B>(B::bitwise_left_shift(x.clone(), n.clone())),
        int::<B>(B::bitwise_right_shift(x, n)),
    ]
}

fn shift_scalars<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let x = B::int_from_data(ints(6), d);
    vec![
        int::<B>(B::bitwise_left_shift_scalar(x.clone(), 3.into())),
        int::<B>(B::bitwise_right_shift_scalar(x.clone(), 33.into())),
        int::<B>(B::bitwise_right_shift_scalar(x, (-1).into())),
    ]
}

/// Right shifts of `u32` values are logical: the top bit comes down as zero.
fn shifts_unsigned<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let values: Vec<u32> = (0..35u32).map(|i| i.wrapping_mul(2_654_435_761)).collect();
    let x = B::int_from_data(TensorData::new(values, [5, 7]), d);
    let amounts: Vec<u32> = (0..35u32).map(|i| (i * 7 % 40).wrapping_sub(3)).collect();
    let n = B::int_from_data(TensorData::new(amounts, [5, 7]), d);
    vec![
        int::<B>(B::bitwise_right_shift_scalar(x.clone(), 5.into())),
        int::<B>(B::bitwise_right_shift(x, n)),
    ]
}
