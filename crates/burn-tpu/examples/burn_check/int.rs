//! Cases of `src/lower/int.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(bitwise_binary, bitwise_scalar, bitwise_not, shifts, shift_scalars, shifts_unsigned,);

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
