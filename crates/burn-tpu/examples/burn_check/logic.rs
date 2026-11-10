//! Cases of `src/lower/bool.rs`.

#[allow(unused_imports)]
use burn_backend::{Backend, BoolStore, TensorData};

#[allow(unused_imports)]
use crate::{boolean, case_list, float, int, matrix};

case_list!(bool_logic, bool_identity_and_cast);

/// A boolean `[3, 5]` tensor, true where the first matrix is below the second.
fn below<B: Backend>(seed: u32, d: &B::Device) -> B::BoolTensorPrimitive {
    let x = B::float_from_data(matrix(3, 5, seed), d);
    let y = B::float_from_data(matrix(3, 5, seed + 1), d);
    B::float_lower(x, y, BoolStore::Native)
}

fn bool_logic<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = below::<B>(24, d);
    let b = below::<B>(26, d);
    vec![
        boolean::<B>(B::bool_not(a.clone())),
        boolean::<B>(B::bool_and(a.clone(), b.clone())),
        boolean::<B>(B::bool_or(a.clone(), b.clone())),
        boolean::<B>(B::bool_xor(a, b)),
    ]
}

/// Booleans that go through an integer conversion and back (`bool_into_int`
/// is a cast, not a logic operation), then the logic.
fn bool_identity_and_cast<B: Backend>(d: &B::Device) -> Vec<TensorData> {
    let a = below::<B>(28, d);
    let b = below::<B>(30, d);
    let both = B::bool_and(B::bool_not(a.clone()), b.clone());
    vec![boolean::<B>(both), int::<B>(B::bool_into_int(a, burn_backend::IntDType::I32))]
}
