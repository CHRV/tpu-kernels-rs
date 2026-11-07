//! Emit or run one-tile elementwise and matmul kernels.
use std::error::Error;
use tpu_dsl::kernel;
use tpu_types::HostArray;

#[kernel]
fn square(x: Input<16, 128>, out: Output<16, 128>) {
    let value = load(x);
    store(out, value * value);
}

#[kernel]
fn matmul(a: Input<128, 128>, b: Input<128, 128>, out: Output<128, 128>) {
    store(out, dot(load(a), load(b)));
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let matrix = args.iter().any(|a| a == "matmul");
    let kernel = if matrix { matmul()? } else { square()? };
    if args.iter().any(|a| a == "--emit-mosaic") {
        print!("{}", tpu_runtime::lower(&kernel, Default::default())?.mosaic);
        return Ok(());
    }
    let shape = if matrix { [128, 128] } else { [16, 128] };
    let count = (shape[0] * shape[1]) as usize;
    let values: Vec<f32> = (0..count).map(|i| ((i * 7 + 3) % 5) as f32 - 2.0).collect();
    let mut inputs = vec![HostArray::f32(shape, &values)?];
    let expected = if matrix {
        let rhs: Vec<f32> = (0..count).map(|i| ((i * 3 + 1) % 5) as f32 - 2.0).collect();
        inputs.push(HostArray::f32(shape, &rhs)?);
        let mut result = vec![0.0; count];
        for row in 0..128 {
            for k in 0..128 {
                for col in 0..128 {
                    result[row * 128 + col] += values[row * 128 + k] * rhs[k * 128 + col];
                }
            }
        }
        result
    } else {
        values.iter().map(|x| x * x).collect()
    };
    let runtime = tpu_runtime::Runtime::from_env()?;
    let result = runtime.compile(&kernel)?.run(&inputs)?;
    let actual = result[0].to_f32()?;
    if actual.len() != expected.len()
        || actual.iter().zip(&expected).any(|(x, y)| !x.is_finite() || (x - y).abs() > 0.01)
    {
        return Err("unexpected TPU output".into());
    }
    println!("{}: correct", kernel.name());
    Ok(())
}
