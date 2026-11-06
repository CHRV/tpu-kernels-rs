//! Bounded HBM weight cache over the memory-mapped checkpoint. Only selected
//! experts are unpacked/repacked; the whole MoE or N-gram table is never loaded.
use std::collections::HashMap;
use std::rc::Rc;

use tpu_runtime::{DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

use crate::{Checkpoint, Error, Result};

struct Entry {
    arrays: Vec<Rc<DeviceArray>>,
    bytes: usize,
    used: u64,
}
pub(crate) struct WeightCache {
    runtime: Runtime,
    entries: HashMap<String, Entry>,
    bytes: usize,
    budget: usize,
    clock: u64,
}
impl WeightCache {
    pub(crate) fn new(runtime: &Runtime, budget: usize) -> Self {
        Self { runtime: runtime.clone(), entries: HashMap::new(), bytes: 0, budget, clock: 0 }
    }
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
    fn get(
        &mut self,
        key: String,
        bytes: usize,
        load: impl FnOnce(&Runtime) -> Result<Vec<DeviceArray>>,
    ) -> Result<Vec<Rc<DeviceArray>>> {
        self.clock = self
            .clock
            .checked_add(1)
            .ok_or_else(|| Error::Request("weight LRU clock overflow".into()))?;
        if let Some(e) = self.entries.get_mut(&key) {
            e.used = self.clock;
            return Ok(e.arrays.clone());
        }
        if bytes > self.budget {
            return Err(Error::Request(format!(
                "{key}: {bytes} weight bytes exceed cache budget {}",
                self.budget
            )));
        }
        while self.bytes > self.budget - bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| e.arrays.iter().all(|a| Rc::strong_count(a) == 1))
                .min_by_key(|(key, e)| (e.used, *key))
                .map(|(k, _)| k.clone())
                .ok_or_else(|| {
                    Error::Request("live weight operands exceed HBM cache budget".into())
                })?;
            if let Some(e) = self.entries.remove(&victim) {
                self.bytes -= e.bytes;
            }
        }
        let arrays: Vec<_> = load(&self.runtime)?.into_iter().map(Rc::new).collect();
        let actual: usize = arrays.iter().map(|a| a.spec().size_in_bytes().unwrap_or(0)).sum();
        if actual != bytes {
            return Err(Error::Checkpoint("weight cache allocation/spec mismatch".into()));
        }
        self.bytes += bytes;
        self.entries.insert(key, Entry { arrays: arrays.clone(), bytes, used: self.clock });
        Ok(arrays)
    }
    pub(crate) fn dense(
        &mut self,
        p: &Checkpoint,
        name: &str,
        input: usize,
        output: usize,
    ) -> Result<Rc<DeviceArray>> {
        let key = format!("dense:{name}:{input}:{output}");
        let bytes = input
            .checked_mul(output)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| Error::Request("weight dimensions overflow".into()))?;
        let mut arrays = self.get(key, bytes, |r| {
            let a = p.read(name)?;
            if a.spec().dtype != DType::BF16 || a.spec().dims.len() != 2 {
                return Err(Error::Checkpoint(format!("{name}: expected bf16 matrix")));
            }
            let (rows, cols) = (a.spec().dims[0] as usize, a.spec().dims[1] as usize);
            if rows > output || cols > input {
                return Err(Error::Checkpoint(format!("{name}: invalid padded dimensions")));
            }
            let a = if rows == output && cols == input {
                a
            } else {
                let mut data = vec![0; bytes];
                for row in 0..rows {
                    data[row * input * 2..row * input * 2 + cols * 2]
                        .copy_from_slice(&a.bytes()[row * cols * 2..(row + 1) * cols * 2]);
                }
                HostArray::from_bytes(
                    TensorSpec::new(DType::BF16, vec![output as i64, input as i64]),
                    data,
                )
                .map_err(array)?
            };
            Ok(vec![r.upload(&a)?])
        })?;
        arrays.pop().ok_or_else(|| Error::Checkpoint("missing dense weight".into()))
    }
    pub(crate) fn vector(
        &mut self,
        p: &Checkpoint,
        name: &str,
        width: usize,
        offset: f32,
    ) -> Result<Rc<DeviceArray>> {
        let key = format!("vector:{name}:{width}:{}", offset.to_bits());
        let mut arrays = self.get(key, width * 4, |r| {
            let a = p.read(name)?;
            if a.spec().dims.len() != 1 || a.spec().dims[0] as usize > width {
                return Err(Error::Checkpoint(format!("{name}: invalid parameter vector")));
            }
            let values = a.to_f32().map_err(array)?;
            let mut out = vec![0.; width];
            for (v, x) in out.iter_mut().zip(values) {
                *v = x + offset;
            }
            Ok(vec![r.upload(&HostArray::f32([1, width as i64], &out).map_err(array)?)?])
        })?;
        arrays.pop().ok_or_else(|| Error::Checkpoint("missing parameter vector".into()))
    }
    pub(crate) fn taps(
        &mut self,
        p: &Checkpoint,
        name: &str,
        width: usize,
        taps: usize,
    ) -> Result<Rc<DeviceArray>> {
        let key = format!("taps:{name}:{width}:{taps}");
        let mut arrays = self.get(key, 16 * width * 4, |r| {
            let a = p.read_shaped(name, &[width as i64, 1, taps as i64])?;
            let x = a.to_f32().map_err(array)?;
            let mut out = vec![0.; 16 * width];
            if taps > 16 {
                return Err(Error::Config("convolution exceeds staging rows".into()));
            }
            for j in 0..taps {
                for i in 0..width {
                    out[j * width + i] = x[i * taps + j];
                }
            }
            Ok(vec![r.upload(&HostArray::f32([16, width as i64], &out).map_err(array)?)?])
        })?;
        arrays.pop().ok_or_else(|| Error::Checkpoint("missing convolution taps".into()))
    }
    #[allow(clippy::too_many_arguments)] // Keep checkpoint and TPU padding dimensions distinct.
    pub(crate) fn quant(
        &mut self,
        p: &Checkpoint,
        prefix: &str,
        real_k: usize,
        real_n: usize,
        k: usize,
        n: usize,
        group: usize,
    ) -> Result<(Rc<DeviceArray>, Rc<DeviceArray>)> {
        let key = format!("int4:{prefix}:{k}:{n}:{group}");
        let bytes = k / 8 * n * 4 + k / group * n * 4;
        let arrays = self.get(key, bytes, |r| {
            let words = p
                .read_shaped(&format!("{prefix}.qweight"), &[(real_k / 8) as i64, real_n as i64])?
                .to_s32()
                .map_err(array)?;
            let z = p
                .read_shaped(
                    &format!("{prefix}.qzeros"),
                    &[(real_k / group) as i64, (real_n / 8) as i64],
                )?
                .to_s32()
                .map_err(array)?;
            if z.iter().any(|&w| (0..8).any(|j| (w >> (j * 4)) & 15 != 7)) {
                return Err(Error::Checkpoint(format!("{prefix}: non-symmetric GPTQ zeros")));
            }
            if p.has(&format!("{prefix}.g_idx"))? {
                let idx = p.read(&format!("{prefix}.g_idx"))?.to_s32().map_err(array)?;
                if idx.len() != real_k
                    || idx.iter().enumerate().any(|(i, &g)| g as usize != i / group)
                {
                    return Err(Error::Checkpoint("activation-order GPTQ is not supported".into()));
                }
            }
            let scales = p
                .read_shaped(
                    &format!("{prefix}.scales"),
                    &[(real_k / group) as i64, real_n as i64],
                )?
                .to_f32()
                .map_err(array)?;
            let mut q = vec![0i8; k * n];
            for i in 0..real_k {
                for o in 0..real_n {
                    q[i * n + o] = ((words[(i / 8) * real_n + o] >> ((i % 8) * 4)) & 15) as i8 - 8;
                }
            }
            let packed = tpu_transformer_kernels::pack_int4(&q, k, n);
            let mut s = vec![0.; k / group * n];
            for g in 0..real_k / group {
                s[g * n..g * n + real_n].copy_from_slice(&scales[g * real_n..(g + 1) * real_n]);
            }
            Ok(vec![
                r.upload(&HostArray::s32([(k / 8) as i64, n as i64], &packed).map_err(array)?)?,
                r.upload(&HostArray::f32([(k / group) as i64, n as i64], &s).map_err(array)?)?,
            ])
        })?;
        if arrays.len() != 2 {
            return Err(Error::Checkpoint("missing quantized weight arrays".into()));
        }
        Ok((arrays[0].clone(), arrays[1].clone()))
    }
}
pub(crate) fn array(e: impl std::fmt::Display) -> Error {
    Error::Checkpoint(e.to_string())
}
