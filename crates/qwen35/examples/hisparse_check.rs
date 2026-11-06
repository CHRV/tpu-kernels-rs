//! Native-Rust verification of RAM-backed KV placement, without model weights.
//! `hisparse_check [--f32] [--json FILE]` or `hisparse_check --emit-mosaic`.
use std::error::Error;
use std::time::Instant;

use qwen35::hisparse::{HierarchicalKvCache, KvLayout, KvScope, KvToken, TpuKvStore};
use tpu_runtime::Runtime;
use tpu_types::{DType, HostArray};

type Failure = Box<dyn Error>;

fn main() -> Result<(), Failure> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let dtype = if args.iter().any(|a| a == "--f32") { DType::F32 } else { DType::BF16 };
    let layout = KvLayout::new(128, 512, 4, dtype)?;
    if args.iter().any(|a| a == "--emit-mosaic") {
        let kernel = qwen35::kernels::kv_scatter(128, 512, 4, 2, dtype)?;
        print!("{}", tpu_runtime::lower(&kernel, Default::default())?.mosaic);
        return Ok(());
    }
    let runtime = Runtime::from_env()?;
    let started = Instant::now();
    let store = TpuKvStore::new(&runtime, layout)?;
    let mut cache = HierarchicalKvCache::new(store);
    let setup_ms = started.elapsed().as_secs_f64() * 1000.;
    let scope = KvScope { request: 7, layer: 3 };
    let mut host = Vec::new();
    for page in 0..64 {
        // Distinct keys/values and rows catch scatter offsets, stale mappings,
        // eviction, and accidental mixing of K and V.
        let values: Vec<f32> = (0..128 * 512).map(|i| (page * 8 + i % 8) as f32).collect();
        let array = |values: &[f32]| {
            if dtype == DType::BF16 {
                HostArray::bf16([128, 512], values)
            } else {
                HostArray::f32([128, 512], values)
            }
        };
        let keys = array(&values)?;
        let values = array(&values.iter().map(|x| -x - 1.).collect::<Vec<_>>())?;
        cache.write_page(scope, page, &keys, &values, 128)?;
        host.push((keys, values));
    }
    let workloads: Vec<(&str, Vec<usize>)> = vec![
        ("cold", vec![0, 129, 0]),
        ("warm", vec![129, 0]),
        ("mixed", vec![256, 385, 1]),
        ("evict", vec![512, 641, 256]),
        ("refetch", vec![0, 129, 641]),
        ("repeat", vec![0, 129, 641]),
        ("full-cold", vec![2048, 2176, 2304, 2432]),
        ("warm-full", vec![2433, 2305, 2177, 2049]),
    ];
    let mut results = Vec::new();
    for (name, positions) in workloads {
        let selected: Vec<_> =
            positions.iter().map(|&position| KvToken { scope, position }).collect();
        let started = Instant::now();
        let resolved = cache.resolve(&selected)?;
        let resolve_ms = started.elapsed().as_secs_f64() * 1000.;
        let (keys, values) = resolved.store.buffers()?;
        let keys = keys.to_host()?;
        let values = values.to_host()?;
        let row_bytes = 512 * dtype.size_in_bytes();
        for (&position, &row) in positions.iter().zip(&resolved.physical_rows) {
            let p = position / 128;
            let from = (position % 128) * row_bytes;
            let to = row as usize * row_bytes;
            if keys.bytes()[to..to + row_bytes] != host[p].0.bytes()[from..from + row_bytes]
                || values.bytes()[to..to + row_bytes] != host[p].1.bytes()[from..from + row_bytes]
            {
                return Err(format!("{name}: incorrect KV at logical token {position}").into());
            }
        }
        if matches!(name, "warm" | "repeat" | "warm-full") && resolved.step.kv_upload_bytes != 0 {
            return Err("a resident hit uploaded KV".into());
        }
        println!(
            "{name}: {} hits, {} misses, {} evictions, {} KV bytes, {resolve_ms:.3} ms; exact bytes",
            resolved.step.hits,
            resolved.step.misses,
            resolved.step.evictions,
            resolved.step.kv_upload_bytes
        );
        results.push(serde_json::json!({"case":name,"hits":resolved.step.hits,"misses":resolved.step.misses,"evictions":resolved.step.evictions,"kv_upload_bytes":resolved.step.kv_upload_bytes,"resolve_ms":resolve_ms}));
    }
    // New decode KV mirrors invalidate the resident page rather than silently
    // returning the old device bytes.
    let old = &host[0];
    cache.write_page(scope, 0, &old.1, &old.0, 1)?;
    let resolved = cache.resolve(&[KvToken { scope, position: 0 }])?;
    let row = resolved.physical_rows[0] as usize;
    let (keys, values) = resolved.store.buffers()?;
    let keys = keys.to_host()?;
    let values = values.to_host()?;
    let bytes = 512 * dtype.size_in_bytes();
    assert_eq!(&keys.bytes()[row * bytes..(row + 1) * bytes], &old.1.bytes()[..bytes]);
    assert_eq!(&values.bytes()[row * bytes..(row + 1) * bytes], &old.0.bytes()[..bytes]);
    assert!(cache.resolve(&[KvToken { scope, position: 1 }]).is_err());
    cache.remove_request(7);
    assert_eq!(cache.host_bytes(), 0);
    assert!(cache.resolve(&[KvToken { scope, position: 0 }]).is_err());
    let report = serde_json::json!({"dtype":dtype.to_string(),"page_rows":128,"width":512,"hot_pages":4,"host_pages":64,"hot_kv_bytes":layout.device_bytes(),"host_kv_bytes_before_release":64*layout.page_bytes(),"setup_ms":setup_ms,"cases":results,"correct":true,"notes":"synthetic KV placement; resolve_ms includes first-use scatter compilation, upload and execution; verification readback excluded; not model decode throughput"});
    if let Some(i) = args.iter().position(|a| a == "--json") {
        std::fs::write(
            args.get(i + 1).ok_or("--json needs a path")?,
            serde_json::to_string_pretty(&report)?,
        )?;
    }
    println!(
        "HiSparse-style KV placement: all checks passed ({dtype}); bounded pool {} bytes",
        layout.device_bytes()
    );
    Ok(())
}
