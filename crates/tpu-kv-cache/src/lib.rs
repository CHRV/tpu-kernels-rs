//! HiSparse-style KV placement, independent of model crates and token selection.
//!
//! The authoritative history lives in RAM. A bounded accelerator pool caches
//! pages, resolving a whole step's selection before replacing any unselected
//! page. No token selection or QSA model implementation is supplied here.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use tpu_runtime::{Arg, CompiledKernel, DeviceArray, Runtime};
use tpu_types::{DType, HostArray, TensorSpec};

mod int4;
mod kernels;
pub use int4::{INT4_GROUP, decode_int4_row};
/// Miss-scatter kernel for the TPU placement backend.
pub use kernels::kv_scatter;

/// Invalid cache input or backend failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// Invalid request, selection or layout.
    #[error("{0}")]
    Request(String),
    /// Invalid host array.
    #[error("host array: {0}")]
    Array(String),
    /// Kernel construction failure.
    #[error(transparent)]
    Kernel(#[from] tpu_kernel::KernelError),
    /// TPU compilation or execution failure.
    #[error(transparent)]
    Runtime(#[from] tpu_runtime::Error),
}
/// Result of cache placement operations.
pub type Result<T> = std::result::Result<T, Error>;

/// Cache identity. Use a new request ID on request reuse, or call
/// [`HierarchicalKvCache::remove_request`] before admitting the next request.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct KvScope {
    /// Unique live request identity.
    pub request: u64,
    /// Attention-layer identity within the request.
    pub layer: u32,
}

/// Logical token selected by an indexer. Selections may span requests and
/// layers of the same KV layout, and may contain duplicates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvToken {
    /// Request and attention layer.
    pub scope: KvScope,
    /// Absolute position in the original sequence, before hot-pool remapping.
    pub position: usize,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct PageId {
    scope: KvScope,
    index: usize,
}

/// One pool supports one dtype and KV width. Separate pools handle different
/// layouts. Pages are transfer units; a selector may still select single tokens.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct KvLayout {
    page_rows: usize,
    width: usize,
    hot_pages: usize,
    dtype: DType,
    int4: bool,
}

impl KvLayout {
    /// Validates page layout and bounded device-pool size.
    pub fn new(page_rows: usize, width: usize, hot_pages: usize, dtype: DType) -> Result<Self> {
        if page_rows == 0
            || !page_rows.is_multiple_of(16)
            || width == 0
            || !width.is_multiple_of(128)
            || hot_pages == 0
            || !matches!(dtype, DType::BF16 | DType::F32)
        {
            return Err(bad(
                "KV pages need 16k rows, 128k columns, positive capacity and bf16/f32",
            ));
        }
        let layout = Self { page_rows, width, hot_pages, dtype, int4: false };
        let rows = page_rows.checked_mul(hot_pages).ok_or_else(|| bad("KV row count overflow"))?;
        let total_bytes = page_rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_mul(hot_pages));
        if rows > i32::MAX as usize
            || width > i32::MAX as usize
            || total_bytes.is_none_or(|n| n > isize::MAX as usize)
        {
            return Err(bad("KV pool exceeds index or byte limits"));
        }
        Ok(layout)
    }

    /// Enables lossy symmetric int4 KV with a float32 scale per token and
    /// 128 channels. The input dtype stays bf16/f32; weights are unaffected.
    pub fn with_int4(mut self) -> Result<Self> {
        self.int4 = true;
        if self.int4_page_words() > i32::MAX as usize {
            return Err(bad("int4 KV page exceeds scalar gather index range"));
        }
        self.storage_spec(self.hot_pages)
            .size_in_bytes()
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| bad("int4 KV storage overflow"))?;
        Ok(self)
    }
    /// Whether RAM pages and HBM payloads contain packed int4 values.
    pub fn is_int4(self) -> bool {
        self.int4
    }
    /// Bytes per stored token, excluding end-of-page alignment padding.
    pub fn stored_row_bytes(self) -> usize {
        if self.int4 {
            (self.width / 8 + self.width / INT4_GROUP) * 4
        } else {
            self.width * self.dtype.size_in_bytes()
        }
    }
    /// Number of s32 words per encoded int4 page, including TPU alignment.
    pub fn int4_page_words(self) -> usize {
        (self.page_rows * (self.width / 8 + self.width / INT4_GROUP)).next_multiple_of(128)
    }
    /// Physical payload type and shape for a number of pages.
    pub fn storage_spec(self, pages: usize) -> TensorSpec {
        if self.int4 {
            TensorSpec::new(DType::S32, vec![pages as i64, self.int4_page_words() as i64])
        } else {
            self.spec(pages)
        }
    }

    /// Tokens transferred per page.
    pub fn page_rows(self) -> usize {
        self.page_rows
    }
    /// Elements per key or value token.
    pub fn width(self) -> usize {
        self.width
    }
    /// Maximum number of resident pages.
    pub fn hot_pages(self) -> usize {
        self.hot_pages
    }
    /// Logical input element type. Int4 storage itself uses packed s32 words.
    pub fn dtype(self) -> DType {
        self.dtype
    }
    /// Bytes of K plus V for one complete transfer page.
    pub fn page_bytes(self) -> usize {
        if self.int4 {
            self.int4_page_words() * 4 * 2
        } else {
            self.page_rows * self.width * self.dtype.size_in_bytes() * 2
        }
    }
    /// Persistent bytes allocated for the K and V pool.
    pub fn device_bytes(self) -> usize {
        self.page_bytes() * self.hot_pages
    }
    fn spec(self, pages: usize) -> TensorSpec {
        TensorSpec::new(self.dtype, vec![(pages * self.page_rows) as i64, self.width as i64])
    }

    /// The page holding `token`, and the token's row in it.
    fn locate(self, token: &KvToken) -> (PageId, usize) {
        let index = token.position / self.page_rows;
        (PageId { scope: token.scope, index }, token.position % self.page_rows)
    }
}

/// A page to be copied into an accelerator slot. Inputs are packed in this
/// order by the TPU implementation, so only misses cross the host link.
pub struct PageUpload<'a> {
    /// Destination page in the hot pool.
    pub slot: usize,
    /// Encoded key bytes for one complete page, including storage padding.
    pub keys: &'a [u8],
    /// Encoded value bytes for one complete page, including storage padding.
    pub values: &'a [u8],
}

/// Placement backend. A successful upload must finish before returning.
/// On failure, residency is invalidated and a retry must overwrite each miss.
pub trait HotKvStore {
    /// Validated, immutable layout of the backend.
    fn layout(&self) -> KvLayout;
    /// Copies all supplied pages to their slots, completing before return.
    fn upload(&mut self, pages: &[PageUpload<'_>]) -> Result<()>;
}

#[derive(Clone)]
struct Page {
    keys: Vec<u8>,
    values: Vec<u8>,
    valid_rows: usize,
}

#[derive(Clone, Copy)]
struct Resident {
    id: PageId,
    used: u64,
}

/// Cumulative successful-resolution counters. Hits/misses count unique pages
/// within a step. Token duplicates are preserved in the returned row mapping.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KvStats {
    /// Number of successful resolve calls.
    pub resolutions: u64,
    /// Unique selected pages already resident.
    pub hits: u64,
    /// Unique selected pages uploaded.
    pub misses: u64,
    /// Resident pages replaced by misses.
    pub evictions: u64,
    /// Successful K plus V uploads; excludes row metadata and initial zeros.
    pub kv_upload_bytes: u64,
    /// Failed upload batches; transferred byte count is unknown on failure.
    pub failed_uploads: u64,
}

/// A resolution borrows its cache, preventing eviction or writes until its
/// attention consumer has finished using the store and physical row mapping.
pub struct ResolvedKv<'a, B> {
    /// Row for each input token, preserving order and duplicates.
    pub physical_rows: Vec<i32>,
    /// Counters for this resolution only.
    pub step: KvStats,
    /// Read-only store held until the consumer releases this resolution.
    pub store: &'a B,
}

/// RAM history plus a fixed-size accelerator LRU. Resolve the UNION of all
/// selections sharing this pool in a decode/verification step in one call;
/// resolving separately can evict pages still needed by another query.
pub struct HierarchicalKvCache<B: HotKvStore> {
    store: B,
    host: HashMap<PageId, Page>,
    slots: Vec<Option<Resident>>,
    clock: u64,
    stats: KvStats,
}

impl<B: HotKvStore> HierarchicalKvCache<B> {
    /// Starts with empty RAM history and no resident pages.
    pub fn new(store: B) -> Self {
        Self {
            slots: vec![None; store.layout().hot_pages],
            store,
            host: HashMap::new(),
            clock: 0,
            stats: KvStats::default(),
        }
    }

    /// Logical input layout and encoding shared by RAM and the accelerator.
    pub fn layout(&self) -> KvLayout {
        self.store.layout()
    }
    /// Counters accumulated since construction.
    pub fn stats(&self) -> KvStats {
        self.stats
    }
    /// Bytes of allocated K/V page payloads in RAM, excluding map overhead.
    pub fn host_bytes(&self) -> usize {
        self.host.len() * self.layout().page_bytes()
    }
    /// Number of currently valid accelerator pages.
    pub fn resident_pages(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// Stores one page of already-normalized/rotated keys and corresponding
    /// values, as consumed by attention. A partial last page must be padded to
    /// page_rows; valid_rows excludes its padding from selection.
    pub fn write_page(
        &mut self,
        scope: KvScope,
        index: usize,
        keys: &HostArray,
        values: &HostArray,
        valid_rows: usize,
    ) -> Result<()> {
        let layout = self.layout();
        if keys.spec() != &layout.spec(1)
            || values.spec() != keys.spec()
            || valid_rows == 0
            || valid_rows > layout.page_rows
        {
            return Err(bad("invalid KV page shape, dtype or valid row count"));
        }
        let id = PageId { scope, index };
        self.host.insert(
            id,
            Page {
                keys: self.encode_page(keys.bytes())?,
                values: self.encode_page(values.bytes())?,
                valid_rows,
            },
        );
        self.invalidate(id);
        Ok(())
    }

    fn encode_page(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let layout = self.layout();
        if !layout.is_int4() {
            return Ok(bytes.to_vec());
        }
        let mut out = Vec::with_capacity(layout.page_bytes() / 2);
        let row = layout.width * layout.dtype.size_in_bytes();
        for data in bytes.chunks_exact(row) {
            out.extend(int4::encode(layout, data)?);
        }
        out.resize(layout.page_bytes() / 2, 0);
        Ok(out)
    }

    /// Append or replace a token using its native dtype bytes. Existing rows
    /// must be contiguous within each page. This also mirrors new decode KV.
    pub fn write_token(&mut self, token: KvToken, keys: &[u8], values: &[u8]) -> Result<()> {
        let layout = self.layout();
        let bytes = layout.width * layout.dtype.size_in_bytes();
        if keys.len() != bytes || values.len() != bytes {
            return Err(bad("invalid KV token byte count"));
        }
        // Encode both operands before mutating RAM or invalidating residency.
        let encoded = if layout.is_int4() {
            Some((int4::encode(layout, keys)?, int4::encode(layout, values)?))
        } else {
            None
        };
        let (keys, values) =
            encoded.as_ref().map_or((keys, values), |(k, v)| (k.as_slice(), v.as_slice()));
        let bytes = layout.stored_row_bytes();
        let (id, row) = layout.locate(&token);
        let valid = self.host.get(&id).map_or(0, |p| p.valid_rows);
        if row > valid {
            return Err(bad("KV token write leaves a gap in its page"));
        }
        let page = self.host.entry(id).or_insert_with(|| Page {
            keys: vec![0; layout.page_bytes() / 2],
            values: vec![0; layout.page_bytes() / 2],
            valid_rows: 0,
        });
        page.keys[row * bytes..(row + 1) * bytes].copy_from_slice(keys);
        page.values[row * bytes..(row + 1) * bytes].copy_from_slice(values);
        page.valid_rows = page.valid_rows.max(row + 1);
        self.invalidate(id);
        Ok(())
    }

    fn invalidate(&mut self, id: PageId) {
        for slot in &mut self.slots {
            if slot.is_some_and(|r| r.id == id) {
                *slot = None;
            }
        }
    }

    /// Replaces a failed backend without losing RAM history. The layout must
    /// match; no residency survives, and the next selection is uploaded anew.
    pub fn replace_store(&mut self, store: B) -> Result<B> {
        if store.layout() != self.layout() {
            return Err(bad("replacement KV layout differs"));
        }
        self.slots.fill(None);
        Ok(std::mem::replace(&mut self.store, store))
    }

    /// Releases RAM and residency of every layer of a request.
    pub fn remove_request(&mut self, request: u64) {
        self.host.retain(|id, _| id.scope.request != request);
        for slot in &mut self.slots {
            if slot.is_some_and(|r| r.id.scope.request == request) {
                *slot = None;
            }
        }
    }

    /// Resolves a complete step selection atomically with respect to residency.
    /// Missing history or excess capacity fails before changing the backend.
    pub fn resolve(&mut self, selected: &[KvToken]) -> Result<ResolvedKv<'_, B>> {
        let layout = self.layout();
        let mut ids = Vec::new();
        let mut protected = HashSet::new();
        for token in selected {
            let (id, row) = layout.locate(token);
            let page =
                self.host.get(&id).ok_or_else(|| bad("selected KV page is absent from RAM"))?;
            if row >= page.valid_rows {
                return Err(bad("selected KV token is padding"));
            }
            if protected.insert(id) {
                ids.push(id);
            }
        }
        if ids.len() > layout.hot_pages {
            return Err(bad("selected page union exceeds hot capacity"));
        }
        let tick = self.clock.checked_add(1).ok_or_else(|| bad("KV LRU clock overflow"))?;
        let mut slots = self.slots.clone();
        let mut uploads = Vec::new();
        let mut step = KvStats { resolutions: 1, ..KvStats::default() };
        // Protect all requested hits before looking for victims, regardless
        // of the order in which an indexer returned its token selection.
        for id in ids {
            if let Some(r) = slots.iter_mut().flatten().find(|r| r.id == id) {
                r.used = tick;
                step.hits += 1;
            } else {
                let free = slots.iter().position(Option::is_none);
                let victim = free
                    .or_else(|| {
                        slots
                            .iter()
                            .enumerate()
                            .filter_map(|(i, r)| {
                                r.filter(|r| !protected.contains(&r.id)).map(|r| (i, r.used))
                            })
                            .min_by_key(|&(i, used)| (used, i))
                            .map(|(i, _)| i)
                    })
                    .ok_or_else(|| bad("no unprotected KV victim"))?;
                step.evictions += u64::from(slots[victim].is_some());
                let page = &self.host[&id];
                uploads.push(PageUpload { slot: victim, keys: &page.keys, values: &page.values });
                slots[victim] = Some(Resident { id, used: tick });
                step.misses += 1;
            }
        }
        if !uploads.is_empty()
            && let Err(error) = self.store.upload(&uploads)
        {
            self.slots.fill(None);
            self.stats.failed_uploads += 1;
            return Err(error);
        }
        step.kv_upload_bytes = step.misses * layout.page_bytes() as u64;
        let mapping: HashMap<_, _> =
            slots.iter().enumerate().filter_map(|(s, r)| r.map(|r| (r.id, s))).collect();
        let physical_rows = selected
            .iter()
            .map(|t| {
                let (id, row) = layout.locate(t);
                (mapping[&id] * layout.page_rows + row) as i32
            })
            .collect();
        self.slots = slots;
        self.clock = tick;
        self.stats.resolutions += 1;
        self.stats.hits += step.hits;
        self.stats.misses += step.misses;
        self.stats.evictions += step.evictions;
        self.stats.kv_upload_bytes += step.kv_upload_bytes;
        Ok(ResolvedKv { physical_rows, step, store: &self.store })
    }
}

fn bad(message: &str) -> Error {
    Error::Request(message.into())
}

/// PJRT backend: bounded HBM arrays, miss-only staging uploads, and one
/// in-place scatter execution per nonempty miss batch. Uploads are currently
/// synchronous; this does not use CUDA mapped host memory or async prefetch.
pub struct TpuKvStore<'r> {
    runtime: Cow<'r, Runtime>,
    layout: KvLayout,
    buffers: Option<(DeviceArray, DeviceArray)>,
    scatter: HashMap<usize, CompiledKernel>,
}

impl<'r> TpuKvStore<'r> {
    /// Allocates one fixed hot pool on a single TPU core.
    pub fn new(runtime: &'r Runtime, layout: KvLayout) -> Result<Self> {
        Self::create(Cow::Borrowed(runtime), layout)
    }
    /// Owns a cheap runtime view, enabling independent per-device model stages.
    pub fn new_owned(runtime: Runtime, layout: KvLayout) -> Result<TpuKvStore<'static>> {
        TpuKvStore::create(Cow::Owned(runtime), layout)
    }
    fn create(runtime: Cow<'r, Runtime>, layout: KvLayout) -> Result<Self> {
        if runtime.cores() != 1 {
            return Err(bad("KV offload currently supports one TPU core per pool"));
        }
        let buffers = Some(Self::zeroed(&runtime, layout)?);
        Ok(Self { runtime, layout, buffers, scatter: HashMap::new() })
    }
    fn zeroed(runtime: &Runtime, layout: KvLayout) -> Result<(DeviceArray, DeviceArray)> {
        let zeros = HostArray::from_bytes(
            layout.storage_spec(layout.hot_pages),
            vec![0; layout.device_bytes() / 2],
        )
        .map_err(|e| Error::Array(e.to_string()))?;
        Ok((runtime.upload(&zeros)?, runtime.upload(&zeros)?))
    }
    /// Encoded keys and values in storage_spec(hot_pages) order. With int4,
    /// physical token rows must be decoded from pages before attention.
    /// A failed donated scatter loses the arrays; `upload` then makes zeroed
    /// ones, and only if that fails too is the store unusable.
    pub fn buffers(&self) -> Result<(&DeviceArray, &DeviceArray)> {
        let (k, v) = self
            .buffers
            .as_ref()
            .ok_or_else(|| bad("KV backend lost buffers after failed donation; recreate it"))?;
        Ok((k, v))
    }
}

impl HotKvStore for TpuKvStore<'_> {
    fn layout(&self) -> KvLayout {
        self.layout
    }
    fn upload(&mut self, pages: &[PageUpload<'_>]) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        if pages.len() > self.layout.hot_pages {
            return Err(bad("too many KV uploads"));
        }
        let mut slots = HashSet::new();
        for p in pages {
            if p.slot >= self.layout.hot_pages
                || !slots.insert(p.slot)
                || p.keys.len() != self.layout.page_bytes() / 2
                || p.values.len() != p.keys.len()
            {
                return Err(bad("invalid or duplicate KV upload slot"));
            }
        }
        let count = pages.len();
        if !self.scatter.contains_key(&count) {
            let (rows, width, dtype) = if self.layout.is_int4() {
                (1, self.layout.int4_page_words(), DType::S32)
            } else {
                (self.layout.page_rows, self.layout.width, self.layout.dtype)
            };
            let kernel = kv_scatter(
                rows as i64,
                width as i64,
                self.layout.hot_pages as i64,
                count as i64,
                dtype,
            )?;
            self.scatter.insert(count, self.runtime.compile(&kernel)?);
        }
        let array = |keys: bool| -> Result<HostArray> {
            let bytes =
                pages.iter().flat_map(|p| if keys { p.keys } else { p.values }).copied().collect();
            HostArray::from_bytes(self.layout.storage_spec(count), bytes)
                .map_err(|e| Error::Array(e.to_string()))
        };
        let k = self.runtime.upload(&array(true)?)?;
        let v = self.runtime.upload(&array(false)?)?;
        let offsets: Vec<i32> = pages
            .iter()
            .map(|p| {
                (p.slot * if self.layout.is_int4() { 1 } else { self.layout.page_rows }) as i32
            })
            .collect();
        let offsets =
            HostArray::s32([count as i64], &offsets).map_err(|e| Error::Array(e.to_string()))?;
        let offsets = self.runtime.upload(&offsets)?;
        let (old_k, old_v) = self.buffers.take().ok_or_else(|| bad("KV backend has no buffers"))?;
        let called = self.scatter[&count].call(vec![
            Arg::Keep(&offsets),
            Arg::Keep(&k),
            Arg::Keep(&v),
            Arg::Donate(old_k),
            Arg::Donate(old_v),
        ]);
        let mut out = match called {
            Ok(out) => out.into_iter(),
            Err(error) => {
                // The donated arrays are gone. The cache above forgets what was
                // resident when an upload fails, so zeroed arrays are enough: the
                // next selection uploads its pages again from RAM.
                self.buffers = Self::zeroed(&self.runtime, self.layout).ok();
                return Err(error.into());
            }
        };
        let keys = out.next().ok_or_else(|| bad("KV scatter missing keys"))?;
        let values = out.next().ok_or_else(|| bad("KV scatter missing values"))?;
        self.buffers = Some((keys, values));
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    struct CpuStore {
        layout: KvLayout,
        keys: Vec<u8>,
        values: Vec<u8>,
        fail: bool,
        calls: usize,
    }
    impl CpuStore {
        fn new() -> Self {
            let layout = KvLayout::new(16, 128, 2, DType::BF16).unwrap();
            Self {
                layout,
                keys: vec![0; layout.device_bytes() / 2],
                values: vec![0; layout.device_bytes() / 2],
                fail: false,
                calls: 0,
            }
        }
    }
    impl HotKvStore for CpuStore {
        fn layout(&self) -> KvLayout {
            self.layout
        }
        fn upload(&mut self, pages: &[PageUpload<'_>]) -> Result<()> {
            self.calls += 1;
            for p in pages {
                let bytes = self.layout.page_bytes() / 2;
                self.keys[p.slot * bytes..(p.slot + 1) * bytes].copy_from_slice(p.keys);
                self.values[p.slot * bytes..(p.slot + 1) * bytes].copy_from_slice(p.values);
                if self.fail {
                    self.fail = false;
                    return Err(bad("injected partial upload"));
                }
            }
            Ok(())
        }
    }
    fn scope(request: u64, layer: u32) -> KvScope {
        KvScope { request, layer }
    }
    fn token(position: usize) -> KvToken {
        KvToken { scope: scope(0, 0), position }
    }
    fn fixture() -> HierarchicalKvCache<CpuStore> {
        let mut c = HierarchicalKvCache::new(CpuStore::new());
        for page in 0..4 {
            let values: Vec<_> = (0..16 * 128).map(|i| (page * 2048 + i) as f32).collect();
            let k = HostArray::bf16([16, 128], &values).unwrap();
            let v =
                HostArray::bf16([16, 128], &values.iter().map(|x| -x).collect::<Vec<_>>()).unwrap();
            c.write_page(scope(0, 0), page, &k, &v, 16).unwrap();
        }
        c
    }
    fn check(c: &mut HierarchicalKvCache<CpuStore>, positions: &[usize]) -> KvStats {
        let selected: Vec<_> = positions.iter().copied().map(token).collect();
        let expected: Vec<_> = selected
            .iter()
            .map(|t| {
                let p = &c.host[&PageId { scope: t.scope, index: t.position / 16 }];
                let start = t.position % 16 * 256;
                (p.keys[start..start + 256].to_vec(), p.values[start..start + 256].to_vec())
            })
            .collect();
        let resolved = c.resolve(&selected).unwrap();
        for (&row, (keys, values)) in resolved.physical_rows.iter().zip(expected) {
            let start = row as usize * 256;
            assert_eq!(&resolved.store.keys[start..start + 256], keys);
            assert_eq!(&resolved.store.values[start..start + 256], values);
        }
        resolved.step
    }
    #[test]
    fn protects_later_hits_preserves_duplicates_and_refetches_cold_pages() {
        let mut c = fixture();
        assert_eq!(check(&mut c, &[0, 16]).misses, 2);
        // Miss comes before the still-needed hit: neither may evict page 0.
        let s = check(&mut c, &[32, 1, 32, 0]);
        assert_eq!((s.hits, s.misses, s.evictions), (1, 1, 1));
        let calls = c.store.calls;
        assert_eq!(check(&mut c, &[33, 0]).kv_upload_bytes, 0);
        assert_eq!(c.store.calls, calls);
        assert_eq!(check(&mut c, &[16]).misses, 1);
        assert_eq!(c.host_bytes(), 4 * c.layout().page_bytes());
        assert_eq!(c.resident_pages(), 2);
    }
    #[test]
    fn rejects_bad_selection_before_upload_and_handles_empty_selection() {
        let mut c = fixture();
        check(&mut c, &[0]);
        let before = c.stats();
        let slots = c.resident_pages();
        let calls = c.store.calls;
        assert!(c.resolve(&[token(0), token(16), token(32)]).is_err());
        assert!(c.resolve(&[token(99)]).is_err());
        assert_eq!(c.stats(), before);
        assert_eq!(c.resident_pages(), slots);
        assert_eq!(c.store.calls, calls);
        assert!(c.resolve(&[]).unwrap().physical_rows.is_empty());
        assert_eq!(c.store.calls, calls);
    }
    #[test]
    fn failed_partial_upload_invalidates_residency_and_retry_restores_data() {
        let mut c = fixture();
        check(&mut c, &[0, 16]);
        c.store.fail = true;
        assert!(c.resolve(&[token(32), token(48)]).is_err());
        assert_eq!(c.resident_pages(), 0);
        assert_eq!(c.stats().failed_uploads, 1);
        assert_eq!(check(&mut c, &[0, 48]).misses, 2);
    }
    #[test]
    fn writes_invalidate_and_request_release_prevents_cross_request_aliases() {
        let mut c = fixture();
        check(&mut c, &[0]);
        let row = vec![9; 256];
        c.write_token(token(0), &row, &row).unwrap();
        assert_eq!(check(&mut c, &[0]).misses, 1);
        let page = HostArray::bf16([16, 128], &vec![7.; 2048]).unwrap();
        c.write_page(scope(1, 0), 0, &page, &page, 1).unwrap();
        c.write_page(scope(0, 1), 0, &page, &page, 1).unwrap();
        let a = KvToken { scope: scope(1, 0), position: 0 };
        let b = KvToken { scope: scope(0, 1), position: 0 };
        let r = c.resolve(&[a, b]).unwrap();
        assert_ne!(r.physical_rows[0], r.physical_rows[1]);
        assert!(c.resolve(&[KvToken { position: 1, ..a }]).is_err());
        c.remove_request(0);
        assert!(c.resolve(&[b]).is_err());
        assert!(c.resolve(&[token(0)]).is_err());
        assert_eq!(c.resolve(&[a]).unwrap().step.hits, 1);
    }
    #[test]
    fn backend_replacement_preserves_history_and_invalidates_device_rows() {
        let mut c = fixture();
        check(&mut c, &[0, 16]);
        let host_bytes = c.host_bytes();
        let _old = c.replace_store(CpuStore::new()).unwrap();
        assert_eq!(c.resident_pages(), 0);
        assert_eq!(c.host_bytes(), host_bytes);
        assert_eq!(check(&mut c, &[0, 16]).misses, 2);
        let mut wrong = CpuStore::new();
        wrong.layout = KvLayout::new(16, 128, 1, DType::BF16).unwrap();
        assert!(c.replace_store(wrong).is_err());
        assert_eq!(c.resident_pages(), 2);
        assert_eq!(check(&mut c, &[0, 16]).misses, 0);
    }

    #[test]
    fn append_checks_padding_gaps_shapes_and_layout_overflow() {
        let mut c = fixture();
        let t = KvToken { scope: scope(5, 0), position: 0 };
        let row = vec![0; 256];
        assert!(c.write_token(KvToken { position: 1, ..t }, &row, &row).is_err());
        c.write_token(t, &row, &row).unwrap();
        assert!(c.resolve(&[KvToken { position: 1, ..t }]).is_err());
        c.write_token(KvToken { position: 1, ..t }, &row, &row).unwrap();
        assert!(c.resolve(&[t, KvToken { position: 1, ..t }]).is_ok());
        assert!(KvLayout::new(16, usize::MAX - 127, 2, DType::F32).is_err());
        assert!(KvLayout::new(16, 128, usize::MAX, DType::F32).is_err());
        assert!(KvLayout::new(1, 128, 2, DType::BF16).is_err());
        assert!(KvLayout::new(16, 128, 2, DType::S32).is_err());
    }

    #[test]
    fn int4_history_refetches_exact_encoded_bytes_and_failed_write_is_atomic() {
        let layout = KvLayout::new(16, 128, 1, DType::BF16).unwrap().with_int4().unwrap();
        let store = CpuStore {
            layout,
            keys: vec![0; layout.device_bytes() / 2],
            values: vec![0; layout.device_bytes() / 2],
            fail: false,
            calls: 0,
        };
        let mut c = HierarchicalKvCache::new(store);
        let a = HostArray::bf16(
            [1, 128],
            &(0..128).map(|i| (i as f32 - 64.) * 0.1).collect::<Vec<_>>(),
        )
        .unwrap();
        for t in [token(0), token(16)] {
            c.write_token(t, a.bytes(), a.bytes()).unwrap();
        }
        let saved = c.host[&PageId { scope: scope(0, 0), index: 0 }].keys.clone();
        assert_eq!(c.resolve(&[token(0)]).unwrap().step.misses, 1);
        assert_eq!(c.resolve(&[token(16)]).unwrap().step.evictions, 1);
        let r = c.resolve(&[token(0), token(0)]).unwrap();
        assert_eq!(r.step.kv_upload_bytes, layout.page_bytes() as u64);
        assert_eq!(r.physical_rows, vec![0, 0]);
        assert_eq!(r.store.keys, saved);
        let invalid = HostArray::bf16([1, 128], &[f32::NAN; 128]).unwrap();
        assert!(c.write_token(token(0), a.bytes(), invalid.bytes()).is_err());
        assert_eq!(c.resolve(&[token(0)]).unwrap().step.hits, 1);
        assert_eq!(c.host[&PageId { scope: scope(0, 0), index: 0 }].keys, saved);
        assert_eq!(c.host_bytes(), 2 * layout.page_bytes());
        c.remove_request(0);
        assert_eq!(c.host_bytes(), 0);
    }
}
