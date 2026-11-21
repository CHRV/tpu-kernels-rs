// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! The C++ scheduler, driven from Rust.
//!
//! Local change (no Python): upstream builds the scheduler core with its
//! nanobind module, constructs the scheduler in Python and drives it from
//! Rust through `Scheduler::from_python`; here the core comes from
//! `tokenspeed-sys` and [`Scheduler::new`] constructs it from a
//! [`SchedulerConfig`], the fields the Python `SchedulerConfig` exposed.

// The crate is the FFI boundary to C++.
#![allow(unsafe_code)]

pub mod profile;

// The scheduler core this facade calls is `tokenspeed-sys`'s library: link it
// although no Rust item of it is used (local change).
use tokenspeed_sys as _;

use crate::profile::record_scheduler_span;

#[cxx::bridge(namespace = "ts_scheduler")]
mod ffi {
    /// A request to admit (`tokenspeed::RequestSpec`).
    #[derive(Debug, Clone, PartialEq)]
    struct RequestSpec {
        /// Request id.
        request_id: String,
        /// Router-only cache retention identity, empty when untracked.
        session_id: String,
        /// Shared cache owner, empty to retain session ownership.
        cache_group_id: String,
        /// Candidate shared-store checkpoints within this prompt.
        shared_prefix_tokens: Vec<i32>,
        /// The replica expected to hold this prompt's prefix, empty for
        /// none (peer prefix sharing).
        peer_holder: String,
        /// Prompt token ids.
        tokens: Vec<i32>,
        /// Generation limit the scheduler reserves for.
        max_new_tokens: i32,
        /// Most prompt tokens a prefix-cache hit may cover; `i32::MAX` is
        /// no bound.
        max_cached_prefix_tokens: i32,
    }

    /// The kind of a [`ForwardEvent`].
    #[derive(Debug)]
    enum ForwardEventKind {
        /// Tokens joined the request's history.
        ExtendResult,
        /// The request finished.
        Finish,
        /// The request was aborted.
        Abort,
        /// The next round's token reservation changed.
        UpdateReserveNumTokens,
        /// PD: the request's peers are connected (`pd::BootstrappedEvent`).
        PdBootstrapped,
        /// PD, P role under deferred decode allocation: every decode rank
        /// allocated the request's destination
        /// (`pd::DestinationReadyEvent`).
        PdDestinationReady,
        /// PD: the request's transfer failed; it may still be stopping
        /// (`pd::FailedEvent`).
        PdFailed,
        /// PD, P role: the request's KV reached the decode node
        /// (`pd::SucceededEvent`).
        PdSucceeded,
        /// PD, D role: the request's KV landed, with the prefill node's
        /// first token (`pd::RemotePrefillDoneEvent`).
        PdRemotePrefillDone,
        /// PD: a failed or cancelled transfer stopped on every rank; the
        /// request's pages may return (`pd::TransferStoppedEvent`).
        PdTransferStopped,
    }

    /// A forward event fed back to the scheduler. Fields other kinds do not
    /// use are left empty.
    #[derive(Debug, Clone, PartialEq)]
    struct ForwardEvent {
        /// What happened.
        kind: ForwardEventKind,
        /// The request it happened to.
        request_id: String,
        /// ExtendResult: tokens whose KV became request history.
        tokens: Vec<i32>,
        /// ExtendResult, P role's final chunk: the drafter's candidates.
        spec_candidate_ids: Vec<i32>,
        /// UpdateReserveNumTokens: tokens to reserve in the next round.
        reserve_num_tokens: i32,
        /// PdRemotePrefillDone: the prefill node's first token, -1 if none.
        bootstrap_token: i32,
    }

    /// The control plane's copy of a forward batch's per-request columns.
    #[derive(Debug, Clone, PartialEq)]
    struct ForwardBatchView {
        /// Request ids, one row each.
        request_ids: Vec<String>,
        /// Each row's request slot.
        request_pool_indices: Vec<i32>,
        /// Tokens each row feeds this forward.
        input_lengths: Vec<i32>,
        /// Prompt tokens each row has prefilled, including this forward.
        prefill_lengths: Vec<i32>,
        /// Extend rows: tokens already in the cache ahead of this chunk.
        extend_prefix_lens: Vec<i32>,
        /// Extend rows: cached tokens re-fed ahead of the chunk.
        extend_replay_lens: Vec<i32>,
        /// Extend (prefill) rows come first; the rest are decodes.
        num_extends: usize,
    }

    /// One cache group's block table over a batch's rows.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct BlockTableView {
        /// The group.
        group_id: String,
        /// Block-table slots per row.
        columns: usize,
        /// The rows' scheduler block ids, row-major, padded with -1.
        blocks: Vec<i32>,
    }

    /// What a PD transfer reads off a batch: its rows, their PD columns
    /// and their block tables.
    #[derive(Debug, Clone, PartialEq)]
    struct TransferBatchView {
        /// Request ids, one row each; extend rows first.
        request_ids: Vec<String>,
        /// Each row's request slot.
        request_pool_indices: Vec<i32>,
        /// Tokens each row feeds this forward.
        input_lengths: Vec<i32>,
        /// Each row's prompt length.
        prefill_lengths: Vec<i32>,
        /// Extend rows: tokens already in the cache ahead of this chunk.
        extend_prefix_lens: Vec<i32>,
        /// Extend rows, the D role's admission: every state group's
        /// prompt-end checkpoint was found locally.
        state_prefix_cached: Vec<bool>,
        /// Decode rows: the token each feeds; on the P role's remote decode,
        /// the request's first output token.
        decode_input_ids: Vec<i32>,
        /// Decode rows' drafter candidates, concatenated.
        spec_candidate_ids: Vec<i32>,
        /// Where each decode row's candidates start, and the end.
        spec_candidate_offsets: Vec<usize>,
        /// Extend rows.
        num_extends: usize,
        /// Every cache group's table.
        block_tables: Vec<BlockTableView>,
    }

    /// A request the scheduler finished while building a plan.
    #[derive(Debug, Clone, PartialEq)]
    struct SchedulerAbortView {
        /// The aborted request.
        request_id: String,
        /// Why, for the client.
        detail: String,
    }

    /// The kind of a plan's cache op batch.
    #[derive(Debug)]
    enum CacheOpKind {
        /// Device to Host L2 (`WriteBackBatch`).
        WriteBack,
        /// Host L2 to Device (`LoadBackBatch`).
        LoadBack,
        /// A retraction image's store (`SnapshotStoreBatch`).
        SnapshotStore,
        /// A retracted request's restore (`SnapshotRestoreBatch`).
        SnapshotRestore,
    }

    /// The kind of a plan's storage operation.
    #[derive(Debug)]
    enum StorageOpKind {
        /// Which keys the store holds (`StorageQueryOperation`).
        Query,
        /// Fetch keys into Host blocks (`StorageGetOperation`).
        Get,
        /// Store Host blocks under keys (`StoragePutOperation`).
        Put,
        /// Cancel an earlier operation (`StorageCancelOperation`).
        Cancel,
    }

    /// A content-addressed cache key a storage operation names (`CacheKey`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StorageKeyView {
        /// The cache group, by index.
        group_id: u32,
        /// The prefix page's content hash.
        content_hash: String,
        /// The block's ordinal within its prefix page.
        page_offset: i32,
    }

    /// A storage operation a plan starts on the cache owners' executors.
    #[derive(Debug, Clone, PartialEq)]
    struct StorageOpView {
        /// What it does.
        kind: StorageOpKind,
        /// Its id; a cancel names the operation it cancels.
        op_id: u64,
        /// The keys it names; none for a cancel.
        keys: Vec<StorageKeyView>,
        /// A get's destination or a put's source Host block per key; none
        /// for a query or a cancel.
        host_blocks: Vec<i32>,
    }

    /// One cache op a plan puts in flight; each is acknowledged on its own.
    #[derive(Debug, Clone, PartialEq)]
    struct CacheOpView {
        /// Its batch's kind.
        kind: CacheOpKind,
        /// The op id its acknowledgment names.
        op_id: u32,
    }

    /// The kind of a [`CacheEvent`].
    #[derive(Debug)]
    enum CacheEventKind {
        /// A write-back landed (`cache::WriteBackDone`).
        WriteBackDone,
        /// A load-back landed (`cache::LoadBackDone`).
        LoadBackDone,
        /// A snapshot store finished (`cache::SnapshotDone`).
        SnapshotDone,
        /// A restore finished (`cache::RestoreDone`).
        RestoreDone,
    }

    /// A cache op's acknowledgment, fed back to the scheduler.
    #[derive(Debug, Clone, PartialEq)]
    struct CacheEvent {
        /// What finished.
        kind: CacheEventKind,
        /// The op it acknowledges.
        op_id: u32,
    }

    /// The round's storage clock, permissions and queue pressure
    /// (`cache::StorageTick`), as the cache owners agreed on them.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct StorageTickView {
        /// The clock, in microseconds.
        now_us: i64,
        /// Whether the scheduler may plan forwards.
        allow_forward: bool,
        /// Whether it may start storage operations.
        allow_storage: bool,
        /// `StoragePressure`: operations queued in the executors.
        queued_operations: i64,
        /// `StoragePressure`: bytes queued in the executors.
        queued_bytes: i64,
        /// `StoragePressure`: the oldest queued operation's age.
        oldest_operation_us: i64,
    }

    /// A cancelled request on the storage path: detached from its storage
    /// work (`cache::StorageDetach`), or aborted outright when it holds no
    /// pages yet (`forward::Abort`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StorageCancellationView {
        /// The request.
        request_id: String,
        /// Abort it; else detach it.
        abort: bool,
    }

    /// A storage operation every cache owner completed (`cache::StorageDone`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct StorageDoneView {
        /// The operation.
        op_id: u64,
        /// Per key: it succeeded on every owner.
        success: Vec<u8>,
        /// Every owner retired the native I/O.
        retired: bool,
        /// Per key: an owner confirmed the object missing or invalid.
        object_failures: Vec<u8>,
    }

    /// The scheduler's storage observations (`StorageStats`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct StorageStatsView {
        /// Storage operations in flight.
        operations: u64,
        /// Host blocks storage operations hold.
        held_blocks: u64,
        /// Old-generation tickets still charged to the operation limit.
        retained_operations: u64,
        /// Host references retained by old-generation tickets.
        retained_host_blocks: u64,
        /// A global operation or Host-reference limit is full with retained work.
        retained_capacity_exhausted: bool,
        /// Capacity warnings emitted on transitions into exhaustion, cumulative.
        retained_capacity_warnings: u64,
        /// Host blocks quarantined after unproven retirement.
        quarantined: u64,
        /// Keys known to be absent from the store.
        negative_keys: u64,
        /// Published blocks waiting to be backed up.
        backup_candidates: u64,
        /// Requests waiting on their storage preparation.
        waiting_requests: u64,
        /// Requests whose preparation is ready.
        ready_requests: u64,
        /// Preparations that timed out waiting, cumulative.
        wait_timeouts: u64,
        /// Ready preparations that expired, cumulative.
        ready_expirations: u64,
        /// The pressure gate is closed.
        pressure_gate_closed: bool,
        /// Preparations bypassed by pressure, cumulative.
        pressure_bypasses: u64,
        /// Backup candidates dropped by pressure, cumulative.
        pressure_dropped_backup_keys: u64,
        /// Backup candidates dropped on overflow, cumulative.
        overflow_dropped_backup_keys: u64,
        /// Backup candidates dropped with Host memory unavailable.
        unavailable_dropped_backup_keys: u64,
        /// Backup candidates dropped with writes disabled, cumulative.
        disabled_dropped_backup_keys: u64,
        /// Backup candidates dropped on cleanup, cumulative.
        cleanup_dropped_backup_keys: u64,
    }

    /// Prefix-cache hits by tier, cumulative since start (`HostCacheStats`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
    struct PrefixHitView {
        /// Prompt tokens of every admitted request.
        prompt_tokens: u64,
        /// Tokens served from the Device prefix cache (L1).
        device_hit_tokens: u64,
        /// Tokens the Host loads (L2 including anything L3 supplied).
        host_hit_tokens: u64,
        /// Token spans of successful storage keys (L3), counted per cache group.
        l3_hit_tokens: u64,
    }

    #[derive(Debug, Clone, PartialEq)]
    /// Snapshot in physical allocator units. The curve is a conservative
    /// fresh-request bound from the scheduler's own multi-group capacity model.
    struct AdmissionSnapshot {
        free_slots: i32,
        total_slots: i32,
        available_blocks: i32,
        total_blocks: i32,
        host_free_blocks: i32,
        host_total_blocks: i32,
        retracted: usize,
        waiting: usize,
        max_tokens: i32,
        capacity_token_step: i32,
        capacity_blocks: Vec<i64>,
    }

    /// What the prefill-delay vote reads from one rank
    /// (`Scheduler::ProbePrefillGate`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct PrefillGateProbe {
        /// A resident chunk, or new prefill work at or below the watermark.
        wants_prefill: bool,
        /// Decode work the round would otherwise run.
        has_decode_work: bool,
    }

    /// Bounded historical shared-store publication proof.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct SharedPrefixPublication {
        status: String,
        confirmed_prefix_tokens: i32,
        cache_epoch: u64,
    }

    /// Request and page counts.
    #[derive(Debug, Clone, PartialEq)]
    struct SchedulerSizes {
        /// Requests in the running batch: local prefill forwards, prompts
        /// whose prefill is done, and decodes. Remote prefilling, waiting and
        /// retracted requests are not running.
        running: usize,
        /// Resident requests holding a request-pool slot.
        allocated_request_slots: usize,
        /// Decode permits held by requests or their in-flight operations.
        active_decode_slots: usize,
        /// Resident requests whose KV is ready but that have no decode permit.
        ready_waiting: usize,
        /// Requests awaiting admission or restore.
        waiting: usize,
        /// Waiting prompts less observed cache hits, plus unscheduled prefill tokens.
        pending_prefill_tokens: i64,
        /// Requests prefilling.
        prefilling: usize,
        /// Requests decoding.
        decoding: usize,
        /// Requests suspended with an image.
        retracted: usize,
        /// PD: requests waiting for their peers to connect.
        bootstrapping: usize,
        /// PD, D role: prefilling requests whose KV the prefill node sends.
        remote_prefilling: usize,
        /// PD: requests whose pages a transfer still pins.
        pd_transfer: usize,
        /// P-role prompts with final output ready, awaiting PD completion.
        prefill_inflight: usize,
        /// Cache blocks holding nothing.
        empty_lcm_blocks: i32,
    }

    /// A prefix-cache mutation (`KvBlockStoredEvent` / `KvBlockRemovedEvent`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct KvEventView {
        /// Blocks were stored; else removed.
        stored: bool,
        /// The blocks' hashes, in chain order.
        block_hashes: Vec<u64>,
        /// Stored: the chain's parent has a hash.
        has_parent: bool,
        /// Stored: the parent's hash, when `has_parent`.
        parent_block_hash: u64,
        /// Stored: the blocks' tokens.
        token_ids: Vec<i32>,
        /// Stored: tokens per block.
        block_size: i32,
        /// The event concerns the Host cache; else the Device.
        host: bool,
    }

    /// A peer lease's name: its reader and the reader's own counter
    /// (`tokenspeed::PeerLeaseId`).
    #[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
    struct PeerLeaseView {
        /// The reader replica's name.
        reader: String,
        /// The reader's counter.
        id: u64,
    }

    /// One block of a peer prefix (`tokenspeed::PeerPage`): a holder's
    /// cached block, or a reader's destination.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct PeerPageView {
        /// The cache group.
        group_id: u32,
        /// The block's slot in the group's request table.
        slot: i32,
        /// Whether the block is in the Host pool rather than the Device's.
        host: bool,
        /// The scheduler block id on its tier.
        block_id: i32,
    }

    /// A reader's lookup, to send to its holder (`tokenspeed::PeerLookupRequest`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct PeerLookupView {
        /// Request owning this lookup.
        request_id: String,
        /// Deadline on the agreed scheduler clock.
        deadline_us: i64,
        /// The lease the lookup opens.
        lease: PeerLeaseView,
        /// The holder's name.
        holder: String,
        /// The prompt's full-page chain hashes below `max_tokens`.
        prefix_hashes: Vec<String>,
        /// The prompt's tokens up to `max_tokens`.
        tokens: Vec<i32>,
        /// The bound on the prefix.
        max_tokens: i32,
    }

    /// What a holder's answer answers.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PeerAnswerKind {
        /// A lookup's answer.
        Lookup,
        /// A pin's answer.
        Pin,
        /// A release's answer.
        Release,
    }

    /// A holder's answer, to send to the lease's reader (`tokenspeed::PeerAnswer`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct PeerAnswerView {
        /// The lease.
        lease: PeerLeaseView,
        /// What it answers.
        kind: PeerAnswerKind,
        /// Lookup and pin: the boundary held, 0 for none.
        num_tokens: i32,
        /// Pin: the pinned blocks.
        pages: Vec<PeerPageView>,
        /// Release: whether the hard pin held for its whole life.
        held: bool,
    }

    /// A reader's landing in a plan (`tokenspeed::PeerFetchOperation`).
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct PeerFetchView {
        /// The landing request.
        request_id: String,
        /// The lease it reads under.
        lease: PeerLeaseView,
        /// The holder's name.
        holder: String,
        /// Where the landed tokens begin: the local hit.
        begin_tokens: i32,
        /// Where they end: the holder's boundary.
        end_tokens: i32,
        /// The blocks it fills.
        destinations: Vec<PeerPageView>,
    }

    /// The kind of a [`PeerEventView`].
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum PeerEventKind {
        /// Holder: a reader's lookup (`cache::PeerLookup`).
        Lookup,
        /// Holder: a reader's pin (`cache::PeerPin`).
        Pin,
        /// Holder: a reader's release (`cache::PeerRelease`).
        Release,
        /// Reader: a holder's answer to a lookup (`cache::PeerLookupAnswered`).
        LookupAnswered,
        /// Reader: a landing's outcome (`cache::PeerFetchDone`).
        FetchDone,
    }

    /// A peer event the replica agreed on. Fields other kinds do not use
    /// are left empty.
    #[derive(Debug, Clone, PartialEq, Eq)]
    struct PeerEventView {
        /// What happened.
        kind: PeerEventKind,
        /// The lease it concerns (all but FetchDone).
        lease: PeerLeaseView,
        /// Lookup: the prompt's full-page chain hashes.
        prefix_hashes: Vec<String>,
        /// Lookup: the prompt's tokens up to `max_tokens`.
        tokens: Vec<i32>,
        /// Lookup: the bound on the prefix.
        max_tokens: i32,
        /// Pin: the pages the holder's answer named.
        pages: Vec<PeerPageView>,
        /// Release: the reader has the whole prefix.
        demote: bool,
        /// Pin: the boundary the holder's answer named; LookupAnswered: the
        /// holder's boundary; FetchDone: the boundary confirmed.
        num_tokens: i32,
        /// FetchDone: the landing request.
        request_id: String,
    }

    /// Duration and deadline headroom of a completed hard pin.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct PinSampleView {
        /// Time between applying and releasing the hard pin, in microseconds.
        held_us: i64,
        /// Signed microseconds left until the deadline at release.
        remaining_us: i64,
        /// Whether the holder reclaimed the pin on expiry.
        expired: bool,
    }

    /// The scheduler's peer sharing observations.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    struct PeerStatsView {
        /// Holder: leases held.
        leases: usize,
        /// Holder: blocks hard pins hold.
        pinned_blocks: usize,
        /// Reader: requests waiting for a lookup's answer.
        looking_requests: usize,
        /// Reader: requests landing.
        landing_requests: usize,
        /// Reader: tokens landed so far.
        landed_tokens: u64,
        /// Reader: landings given up so far.
        failed_landings: u64,
    }

    /// One cache group's page counts.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct CacheGroupPages {
        /// Pages the group has.
        total: i32,
        /// Pages it can still hand out.
        available: i32,
    }

    /// What a cache group's blocks hold (`tokenspeed::AttnKind`).
    #[derive(Debug)]
    enum AttnKind {
        /// Token history, never reclaimed while the request lives.
        Full,
        /// Token history of which only a trailing window stays resident.
        SlidingWindow,
        /// Whole recurrent states, two slots per request.
        State,
    }

    /// How PD moves a group's blocks (`tokenspeed::CacheTransferPolicy`).
    #[derive(Debug)]
    enum CacheTransferPolicy {
        /// Not set.
        Unspecified,
        /// Every block past the cached prefix.
        FullSuffix,
        /// The latest state snapshot.
        LatestSnapshot,
    }

    /// The role of a rank (`tokenspeed::Role`).
    #[derive(Debug)]
    enum Role {
        /// Prefill and decode on the same rank.
        Fused,
        /// Prefill only.
        P,
        /// Decode only.
        D,
    }

    /// What feeds Host L2 (`SchedulerConfig::HostWritePolicy`).
    #[derive(Debug)]
    enum HostWritePolicy {
        /// Not set (required with a Host tier).
        Unspecified,
        /// Published entries stream to Host.
        WriteThrough,
        /// Evicted entries are written back by whole segments.
        WriteBack,
    }

    /// What a P-role prompt waits for (`SchedulerConfig::DecodeAllocationPolicy`).
    #[derive(Debug)]
    enum DecodeAllocationPolicy {
        /// Unset: `std::nullopt`.
        None,
        /// Admitted once the Decode destination is allocated.
        Early,
        /// Admitted without waiting; only the transfer waits.
        Deferred,
    }

    /// One cache group (`tokenspeed::CacheGroupConfig`).
    #[derive(Debug, Clone)]
    struct CacheGroupConfig {
        /// Group id.
        group_id: String,
        /// Tokens per block-table slot (0 for a State group).
        block_granularity: i32,
        /// Virtual blocks, the null block included.
        total_pages: i32,
        /// Virtual children per LCM block.
        cache_blocks_per_lcm_block: i32,
        /// What the blocks hold.
        attn_kind: AttnKind,
        /// Sliding window, 0 for none (`std::nullopt`).
        sliding_window_tokens: i32,
        /// Attention sink tokens of a sliding window.
        sink_tokens: i32,
        /// Regenerated by bounded replay instead of being cached.
        replayable: bool,
        /// PD transfer policy.
        transfer_policy: CacheTransferPolicy,
        /// Cyclic owners of the virtual blocks.
        shard_count: i32,
        /// State checkpoints only at multiples of this.
        checkpoint_granularity: i32,
    }

    /// Storage pressure (`tokenspeed::StoragePressure`).
    #[derive(Debug, Clone, Copy)]
    struct StoragePressure {
        /// Queued operations.
        queued_operations: i64,
        /// Queued bytes.
        queued_bytes: i64,
        /// Age of the oldest operation.
        oldest_operation_us: i64,
    }

    /// The L3 tier's limits (`tokenspeed::StorageConfig`).
    #[derive(Debug, Clone, Copy)]
    struct StorageConfig {
        /// Operations in flight.
        max_operations: i32,
        /// Keys per operation.
        max_keys_per_operation: i32,
        /// Host blocks storage may hold.
        max_host_blocks: i32,
        /// Metadata entries.
        metadata_entries: i32,
        /// Most tokens a prefetch claims.
        max_prefetch_tokens: i32,
        /// Fewest tokens worth a prefetch.
        min_prefetch_tokens: i32,
        /// How long a request waits for storage.
        wait_timeout_us: i64,
        /// How long a ready result waits.
        ready_timeout_us: i64,
        /// Pressure above which storage backs off.
        pressure_high: StoragePressure,
        /// Pressure below which it resumes.
        pressure_low: StoragePressure,
    }

    /// Peer prefix sharing (`tokenspeed::PeerConfig`).
    #[derive(Debug, Clone)]
    struct PeerConfig {
        /// This replica's name.
        name: String,
        /// This process's incarnation.
        incarnation: u64,
        /// Holder: leases at once.
        max_leases: i32,
        /// Holder: soft pin duration.
        soft_pin_us: i64,
        /// Holder: hard pin duration.
        hard_pin_us: i64,
        /// Reader: lookup timeout.
        lookup_timeout_us: i64,
        /// Reader: smallest fetch worth it.
        min_fetch_tokens: i32,
    }

    /// The scheduler's configuration (`tokenspeed::SchedulerConfig`), field
    /// for field as the Python `SchedulerConfig` exposed it; an optional
    /// field is an empty `Vec` when unset (`std::nullopt`). Local change:
    /// upstream sets it in Python.
    #[derive(Debug, Clone)]
    struct SchedulerConfig {
        /// Prefix page granularity, in tokens.
        prefix_granularity: i32,
        /// Device pool, the null page included (`device_allocator`).
        num_device_pages: i32,
        /// Host L2 pool, the null page included (`host_allocator`).
        num_host_pages: i32,
        /// Snapshot pool, the null page included (`snapshot_allocator`).
        num_snapshot_pages: i32,
        /// Requests retracted at once.
        max_retracted_requests: i32,
        /// Test knob: forced retraction every N plans.
        debug_force_retraction_interval: i32,
        /// The cache groups.
        cache_groups: Vec<CacheGroupConfig>,
        /// Virtual children per compact Host parent.
        host_group_packing: Vec<i32>,
        /// What feeds Host L2.
        host_write_policy: HostWritePolicy,
        /// Tokens per round.
        max_scheduled_tokens: i32,
        /// Pages of a round's prefills, 0 for unbounded.
        max_kv_page_num: i32,
        /// Rows per batch.
        max_batch_size: i32,
        /// Request-pool rows.
        max_resident_requests: i32,
        /// Tokens a decode row feeds.
        decode_input_tokens: i32,
        /// Plans dispatched before a commit (0 or 1).
        overlap_schedule_depth: i32,
        /// No Host L2.
        disable_l2_cache: bool,
        /// L3 storage on.
        enable_l3_storage: bool,
        /// L3 limits (at most one).
        storage_config: Vec<StorageConfig>,
        /// Peer prefix sharing (at most one).
        peer_config: Vec<PeerConfig>,
        /// Device residency events.
        enable_kv_cache_events: bool,
        /// Decodes and prefills in one round.
        enable_mixed_prefill_decode: bool,
        /// Decode rounds owed after a prefill round.
        prefill_decode_interval: i32,
        /// Decode rounds every prefill round owes.
        prefill_decode_min_interval: i32,
        /// New prompts by uncached work.
        enable_short_prefill_first: bool,
        /// The rank's role.
        role: Role,
        /// P role: what a prompt waits for.
        decode_allocation_policy: DecodeAllocationPolicy,
        /// No prefix cache.
        disable_prefix_cache: bool,
        /// Prompt tail recomputed after a hit.
        prefix_replay_tokens: i32,
        /// In-forward State checkpoints.
        state_checkpoint_in_forward: bool,
        /// P role: drop short prompt-end checkpoints.
        drop_short_prompt_end_checkpoints: bool,
        /// Demote superseded State checkpoints.
        demote_superseded_state_checkpoints: bool,
        /// Checkpoint retention, in requests (at most one; unset means
        /// `16 * max_batch_size`).
        checkpoint_retention_requests: Vec<i64>,
        /// Checkpoints ranked as the newest within this distance.
        checkpoint_retention_leaf_distance: i32,
        /// P role: room a chunk makes for whole prompts.
        prefill_chunk_yield_tokens: i32,
    }

    unsafe extern "C++" {
        include!("ts-scheduler/cxx/facade.h");

        #[namespace = "tokenspeed"]
        type Scheduler;
        #[namespace = "tokenspeed"]
        type ExecutionPlan;

        /// A scheduler for `config` (local change: no Python).
        fn new_scheduler(config: &SchedulerConfig) -> Result<UniquePtr<Scheduler>>;

        fn submit_requests(scheduler: Pin<&mut Scheduler>, specs: &[RequestSpec]) -> Result<()>;
        fn next_execution_plan(
            scheduler: Pin<&mut Scheduler>,
            allow_prefill: bool,
            apply_prefill_watermark: bool,
        ) -> UniquePtr<ExecutionPlan>;
        fn advance(scheduler: Pin<&mut Scheduler>, events: &[ForwardEvent]) -> Result<()>;
        fn advance_head(
            scheduler: Pin<&mut Scheduler>,
            ticks: &[StorageTickView],
            cancellations: &[StorageCancellationView],
            done: &[StorageDoneView],
            cache_events: &[CacheEvent],
        ) -> Result<()>;
        fn advance_peer(
            scheduler: Pin<&mut Scheduler>,
            now_us: i64,
            events: &[PeerEventView],
        ) -> Result<()>;
        fn take_peer_lookups(scheduler: Pin<&mut Scheduler>) -> Vec<PeerLookupView>;
        fn answer_peer_lookup(scheduler: &Scheduler, lookup: &PeerEventView) -> PeerAnswerView;
        fn peer_pages_match(
            scheduler: &Scheduler,
            lookup: &PeerEventView,
            num_tokens: i32,
            pages: &[PeerPageView],
        ) -> bool;
        fn peer_lease_held(scheduler: &Scheduler, lease: &PeerLeaseView) -> bool;
        fn plan_calls(scheduler: &Scheduler) -> i64;
        fn take_peer_pin_samples(scheduler: Pin<&mut Scheduler>) -> Vec<PinSampleView>;
        fn peer_stats(scheduler: &Scheduler) -> PeerStatsView;
        fn demote_sessions(
            scheduler: Pin<&mut Scheduler>,
            session_ids: &[String],
            ended: bool,
        ) -> usize;
        fn demote_session(scheduler: Pin<&mut Scheduler>, session_id: &str, ended: bool) -> usize;
        fn demote_cache_groups(
            scheduler: Pin<&mut Scheduler>,
            cache_group_ids: &[String],
            ended: bool,
        ) -> usize;
        fn admission_snapshot(scheduler: &Scheduler, token_step: i32) -> AdmissionSnapshot;
        fn shared_prefix_storage_enabled(scheduler: &Scheduler) -> bool;
        fn shared_prefix_publication(
            scheduler: &Scheduler,
            input_ids: &[i32],
            max_prefix_tokens: i32,
        ) -> Result<SharedPrefixPublication>;
        fn sizes(scheduler: &Scheduler) -> SchedulerSizes;
        fn active_lcm_blocks(scheduler: &Scheduler) -> i32;
        fn probe_prefill_gate(scheduler: &Scheduler) -> PrefillGateProbe;
        fn cache_group_pages(scheduler: &Scheduler, group_id: &str) -> CacheGroupPages;
        #[namespace = "tokenspeed"]
        type KvEventBatch;
        fn drain_kv_events(scheduler: Pin<&mut Scheduler>) -> UniquePtr<KvEventBatch>;
        fn make_kv_event_batch(events: &[KvEventView]) -> UniquePtr<KvEventBatch>;
        fn kv_event_batch_size(batch: &KvEventBatch) -> usize;
        fn kv_event_batch_bytes(batch: &KvEventBatch) -> usize;
        fn kv_event_stored(batch: &KvEventBatch) -> &[u8];
        fn kv_event_has_parent(batch: &KvEventBatch) -> &[u8];
        fn kv_event_parents(batch: &KvEventBatch) -> &[u64];
        fn kv_event_block_sizes(batch: &KvEventBatch) -> &[i32];
        fn kv_event_hash_offsets(batch: &KvEventBatch) -> &[usize];
        fn kv_event_token_offsets(batch: &KvEventBatch) -> &[usize];
        fn kv_event_hashes(batch: &KvEventBatch) -> &[u64];
        fn kv_event_tokens(batch: &KvEventBatch) -> &[i32];
        fn kv_event_media(batch: &KvEventBatch) -> &[u8];
        fn request_token_size(scheduler: &Scheduler, request_id: &str) -> i32;
        fn can_abort_before_admission(scheduler: &Scheduler, request_id: &str) -> bool;
        fn storage_pending(scheduler: &Scheduler) -> bool;
        fn storage_current_pending(scheduler: &Scheduler) -> bool;
        fn storage_progress_pending(scheduler: &Scheduler) -> bool;
        fn storage_blocking_quarantined(scheduler: &Scheduler) -> usize;
        fn storage_non_storage_clearable(scheduler: &Scheduler) -> bool;
        fn can_prepare_storage_clear(scheduler: &Scheduler) -> bool;
        fn storage_stats(scheduler: &Scheduler) -> StorageStatsView;
        fn prefix_hit_stats(scheduler: &Scheduler) -> PrefixHitView;
        fn clear_cache(scheduler: Pin<&mut Scheduler>) -> bool;
        fn cancel_storage_backups(scheduler: Pin<&mut Scheduler>);
        fn cancel_storage_for_clear(scheduler: Pin<&mut Scheduler>);
        fn can_clear_cache_retaining_storage(scheduler: &Scheduler) -> bool;
        fn clear_cache_retaining_storage(scheduler: Pin<&mut Scheduler>) -> bool;
        fn storage_has_retained_operations(scheduler: &Scheduler) -> bool;
        fn clear_l1_cache(scheduler: Pin<&mut Scheduler>) -> bool;
        fn can_clear_cache(scheduler: &Scheduler) -> bool;
        fn max_single_request_tokens(scheduler: &Scheduler) -> i32;

        fn plan_forward_batches(plan: &ExecutionPlan) -> Vec<ForwardBatchView>;
        fn plan_completed_prompts(plan: &ExecutionPlan) -> Vec<String>;
        fn plan_needs_device(plan: &ExecutionPlan) -> bool;
        fn plan_remote_decode(plan: &ExecutionPlan) -> Vec<ForwardBatchView>;
        fn plan_remote_prefill(plan: &ExecutionPlan) -> Vec<ForwardBatchView>;
        fn plan_forward_transfer(plan: &ExecutionPlan) -> Vec<TransferBatchView>;
        fn plan_remote_decode_transfer(plan: &ExecutionPlan) -> Vec<TransferBatchView>;
        fn plan_remote_prefill_transfer(plan: &ExecutionPlan) -> Vec<TransferBatchView>;
        fn plan_aborts(plan: &ExecutionPlan) -> Vec<SchedulerAbortView>;
        fn plan_cache_ops(plan: &ExecutionPlan) -> Vec<CacheOpView>;
        fn plan_storage_ops(plan: &ExecutionPlan) -> Vec<StorageOpView>;
        fn plan_peer_fetches(plan: &ExecutionPlan) -> Vec<PeerFetchView>;

        /// Install the scheduler's profile span sink, which forwards to
        /// [`record_scheduler_span`], or remove it.
        fn set_profile_span_sink(installed: bool);
    }

    extern "Rust" {
        /// The C++ scheduler's finished spans, while the sink is installed.
        fn record_scheduler_span(name: &str, begin_ns: i64, end_ns: i64);
    }
}

pub use ffi::{
    AttnKind, CacheGroupConfig, CacheTransferPolicy, DecodeAllocationPolicy, HostWritePolicy,
    PeerConfig, Role, SchedulerConfig, StorageConfig, StoragePressure,
};
pub use ffi::{
    BlockTableView, CacheEvent, CacheEventKind, CacheGroupPages, CacheOpKind, CacheOpView,
    ForwardBatchView, ForwardEvent, ForwardEventKind, KvEventView, PeerAnswerKind, PeerAnswerView,
    PeerEventKind, PeerEventView, PeerFetchView, PeerLeaseView, PeerLookupView, PeerPageView,
    PeerStatsView, PinSampleView, PrefillGateProbe, PrefixHitView, RequestSpec, SchedulerAbortView,
    SchedulerSizes, StorageCancellationView, StorageDoneView, StorageKeyView, StorageOpKind,
    StorageOpView, StorageStatsView, StorageTickView, TransferBatchView,
};

/// What advances the scheduler at the head of a round: with L3, the agreed
/// storage clock, the cancellations and the storage completions; then the
/// Host copies' acknowledgments.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageRound {
    /// The agreed clock and permissions; `None` without L3.
    pub tick: Option<StorageTickView>,
    /// Requests cancelled since the last round, in order.
    pub cancellations: Vec<StorageCancellationView>,
    /// Storage operations every owner completed, by op id.
    pub done: Vec<StorageDoneView>,
}

impl Default for SchedulerConfig {
    /// The C++ defaults (`SchedulerConfig{}`), as a new Python
    /// `SchedulerConfig()` had them.
    fn default() -> Self {
        Self {
            prefix_granularity: 0,
            num_device_pages: 0,
            num_host_pages: 0,
            num_snapshot_pages: 0,
            max_retracted_requests: 0,
            debug_force_retraction_interval: 0,
            cache_groups: Vec::new(),
            host_group_packing: Vec::new(),
            host_write_policy: HostWritePolicy::Unspecified,
            max_scheduled_tokens: 0,
            max_kv_page_num: 0,
            max_batch_size: 0,
            max_resident_requests: 0,
            decode_input_tokens: 1,
            overlap_schedule_depth: 0,
            disable_l2_cache: false,
            enable_l3_storage: false,
            storage_config: Vec::new(),
            peer_config: Vec::new(),
            enable_kv_cache_events: false,
            enable_mixed_prefill_decode: false,
            prefill_decode_interval: 0,
            prefill_decode_min_interval: 0,
            enable_short_prefill_first: false,
            role: Role::Fused,
            decode_allocation_policy: DecodeAllocationPolicy::None,
            disable_prefix_cache: false,
            prefix_replay_tokens: 0,
            state_checkpoint_in_forward: false,
            drop_short_prompt_end_checkpoints: false,
            demote_superseded_state_checkpoints: false,
            checkpoint_retention_requests: Vec::new(),
            checkpoint_retention_leaf_distance: 0,
            prefill_chunk_yield_tokens: 0,
        }
    }
}

impl CacheGroupConfig {
    /// A group with the Python constructor's defaults
    /// (`ts.CacheGroupConfig(group_id, block_granularity, total_pages, attn_kind)`).
    pub fn new(
        group_id: &str,
        block_granularity: i32,
        total_pages: i32,
        attn_kind: AttnKind,
    ) -> Self {
        Self {
            group_id: group_id.to_owned(),
            block_granularity,
            total_pages,
            cache_blocks_per_lcm_block: 1,
            attn_kind,
            sliding_window_tokens: 0,
            sink_tokens: 0,
            replayable: false,
            transfer_policy: CacheTransferPolicy::Unspecified,
            shard_count: 1,
            checkpoint_granularity: 1,
        }
    }
}

/// The C++ scheduler, owned by Rust.
pub struct Scheduler {
    raw: cxx::UniquePtr<ffi::Scheduler>,
}

// SAFETY: the scheduler has no thread affinity; exclusive access goes through
// `&mut self`.
unsafe impl Send for Scheduler {}

impl Scheduler {
    /// A scheduler for `config`, which it validates
    /// (`SchedulerConfig::Validate`).
    pub fn new(config: &SchedulerConfig) -> Result<Self, cxx::Exception> {
        Ok(Self {
            raw: ffi::new_scheduler(config)?,
        })
    }

    fn pinned(&mut self) -> std::pin::Pin<&mut ffi::Scheduler> {
        // `new_scheduler` never returns null.
        self.raw.pin_mut()
    }

    fn get(&self) -> &ffi::Scheduler {
        &self.raw
    }

    /// Queue requests for admission. Validation errors reject the entire
    /// batch without inserting any request.
    pub fn submit_requests(&mut self, specs: &[RequestSpec]) -> Result<(), cxx::Exception> {
        let _span = profile::span("Scheduler::submit_requests");
        ffi::submit_requests(self.pinned(), specs)
    }

    /// Plan the next round. `allow_prefill` gates the fused role's prefill
    /// work; `apply_prefill_watermark` checks pressure before new admissions
    /// when delay is enabled. Resident chunks ignore pressure, and PD roles
    /// ignore both options (see `docs/design/prefill-delay.md`).
    pub fn next_execution_plan(
        &mut self,
        allow_prefill: bool,
        apply_prefill_watermark: bool,
    ) -> ExecutionPlan {
        let _span = profile::span("Scheduler::next_execution_plan");
        ExecutionPlan(ffi::next_execution_plan(
            self.pinned(),
            allow_prefill,
            apply_prefill_watermark,
        ))
    }

    /// Feed forward results back. Fails, applying none of `events`' later
    /// entries, on an event the request's state does not allow.
    pub fn advance(&mut self, events: &[ForwardEvent]) -> Result<(), cxx::Exception> {
        let _span = profile::span("Scheduler::advance");
        ffi::advance(self.pinned(), events)
    }

    /// Feed the round head's storage events and cache-op acknowledgments
    /// back, as one event batch.
    pub fn advance_head(
        &mut self,
        storage: &StorageRound,
        cache_events: &[CacheEvent],
    ) -> Result<(), cxx::Exception> {
        let _span = profile::span("Scheduler::advance_head");
        let ticks: &[StorageTickView] = storage.tick.as_slice();
        ffi::advance_head(
            self.pinned(),
            ticks,
            &storage.cancellations,
            &storage.done,
            cache_events,
        )
    }

    /// Feed the round head's peer events back: the agreed peer clock, then
    /// the events in the order the replica agreed on (peer prefix sharing,
    /// `docs/rfcs/0004-peer-prefix-sharing.md`).
    pub fn advance_peer(
        &mut self,
        now_us: i64,
        events: &[PeerEventView],
    ) -> Result<(), cxx::Exception> {
        let _span = profile::span("Scheduler::advance_peer");
        ffi::advance_peer(self.pinned(), now_us, events)
    }

    /// A reader's lookups since the last take, to send to their holders.
    pub fn take_peer_lookups(&mut self) -> Vec<PeerLookupView> {
        ffi::take_peer_lookups(self.pinned())
    }

    /// A holder's answer to `lookup` (a [`PeerEventKind::Lookup`] event),
    /// read from the cache as it stands; it changes nothing.
    pub fn answer_peer_lookup(&self, lookup: &PeerEventView) -> PeerAnswerView {
        ffi::answer_peer_lookup(self.get(), lookup)
    }

    /// Whether `lookup`'s prompt, up to `num_tokens`, still resolves to
    /// exactly `pages`.
    pub fn peer_pages_match(
        &self,
        lookup: &PeerEventView,
        num_tokens: i32,
        pages: &[PeerPageView],
    ) -> bool {
        ffi::peer_pages_match(self.get(), lookup, num_tokens, pages)
    }

    /// Whether `lease`'s pin holds its pages now.
    pub fn peer_lease_held(&self, lease: &PeerLeaseView) -> bool {
        ffi::peer_lease_held(self.get(), lease)
    }

    /// Plans built so far: no cache entry leaves between two plans.
    pub fn plan_calls(&self) -> i64 {
        ffi::plan_calls(self.get())
    }

    /// Drain hard pins released or expired since the last sample.
    pub fn take_peer_pin_samples(&mut self) -> Vec<PinSampleView> {
        ffi::take_peer_pin_samples(self.pinned())
    }

    /// Current holder and reader state.
    pub fn peer_stats(&self) -> PeerStatsView {
        ffi::peer_stats(self.get())
    }

    /// Apply one batch with a single scan of each cache index.
    pub fn demote_sessions(&mut self, session_ids: &[String], ended: bool) -> usize {
        ffi::demote_sessions(self.pinned(), session_ids, ended)
    }

    /// Lower only these groups' exclusive cache entries; never invalidates active blocks.
    pub fn demote_cache_groups(&mut self, cache_group_ids: &[String], ended: bool) -> usize {
        ffi::demote_cache_groups(self.pinned(), cache_group_ids, ended)
    }

    /// Lower only this session's exclusive cache entries in the eviction order.
    pub fn demote_session(&mut self, session_id: &str, ended: bool) -> usize {
        ffi::demote_session(self.pinned(), session_id, ended)
    }

    /// Whether this rank has the complete prefix publication path configured.
    pub fn shared_prefix_storage_enabled(&self) -> bool {
        ffi::shared_prefix_storage_enabled(self.get())
    }

    /// Query exact prefix receipts without waiting or acquiring cache references.
    pub fn shared_prefix_publication(
        &self,
        input_ids: &[i32],
        max_prefix_tokens: i32,
    ) -> Result<ffi::SharedPrefixPublication, cxx::Exception> {
        ffi::shared_prefix_publication(self.get(), input_ids, max_prefix_tokens)
    }

    /// Poll native capacity; token_step must be positive.
    pub fn admission_snapshot(&self, token_step: i32) -> ffi::AdmissionSnapshot {
        ffi::admission_snapshot(self.get(), token_step)
    }

    /// Request and physical block counts: a pass over the requests per
    /// state, and the empty-block count, which the pool keeps.
    pub fn sizes(&self) -> SchedulerSizes {
        let _span = profile::span("Scheduler::sizes");
        ffi::sizes(self.get())
    }

    /// Distinct LCM blocks held by running requests' block tables. The
    /// tables keep the count as they change, so reading it walks nothing.
    pub fn active_lcm_blocks(&self) -> i32 {
        let _span = profile::span("Scheduler::active_lcm_blocks");
        ffi::active_lcm_blocks(self.get())
    }

    /// What the prefill-delay vote should publish for this rank.
    pub fn probe_prefill_gate(&self) -> PrefillGateProbe {
        let _span = profile::span("Scheduler::probe_prefill_gate");
        ffi::probe_prefill_gate(self.get())
    }

    /// One cache group's page counts.
    pub fn cache_group_pages(&self, group_id: &str) -> CacheGroupPages {
        ffi::cache_group_pages(self.get(), group_id)
    }

    /// The request's token count, or a negative value for a request the
    /// scheduler does not hold.
    pub fn request_token_size(&self, request_id: &str) -> i32 {
        ffi::request_token_size(self.get(), request_id)
    }

    /// Whether the request holds no pages yet, so an abort can finish it
    /// without the forward or PD completion fence.
    pub fn can_abort_before_admission(&self, request_id: &str) -> bool {
        ffi::can_abort_before_admission(self.get(), request_id)
    }

    /// Whether storage operations are in flight.
    pub fn storage_pending(&self) -> bool {
        ffi::storage_pending(self.get())
    }

    /// Current-generation tickets remain, including unknown retirement.
    pub fn storage_current_pending(&self) -> bool {
        ffi::storage_current_pending(self.get())
    }

    /// Current storage work can still advance through completion or deadlines.
    /// Retained and terminal-unknown tickets keep their resources but do not count.
    pub fn storage_progress_pending(&self) -> bool {
        ffi::storage_progress_pending(self.get())
    }

    /// Current-generation quarantined tickets blocking new storage work.
    pub fn storage_blocking_quarantined(&self) -> usize {
        ffi::storage_blocking_quarantined(self.get())
    }

    /// Ordinary indexed-pin preflight after storage references drain.
    pub fn storage_non_storage_clearable(&self) -> bool {
        ffi::storage_non_storage_clearable(self.get())
    }

    /// Ordinary clear preparation, discounting only real storage pins on
    /// indexed Host entries. Recovery requires its separate exact preflight.
    pub fn can_prepare_storage_clear(&self) -> bool {
        ffi::can_prepare_storage_clear(self.get())
    }

    /// The scheduler's storage observations.
    pub fn storage_stats(&self) -> StorageStatsView {
        ffi::storage_stats(self.get())
    }

    /// Cumulative prefix-cache hits by tier.
    pub fn prefix_hit_stats(&self) -> PrefixHitView {
        ffi::prefix_hit_stats(self.get())
    }

    /// The prefix-cache mutations since the last drain, in order; empty
    /// unless the scheduler was configured to record them.
    pub fn drain_kv_events(&mut self) -> KvEventBatch {
        let _span = profile::span("Scheduler::drain_kv_events");
        KvEventBatch(ffi::drain_kv_events(self.pinned()))
    }

    /// Drop the Device L1 and Host L2 prefix indexes (the public flush).
    /// Refused (`false`) while cache ops are in flight, entries are pinned or
    /// a request is suspended with an image.
    pub fn clear_cache(&mut self) -> bool {
        ffi::clear_cache(self.pinned())
    }

    /// Abandon best-effort PUTs before a flush. The next plan carries any
    /// runtime cancellations; dispatched sources stay pinned until retired.
    pub fn cancel_storage_backups(&mut self) {
        ffi::cancel_storage_backups(self.pinned());
    }

    /// After replica-agreed non-storage preflight, detach request storage
    /// leases and backups so healthy work can drain without attached holds.
    pub fn cancel_storage_for_clear(&mut self) {
        ffi::cancel_storage_for_clear(self.pinned());
    }

    /// Whether a full clear may retain only the storage tickets' Host blocks.
    /// Other cache pins, Device transfers and suspended requests still refuse.
    pub fn can_clear_cache_retaining_storage(&self) -> bool {
        ffi::can_clear_cache_retaining_storage(self.get())
    }

    /// Clear cache indexes while preserving detached old storage references.
    /// The runtime must move subsequent work to a fresh cache generation.
    pub fn clear_cache_retaining_storage(&mut self) -> bool {
        ffi::clear_cache_retaining_storage(self.pinned())
    }

    /// Old storage references survived a clear and still consume capacity.
    pub fn storage_has_retained_operations(&self) -> bool {
        ffi::storage_has_retained_operations(self.get())
    }

    /// Drop the Device L1 prefix index only, under the same refusals.
    pub fn clear_l1_cache(&mut self) -> bool {
        ffi::clear_l1_cache(self.pinned())
    }

    /// Whether current references permit a full clear, without cancelling
    /// backups or changing any state.
    pub fn can_clear_cache(&self) -> bool {
        ffi::can_clear_cache(self.get())
    }

    /// The most tokens one request can hold in the cache.
    pub fn max_single_request_tokens(&self) -> i32 {
        ffi::max_single_request_tokens(self.get())
    }
}

/// An owned, immutable cache-event snapshot in contiguous native columns.
/// It has no reference to a request, scheduler, or cache allocation and may be
/// moved to the publisher for encoding and destruction without holding the GIL.
/// A null native pointer is the allocation-free empty batch.
pub struct KvEventBatch(cxx::UniquePtr<ffi::KvEventBatch>);

impl Default for KvEventBatch {
    fn default() -> Self {
        Self(cxx::UniquePtr::null())
    }
}

// SAFETY: this uniquely owned snapshot contains only vectors of scalar data.
// Native mutation is not exposed, and no scheduler/Python/Device pointer is held.
unsafe impl Send for KvEventBatch {}

/// One borrowed row; its slices live as long as the batch that owns them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvEvent<'a> {
    /// A stored boundary, otherwise a removal.
    pub stored: bool,
    /// Block hashes, including all hashes in a compatible multi-hash event.
    pub block_hashes: &'a [u64],
    /// Whether the parent hash is present (zero itself is a valid hash).
    pub has_parent: bool,
    /// The parent when `has_parent` is true.
    pub parent_block_hash: u64,
    /// Token ids carried by a store.
    pub token_ids: &'a [i32],
    /// Tokens in a full block.
    pub block_size: i32,
    /// The memory the event concerns.
    pub medium: KvEventMedium,
}

/// The memory a KV event concerns (`tokenspeed::KvEventMedium`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KvEventMedium {
    /// The GPU cache.
    Device,
    /// The pinned Host cache (Host L2).
    Host,
}
impl KvEventBatch {
    /// Copy independent event rows into an owned batch, preserving wire fields.
    /// Serving receives the already-flat native snapshot from `drain_kv_events`.
    ///
    /// Panics if an absent parent carries a hash, or a removal carries store
    /// fields that the wire cannot represent.
    pub fn from_events(events: &[KvEventView]) -> Self {
        for event in events {
            assert!(
                event.has_parent || event.parent_block_hash == 0,
                "an absent parent must not carry a hash"
            );
            assert!(
                event.stored
                    || (!event.has_parent && event.token_ids.is_empty() && event.block_size == 0),
                "a removal must not carry a store payload"
            );
        }
        Self(ffi::make_kv_event_batch(events))
    }
    /// Number of events in this snapshot.
    pub fn len(&self) -> usize {
        self.0.as_ref().map_or(0, ffi::kv_event_batch_size)
    }
    /// Whether this snapshot has no events.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Logical column bytes; allocated capacity and allocator metadata are excluded.
    pub fn byte_size(&self) -> usize {
        self.0.as_ref().map_or(0, ffi::kv_event_batch_bytes)
    }
    /// Iterate without allocating per-row vectors or copying token/hash data.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = KvEvent<'_>> {
        let columns = self.0.as_ref();
        let stored = columns.map_or(&[][..], ffi::kv_event_stored);
        let parents = columns.map_or(&[][..], ffi::kv_event_parents);
        let has_parent = columns.map_or(&[][..], ffi::kv_event_has_parent);
        let block_sizes = columns.map_or(&[][..], ffi::kv_event_block_sizes);
        let hash_offsets = columns.map_or(&[][..], ffi::kv_event_hash_offsets);
        let token_offsets = columns.map_or(&[][..], ffi::kv_event_token_offsets);
        let hashes = columns.map_or(&[][..], ffi::kv_event_hashes);
        let tokens = columns.map_or(&[][..], ffi::kv_event_tokens);
        let media = columns.map_or(&[][..], ffi::kv_event_media);
        (0..stored.len()).map(move |i| KvEvent {
            stored: stored[i] != 0,
            block_hashes: &hashes[hash_offsets[i]..hash_offsets[i + 1]],
            has_parent: has_parent[i] != 0,
            parent_block_hash: parents[i],
            token_ids: &tokens[token_offsets[i]..token_offsets[i + 1]],
            block_size: block_sizes[i],
            medium: if media[i] == 0 {
                KvEventMedium::Device
            } else {
                KvEventMedium::Host
            },
        })
    }
}
impl std::fmt::Debug for KvEventBatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

/// One round's plan.
pub struct ExecutionPlan(cxx::UniquePtr<ffi::ExecutionPlan>);

// SAFETY: a plan is plain data with no thread affinity.
unsafe impl Send for ExecutionPlan {}

impl ExecutionPlan {
    /// The model batches, in plan order.
    pub fn forward_batches(&self) -> Vec<ForwardBatchView> {
        let _span = profile::span("ExecutionPlan::forward_batches");
        ffi::plan_forward_batches(&self.0)
    }

    /// The requests whose prompt's last chunk the plan's batches carry
    /// (`ForwardBatch::CompletesPrompt`).
    pub fn completed_prompts(&self) -> Vec<String> {
        ffi::plan_completed_prompts(&self.0)
    }

    /// Whether the data plane has anything to do for this plan: a batch,
    /// a Host copy (cache op), pages to zero or copy, or a remote stream.
    /// Storage operations are the L3 executor's, not the data plane's.
    pub fn needs_device(&self) -> bool {
        ffi::plan_needs_device(&self.0)
    }

    /// P role: the prompts whose KV goes to their decode node now.
    pub fn remote_decode(&self) -> Option<ForwardBatchView> {
        ffi::plan_remote_decode(&self.0).into_iter().next()
    }

    /// D role: the prompts whose pages were admitted for their prefill
    /// node's KV.
    pub fn remote_prefill(&self) -> Option<ForwardBatchView> {
        ffi::plan_remote_prefill(&self.0).into_iter().next()
    }

    /// The first model batch, with what a PD transfer reads off it (the P
    /// role's layerwise streaming).
    pub fn forward_transfer(&self) -> Option<TransferBatchView> {
        ffi::plan_forward_transfer(&self.0).into_iter().next()
    }

    /// [`ExecutionPlan::remote_decode`], with what a PD transfer reads off
    /// it.
    pub fn remote_decode_transfer(&self) -> Option<TransferBatchView> {
        ffi::plan_remote_decode_transfer(&self.0).into_iter().next()
    }

    /// [`ExecutionPlan::remote_prefill`], with what a PD transfer reads off
    /// it.
    pub fn remote_prefill_transfer(&self) -> Option<TransferBatchView> {
        ffi::plan_remote_prefill_transfer(&self.0)
            .into_iter()
            .next()
    }

    /// Requests the scheduler finished while planning.
    pub fn aborts(&self) -> Vec<SchedulerAbortView> {
        ffi::plan_aborts(&self.0)
    }

    /// The cache ops the plan puts in flight, in plan order.
    pub fn cache_ops(&self) -> Vec<CacheOpView> {
        let _span = profile::span("ExecutionPlan::cache_ops");
        ffi::plan_cache_ops(&self.0)
    }

    /// The storage operations the plan starts, in plan order; the data plane
    /// runs them on the cache owners' storage executors.
    pub fn storage_ops(&self) -> Vec<StorageOpView> {
        ffi::plan_storage_ops(&self.0)
    }

    /// The peer prefix landings the plan admitted, in plan order.
    pub fn peer_fetches(&self) -> Vec<PeerFetchView> {
        ffi::plan_peer_fetches(&self.0)
    }
}
