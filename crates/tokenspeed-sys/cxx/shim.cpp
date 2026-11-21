// The C interface of `shim.h` over `tokenspeed::Scheduler`.
//
// Nothing thrown may cross into Rust: every entry point catches all
// exceptions. The scheduler's `FatalCheck`s are not exceptions: they abort
// the process on a broken internal invariant, as upstream intends; the Rust
// side keeps caller mistakes (duplicate ids, events for unknown requests)
// from reaching the scheduler at all.

#include "shim.h"

#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "openssl/sha.h"
#include "spdlog/spdlog.h"
#include "scheduler/execution_event.h"
#include "scheduler/execution_plan.h"
#include "scheduler/scheduler.h"
#include "scheduler/types.h"

namespace {

using tokenspeed::AttnKind;
using tokenspeed::CacheGroupConfig;
using tokenspeed::ExecutionPlan;
using tokenspeed::ForwardBatch;
using tokenspeed::Scheduler;
using tokenspeed::SchedulerConfig;

constexpr const char* kKvGroup = "full_attention";
constexpr const char* kStateGroup = "linear_attention";

void SetError(char* error, std::size_t len, const char* what) {
    if (error == nullptr || len == 0) return;
    std::strncpy(error, what, len - 1);
    error[len - 1] = '\0';
}

// Runs `body`; turns whatever it throws into status 1 and a message.
template <typename Body>
int Guard(char* error, std::size_t len, Body&& body) {
    try {
        body();
        return 0;
    } catch (const std::exception& e) {
        SetError(error, len, e.what());
    } catch (...) {
        SetError(error, len, "unknown C++ exception");
    }
    return 1;
}

// A plan, flattened into rows that own their strings.
struct Plan {
    ExecutionPlan plan;
    std::vector<std::string> ids;
    std::vector<ts_row> rows;
    std::vector<ts_abort> aborts;
};

// Rejects what the executor has no counterpart for (the settings of
// `ts_new` never produce it).
void CheckSupported(const ExecutionPlan& plan) {
    for (const auto& [group, pairs] : plan.pages_to_copy) {
        if (!pairs.empty()) throw std::runtime_error("unsupported plan: block copies in group " + group);
    }
    if (plan.remote_decode || plan.remote_prefill || !plan.peer_fetches.empty()) {
        throw std::runtime_error("unsupported plan: disaggregated or peer work");
    }
    for (const auto& operation : plan.Operations()) {
        if (std::holds_alternative<tokenspeed::CacheOperation>(operation)) {
            throw std::runtime_error("unsupported plan: a cache operation");
        }
    }
}

}  // namespace

extern "C" int ts_new(const ts_config* config, void** scheduler, char* error, std::size_t error_len) {
    return Guard(error, error_len, [&] {
        *scheduler = nullptr;
        if (config->slots <= 0 || config->max_len <= 0) throw std::invalid_argument("slots and max_len must be > 0");
        SchedulerConfig cfg{};
        // One block per request: a request's KV block is its whole history.
        cfg.prefix_granularity = config->max_len;
        // The null page, then per request one KV block and up to three state
        // blocks (input, live and the one a chunk rotates in).
        cfg.device_allocator.total_pages = 1 + config->slots * 4;
        cfg.host_allocator.total_pages = 0;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 0;
        cfg.max_scheduled_tokens = config->max_scheduled_tokens;
        cfg.max_batch_size = config->slots;
        cfg.max_resident_requests = config->slots;
        cfg.overlap_schedule_depth = 0;
        cfg.enable_mixed_prefill_decode = false;
        CacheGroupConfig kv{};
        kv.group_id = kKvGroup;
        kv.block_granularity = config->max_len;
        kv.total_pages = cfg.device_allocator.total_pages;
        kv.attn_kind = AttnKind::kFull;
        CacheGroupConfig state{};
        state.group_id = kStateGroup;
        state.block_granularity = 0;
        state.total_pages = cfg.device_allocator.total_pages;
        state.attn_kind = AttnKind::kState;
        cfg.cache_groups = {kv, state};
        *scheduler = new Scheduler(std::move(cfg));
    });
}

extern "C" void ts_free(void* scheduler) {
    try {
        delete static_cast<Scheduler*>(scheduler);
    } catch (...) {
        // A destructor that throws would leak; nothing else is left to do.
    }
}

extern "C" int ts_submit(void* scheduler, const char* id, const std::int32_t* tokens, std::size_t count,
                         std::int32_t max_new, char* error, std::size_t error_len) {
    return Guard(error, error_len, [&] {
        tokenspeed::RequestSpec spec;
        spec.request_id = id;
        spec.tokens.assign(tokens, tokens + count);
        spec.max_new_tokens = max_new;
        static_cast<Scheduler*>(scheduler)->SubmitRequests({spec});
    });
}

extern "C" int ts_plan(void* scheduler, void** plan, char* error, std::size_t error_len) {
    return Guard(error, error_len, [&] {
        *plan = nullptr;
        auto owned = std::make_unique<Plan>(Plan{
            static_cast<Scheduler*>(scheduler)->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false}),
            {},
            {},
            {},
        });
        CheckSupported(owned->plan);
        for (const auto& operation : owned->plan.Operations()) {
            const auto& batch = std::get<ForwardBatch>(operation);
            const auto tables = batch.BlockTables();
            const auto kv = tables.find(kKvGroup);
            std::size_t decode = 0;
            for (std::size_t r = 0; r < batch.request_ids.size(); ++r) {
                const bool extend = r < batch.NumExtends();
                if (extend && (batch.extend_replay_lens[r] != 0 || batch.extend_state_checkpoint_lens[r] != 0 ||
                               batch.state_prefix_cached[r])) {
                    throw std::runtime_error("unsupported plan: replay or state checkpoint in a chunk");
                }
                if (!extend) {
                    // The fused role leaves the input token to the executor.
                    if (batch.decode_input_ids[decode] != -1 || !batch.spec_candidate_ids[decode].empty()) {
                        throw std::runtime_error("unsupported plan: an explicit decode token");
                    }
                    ++decode;
                }
                ts_row row{};
                row.pool = batch.request_pool_indices[r];
                row.start = extend ? batch.extend_prefix_lens[r] : batch.prefill_lengths[r];
                row.count = batch.input_lengths[r];
                row.prompt_len = batch.prefill_lengths[r];
                row.extend = extend;
                row.completes = extend && batch.CompletesPrompt(r);
                if (kv != tables.end()) {
                    for (const std::int32_t block : kv->second[r]) {
                        if (block > 0) {
                            if (row.kv_blocks == 0) row.kv_block = block;
                            ++row.kv_blocks;
                        }
                    }
                }
                owned->ids.push_back(batch.request_ids[r]);
                owned->rows.push_back(row);
            }
        }
        // The strings are in place now: point the rows at them.
        for (std::size_t r = 0; r < owned->rows.size(); ++r) owned->rows[r].id = owned->ids[r].c_str();
        for (const auto& abort : owned->plan.aborts) {
            owned->aborts.push_back(ts_abort{abort.request_id.c_str(), abort.detail.c_str()});
        }
        *plan = owned.release();
    });
}

extern "C" std::size_t ts_plan_rows(const void* plan, const ts_row** rows) {
    const auto* owned = static_cast<const Plan*>(plan);
    *rows = owned->rows.data();
    return owned->rows.size();
}

extern "C" std::size_t ts_plan_aborts(const void* plan, const ts_abort** aborts) {
    const auto* owned = static_cast<const Plan*>(plan);
    *aborts = owned->aborts.data();
    return owned->aborts.size();
}

extern "C" void ts_plan_free(void* plan) { delete static_cast<Plan*>(plan); }

extern "C" int ts_advance(void* scheduler, const ts_event* events, std::size_t count, char* error,
                          std::size_t error_len) {
    return Guard(error, error_len, [&] {
        tokenspeed::ExecutionEvent batch;
        for (std::size_t i = 0; i < count; ++i) {
            const ts_event& event = events[i];
            switch (event.kind) {
                case 0: {
                    std::vector<std::int32_t> tokens;
                    if (event.token >= 0) tokens.push_back(event.token);
                    batch.With(tokenspeed::forward::ExtendResult{.request_id = event.id, .tokens = std::move(tokens)});
                    break;
                }
                case 1:
                    batch.With(tokenspeed::forward::Finish{.request_id = event.id});
                    break;
                case 2:
                    batch.With(tokenspeed::forward::Abort{.request_id = event.id});
                    break;
                default:
                    throw std::invalid_argument("unknown event kind");
            }
        }
        static_cast<Scheduler*>(scheduler)->Advance(batch);
    });
}

extern "C" int ts_sha256(const void* data, std::size_t size, unsigned char* digest) {
    SHA256_CTX ctx;
    SHA256_Init(&ctx);
    SHA256_Update(&ctx, data, size);
    SHA256_Final(digest, &ctx);
    return 0;
}

namespace {
enum class SampleKind { kFirst = 3 };
struct Opaque {};
}  // namespace

extern "C" std::size_t ts_log_format_sample(char* out, std::size_t len) {
    try {
        const std::string line = fmt::format("int {} str {:>8} {{literal}} double {} enum {} opaque {} missing {}", 42,
                                             std::string("text"), 2.5, SampleKind::kFirst, Opaque{});
        if (len == 0) return 0;
        std::strncpy(out, line.c_str(), len - 1);
        out[len - 1] = '\0';
        return line.size() + 1;
    } catch (...) {
        return 0;
    }
}
