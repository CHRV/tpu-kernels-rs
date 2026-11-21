// The C interface of the vendored TokenSpeed scheduler (`src/lib.rs` is its
// only caller). Plain values cross it; every C++ exception is caught on this
// side and returned as a non-zero status with a message.
#pragma once

#include <cstddef>
#include <cstdint>

extern "C" {

// The scheduler's sizes. One KV block covers a whole request (`max_len`
// tokens), so a request's block never changes; prefix caching, the host
// tiers, retraction and overlap are off.
struct ts_config {
    std::int32_t slots;
    std::int32_t max_len;
    std::int32_t max_scheduled_tokens;
};

// One row of a round's forward batch.
struct ts_row {
    const char* id;
    std::int32_t pool;          // request pool index, 1..=slots
    std::int32_t start;         // extend rows: prompt tokens before this chunk
    std::int32_t count;         // tokens this row feeds
    std::int32_t prompt_len;    // the request's prompt length
    std::int32_t kv_block;      // first real block of the full-attention table, or 0
    std::int32_t kv_blocks;     // real blocks in that table
    std::uint8_t extend;        // a prompt chunk (else one decode step)
    std::uint8_t completes;     // the chunk ends the prompt
};

// A request the scheduler gave up on while planning.
struct ts_abort {
    const char* id;
    const char* detail;
};

// What the executor reports back.
struct ts_event {
    const char* id;
    std::int32_t kind;   // 0: a forward result, 1: finish, 2: abort
    std::int32_t token;  // a result's sampled token, -1 for none
};

// Status: 0 on success; otherwise the message is in `error` (NUL-terminated,
// truncated to `error_len`).
int ts_new(const ts_config* config, void** scheduler, char* error, std::size_t error_len);
void ts_free(void* scheduler);
int ts_submit(void* scheduler, const char* id, const std::int32_t* tokens, std::size_t count,
              std::int32_t max_new, char* error, std::size_t error_len);
int ts_plan(void* scheduler, void** plan, char* error, std::size_t error_len);
std::size_t ts_plan_rows(const void* plan, const ts_row** rows);
std::size_t ts_plan_aborts(const void* plan, const ts_abort** aborts);
void ts_plan_free(void* plan);
int ts_advance(void* scheduler, const ts_event* events, std::size_t count, char* error, std::size_t error_len);
int ts_sha256(const void* data, std::size_t size, unsigned char* digest);
// A fixed sample through the log formatter (`include/spdlog/spdlog.h`), for
// its test; returns the length written, NUL included.
std::size_t ts_log_format_sample(char* out, std::size_t len);
}
