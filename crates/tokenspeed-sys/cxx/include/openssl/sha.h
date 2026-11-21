// SHA-256 in place of OpenSSL's, for the scheduler's prefix hasher
// (`cache/prefix/prefix_hasher.h`), so that the build needs no libcrypto.
//
// Only the one-shot API the hasher calls. The functions are C++ (mangled
// names), so they never clash with a real libcrypto linked into the same
// binary.
#pragma once

#include <cstddef>
#include <cstdint>

#define SHA256_DIGEST_LENGTH 32

struct SHA256_CTX {
    std::uint32_t state[8];
    std::uint64_t length;  // bytes absorbed
    unsigned char block[64];
    std::size_t used;  // bytes of `block` filled
};

int SHA256_Init(SHA256_CTX* ctx);
int SHA256_Update(SHA256_CTX* ctx, const void* data, std::size_t size);
int SHA256_Final(unsigned char* digest, SHA256_CTX* ctx);
