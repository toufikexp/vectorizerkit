// HashingVectorizer counting: scikit-learn's FeatureHasher on the analyzer's
// features, with the same hash, column and sign.
//
// Each feature's UTF-8 bytes are hashed with MurmurHash3_x86_32, seed 0, read
// as a signed 32-bit value h (sklearn.utils.murmurhash3_32). The column is
// abs(h) % n_features, except for h == -2**31, where it is
// (2**31 - 1 - (n_features - 1)) % n_features; with alternate_sign the
// value is -1 for h < 0 and +1 otherwise. FeatureHasher then sums the values
// of equal columns within a row (csr sum_duplicates), keeping explicit zeros
// and sorting columns; that is what each row here holds, as exact integers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "analyze.hpp"

namespace vectorizerkit {

inline uint32_t rotl32(uint32_t x, int r) { return (x << r) | (x >> (32 - r)); }

// MurmurHash3_x86_32 (Austin Appleby's reference, as vendored by scikit-learn,
// which reads blocks in native byte order).
inline int32_t murmurhash3_32(const char *key, size_t len_, uint32_t seed) {
    const uint8_t *data = reinterpret_cast<const uint8_t *>(key);
    const int len = static_cast<int>(len_);
    const int nblocks = len / 4;
    uint32_t h1 = seed;
    const uint32_t c1 = 0xcc9e2d51, c2 = 0x1b873593;
    for (int i = 0; i < nblocks; ++i) {
        uint32_t k1;
        std::memcpy(&k1, data + 4 * i, 4);
        k1 *= c1;
        k1 = rotl32(k1, 15);
        k1 *= c2;
        h1 ^= k1;
        h1 = rotl32(h1, 13);
        h1 = h1 * 5 + 0xe6546b64;
    }
    const uint8_t *tail = data + nblocks * 4;
    uint32_t k1 = 0;
    switch (len & 3) {
        case 3:
            k1 ^= uint32_t(tail[2]) << 16;
            [[fallthrough]];
        case 2:
            k1 ^= uint32_t(tail[1]) << 8;
            [[fallthrough]];
        case 1:
            k1 ^= tail[0];
            k1 *= c1;
            k1 = rotl32(k1, 15);
            k1 *= c2;
            h1 ^= k1;
    }
    h1 ^= static_cast<uint32_t>(len);
    h1 ^= h1 >> 16;
    h1 *= 0x85ebca6b;
    h1 ^= h1 >> 13;
    h1 *= 0xc2b2ae35;
    h1 ^= h1 >> 16;
    int32_t out;
    std::memcpy(&out, &h1, 4);
    return out;
}

struct HashParams {
    AnalyzerSpec analyzer;
    int64_t n_features = 1 << 20;  // in [1, 2**31 - 1]
    bool alternate_sign = true;
};

// Rows of one contiguous chunk of documents.
struct HashChunk {
    std::vector<int32_t> indices;
    std::vector<int32_t> values;  // summed signs (counts without alternate_sign)
    std::vector<uint32_t> nnz;    // per document
    uint64_t max_hits = 0;        // most features summed into one entry
};

inline void hash_chunk(const HashParams &p, const std::string_view *docs, size_t n_docs,
                       HashChunk &out) {
    Analyzer an(p.analyzer);
    const int64_t nf = p.n_features;
    const int32_t int_min_col =
        static_cast<int32_t>((int64_t(2147483647) - (nf - 1)) % nf);
    // One key per feature occurrence: column above, sign bit below, so that
    // sorting groups equal columns.
    std::vector<uint64_t> hits;
    out.nnz.reserve(n_docs);
    for (size_t d = 0; d < n_docs; ++d) {
        hits.clear();
        an.run(docs[d], [&](std::string_view f) {
            const int32_t h = murmurhash3_32(f.data(), f.size(), 0);
            int64_t col;
            if (h == INT32_MIN)
                col = int_min_col;
            else
                col = (h < 0 ? -int64_t(h) : int64_t(h)) % nf;
            const uint64_t neg = (p.alternate_sign && h < 0) ? 1 : 0;
            hits.push_back((uint64_t(col) << 1) | neg);
        });
        std::sort(hits.begin(), hits.end());
        const size_t before = out.indices.size();
        for (size_t i = 0; i < hits.size();) {
            const uint64_t col = hits[i] >> 1;
            size_t j = i;
            int64_t sum = 0;
            while (j < hits.size() && (hits[j] >> 1) == col) {
                sum += (hits[j] & 1) ? -1 : 1;
                ++j;
            }
            out.max_hits = std::max<uint64_t>(out.max_hits, j - i);
            out.indices.push_back(static_cast<int32_t>(col));
            out.values.push_back(static_cast<int32_t>(sum));
            i = j;
        }
        out.nnz.push_back(static_cast<uint32_t>(out.indices.size() - before));
    }
}

}  // namespace vectorizerkit
