// Feature index keyed by token-id sequences (unigrams, bigrams, n-grams).
//
// Counting works on token ids instead of joined n-gram strings: a bigram is
// one 64-bit key, and the "a b" string is only built once per distinct
// feature, when the vocabulary is handed back to Python. Joining tokens with a
// single space is injective here because default-pattern tokens never contain
// a space, so two features are equal exactly when their id sequences are.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include "vocab.hpp"

namespace vectorizerkit {

inline uint64_t hash_ids(const uint32_t *p, uint32_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL * (uint64_t(n) + 1);
    for (uint32_t i = 0; i < n; ++i) h = mix64(h ^ (uint64_t(p[i]) + 0x632be59bd9b4e019ULL));
    return h;
}

// Dense ids for features, assigned in insertion (first-seen) order.
class FeatureIndex {
public:
    FeatureIndex() {
        off_.push_back(0);
        rehash_pairs(16);
        rehash_seqs(16);
    }

    size_t size() const { return off_.size() - 1; }
    uint32_t len(int32_t f) const { return static_cast<uint32_t>(off_[f + 1] - off_[f]); }
    const uint32_t *toks(int32_t f) const { return arena_.data() + off_[f]; }
    // All features' tokens back to back; feature f starts at offset(f).
    const std::vector<uint32_t> &arena() const { return arena_; }
    uint64_t offset(int32_t f) const { return off_[f]; }

    // Id of the feature made of tokens t[0..n), inserted if absent.
    int32_t get_or_insert(const uint32_t *t, uint32_t n) {
        if (n == 1) return unigram(t[0]);
        if (n == 2) return pair(t[0], t[1]);
        return seq(t, n);
    }

    int32_t unigram(uint32_t t) {
        if (t >= uni_.size()) uni_.resize(std::max<size_t>(size_t(t) + 1, uni_.size() * 2), -1);
        int32_t &s = uni_[t];
        if (s < 0) s = add(&t, 1);
        return s;
    }

    int32_t pair(uint32_t a, uint32_t b) {
        const uint64_t key = (uint64_t(a) << 32) | b;
        size_t i = mix64(key) & pmask_;
        for (;;) {
            PairSlot &sl = pairs_[i];
            if (sl.id < 0) break;
            if (sl.key == key) return sl.id;
            i = (i + 1) & pmask_;
        }
        const uint32_t ab[2] = {a, b};
        const int32_t id = add(ab, 2);
        pairs_[i].key = key;
        pairs_[i].id = id;
        if (++n_pairs_ * 2 > pairs_.size()) rehash_pairs(pairs_.size() * 2);
        return id;
    }

    int32_t seq(const uint32_t *t, uint32_t n) {
        const uint64_t h = hash_ids(t, n);
        size_t i = h & smask_;
        for (;;) {
            SeqSlot &sl = seqs_[i];
            if (sl.id < 0) break;
            if (sl.hash == h && len(sl.id) == n &&
                std::memcmp(toks(sl.id), t, sizeof(uint32_t) * n) == 0)
                return sl.id;
            i = (i + 1) & smask_;
        }
        const int32_t id = add(t, n);
        seqs_[i].hash = h;
        seqs_[i].id = id;
        if (++n_seqs_ * 2 > seqs_.size()) rehash_seqs(seqs_.size() * 2);
        return id;
    }

private:
    int32_t add(const uint32_t *t, uint32_t n) {
        const int32_t id = static_cast<int32_t>(size());
        arena_.insert(arena_.end(), t, t + n);
        off_.push_back(arena_.size());
        return id;
    }

    struct PairSlot {
        uint64_t key = 0;
        int32_t id = -1;
    };
    struct SeqSlot {
        uint64_t hash = 0;
        int32_t id = -1;
    };

    void rehash_pairs(size_t n) {
        std::vector<PairSlot> old;
        old.swap(pairs_);
        pairs_.assign(n, PairSlot{});
        pmask_ = n - 1;
        for (const PairSlot &sl : old) {
            if (sl.id < 0) continue;
            size_t i = mix64(sl.key) & pmask_;
            while (pairs_[i].id >= 0) i = (i + 1) & pmask_;
            pairs_[i] = sl;
        }
    }

    void rehash_seqs(size_t n) {
        std::vector<SeqSlot> old;
        old.swap(seqs_);
        seqs_.assign(n, SeqSlot{});
        smask_ = n - 1;
        for (const SeqSlot &sl : old) {
            if (sl.id < 0) continue;
            size_t i = sl.hash & smask_;
            while (seqs_[i].id >= 0) i = (i + 1) & smask_;
            seqs_[i] = sl;
        }
    }

    std::vector<uint32_t> arena_;  // token ids of every feature, back to back
    std::vector<uint64_t> off_;    // feature f spans arena_[off_[f], off_[f+1])
    std::vector<int32_t> uni_;     // token id -> unigram feature id, or -1
    std::vector<PairSlot> pairs_;
    size_t pmask_ = 0, n_pairs_ = 0;
    std::vector<SeqSlot> seqs_;
    size_t smask_ = 0, n_seqs_ = 0;
};

}  // namespace vectorizerkit
