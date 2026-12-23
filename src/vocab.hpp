// Open-addressing string -> id table used for the vocabulary and stop words.
//
// Terms are stored once in a byte arena and referenced by offset, so growing
// the arena never invalidates the table. Ids are dense, assigned in insertion
// order, which matches scikit-learn's defaultdict(len) vocabulary.
#pragma once

#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

namespace nativevec {

inline uint64_t mix64(uint64_t x) {
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32;
    x *= 0xd6e8feb86659fd93ULL;
    x ^= x >> 32;
    return x;
}

// Word-at-a-time hash; strong enough for a power-of-two linear-probe table.
inline uint64_t hash_bytes(const char *p, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (n * 0xff51afd7ed558ccdULL);
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, p, 8);
        h = (h ^ mix64(w)) * 0x9e3779b97f4a7c15ULL;
        p += 8;
        n -= 8;
    }
    if (n) {
        uint64_t w = 0;
        std::memcpy(&w, p, n);
        h = (h ^ mix64(w ^ (uint64_t(n) << 56))) * 0x9e3779b97f4a7c15ULL;
    }
    return mix64(h);
}

class StringTable {
public:
    StringTable() { rehash(1024); }

    size_t size() const { return off_.size(); }

    std::string_view term(int32_t id) const {
        return {arena_.data() + off_[id], len_[id]};
    }

    // Returns the id of s, or -1.
    int32_t find(std::string_view s) const { return find_h(s, hash_bytes(s.data(), s.size())); }

    int32_t find_h(std::string_view s, uint64_t h) const {
        size_t i = h & mask_;
        for (;;) {
            int32_t id = slots_[i];
            if (id < 0) return -1;
            if (hash_[id] == h && equal(id, s)) return id;
            i = (i + 1) & mask_;
        }
    }

    // Returns the id of s, inserting it with the next dense id if absent.
    int32_t get_or_insert(std::string_view s) {
        uint64_t h = hash_bytes(s.data(), s.size());
        size_t i = h & mask_;
        for (;;) {
            int32_t id = slots_[i];
            if (id < 0) break;
            if (hash_[id] == h && equal(id, s)) return id;
            i = (i + 1) & mask_;
        }
        int32_t id = static_cast<int32_t>(off_.size());
        off_.push_back(arena_.size());
        len_.push_back(static_cast<uint32_t>(s.size()));
        hash_.push_back(h);
        arena_.insert(arena_.end(), s.begin(), s.end());
        slots_[i] = id;
        if (off_.size() * 2 > slots_.size()) rehash(slots_.size() * 2);
        return id;
    }

private:
    bool equal(int32_t id, std::string_view s) const {
        return len_[id] == s.size() &&
               std::memcmp(arena_.data() + off_[id], s.data(), s.size()) == 0;
    }

    void rehash(size_t n) {
        slots_.assign(n, -1);
        mask_ = n - 1;
        for (size_t id = 0; id < off_.size(); ++id) {
            size_t i = hash_[id] & mask_;
            while (slots_[i] >= 0) i = (i + 1) & mask_;
            slots_[i] = static_cast<int32_t>(id);
        }
    }

    std::vector<char> arena_;
    std::vector<uint64_t> off_;
    std::vector<uint32_t> len_;
    std::vector<uint64_t> hash_;
    std::vector<int32_t> slots_;
    size_t mask_ = 0;
};

}  // namespace nativevec
