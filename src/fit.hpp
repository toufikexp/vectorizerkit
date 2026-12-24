// Vocabulary learning (fit) with scikit-learn's exact ids, order and output.
//
// Documents are split into contiguous chunks that are counted independently
// (each with its own token table, feature index and first-seen order), then
// merged in chunk order. A feature first seen in chunk c is absent from every
// earlier chunk, so numbering each chunk's new features in its local
// first-seen order reproduces the global first-seen order exactly; the result
// is the same for any number of chunks or threads.
//
// The merged vocabulary is then sorted the way Python sorts str: code point
// order, which is byte order of the UTF-8 encoding. Because tokens never
// contain a space (0x20) and every token byte that can follow a shared prefix
// is above 0x20, the order of "t1 t2 ..." strings equals the lexicographic
// order of their token sequences, shorter sequence first on a common prefix.
// So features are sorted as sequences of token ranks without building any
// joined string. The char analyzers' n-grams are kept as single "tokens"
// (one per distinct n-gram string), so the same argument holds trivially.
//
// Output matches CountVectorizer.fit_transform after _limit_features and
// _sort_features: each row lists its features in ascending first-seen order
// (scikit-learn sorts the rows by the original ids, then remaps the ids), the
// column of a feature is its rank among the kept features, and the
// vocabulary keeps first-seen insertion order.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <utility>
#include <vector>

#include "analyze.hpp"
#include "ngram.hpp"
#include "parallel.hpp"
#include "tokenize.hpp"
#include "vocab.hpp"

namespace vectorizerkit {

struct FitChunk {
    StringTable toks;            // local token ids, first-seen order
    FeatureIndex feats;          // over local token ids
    std::vector<int32_t> df;     // documents containing each local feature
    std::vector<int32_t> fid;    // per (doc, feature): local feature id
    std::vector<int32_t> cnt;    // per (doc, feature): count
    std::vector<uint32_t> nnz;   // per doc
    std::vector<uint32_t> rank_arena;  // feats' tokens as global token ranks
    std::vector<uint64_t> fhash;       // per local feature, hash of its ranks
    std::vector<int32_t> sid;          // per local feature, id within its shard
    std::vector<uint8_t> first;        // 1 if the feature is new in this chunk
    std::vector<int32_t> gid;          // local feature id -> global feature id
    // Final rows: columns (kept ranks) and counts, rows in chunk order.
    std::vector<int32_t> out_col, out_cnt;
    std::vector<uint32_t> out_nnz;

    const uint32_t *rank_toks(int32_t f) const { return rank_arena.data() + feats.offset(f); }
};

struct FitParams {
    int mode = kWord;  // AnalyzerMode
    int min_n = 1, max_n = 1;
    const StringTable *stop = nullptr;
    const WordTable *spaces = nullptr;  // char modes
    bool prune = false;
    double low = 0, high = 0;  // keep features with low <= df <= high
};

inline void count_chunk(const WordTable &wt, const FitParams &p, const std::string_view *docs,
                        size_t n_docs, FitChunk &c) {
    struct Stamp {
        uint32_t doc = 0;
        int32_t pos = 0;  // index of this feature's entry in c.cnt
    };
    std::vector<Stamp> stamp;
    std::vector<std::string_view> tv;
    std::vector<uint32_t> ids;
    uint32_t doc_no = 0;
    c.nnz.reserve(n_docs);

    auto feature = [&](int32_t f) {
        if (static_cast<size_t>(f) >= stamp.size()) {
            stamp.resize(std::max<size_t>(stamp.size() * 2, size_t(f) + 1024));
            c.df.resize(stamp.size(), 0);
        }
        Stamp &s = stamp[f];
        if (s.doc != doc_no) {
            s.doc = doc_no;
            s.pos = static_cast<int32_t>(c.cnt.size());
            c.fid.push_back(f);
            c.cnt.push_back(1);
            ++c.df[f];
        } else {
            ++c.cnt[s.pos];
        }
    };

    if (p.mode != kWord) {
        // Character n-grams: each feature is one "token" (its own string),
        // so the rest of the pipeline (merge, sort, rows) is unchanged.
        AnalyzerSpec spec;
        spec.mode = p.mode;
        spec.min_n = p.min_n;
        spec.max_n = p.max_n;
        spec.spaces = p.spaces;
        Analyzer an(spec);
        for (size_t d = 0; d < n_docs; ++d) {
            ++doc_no;
            const size_t before = c.cnt.size();
            an.run(docs[d], [&](std::string_view f) {
                feature(c.feats.unigram(static_cast<uint32_t>(c.toks.get_or_insert(f))));
            });
            c.nnz.push_back(static_cast<uint32_t>(c.cnt.size() - before));
        }
        c.df.resize(c.feats.size());
        return;
    }

    for (size_t d = 0; d < n_docs; ++d) {
        ++doc_no;  // a chunk holds fewer than 2^32 documents
        const size_t before = c.cnt.size();
        tv.clear();
        ids.clear();
        tokenize_default(wt, docs[d].data(), docs[d].size(), tv);
        for (auto t : tv) {
            if (p.stop && p.stop->find(t) >= 0) continue;
            ids.push_back(static_cast<uint32_t>(c.toks.get_or_insert(t)));
        }
        const int64_t n_tok = static_cast<int64_t>(ids.size());
        int64_t lo = p.min_n;
        if (p.min_n == 1) {
            for (uint32_t t : ids) feature(c.feats.unigram(t));
            lo = 2;
        }
        const int64_t hi = std::min<int64_t>(p.max_n, n_tok);
        for (int64_t n = lo; n <= hi; ++n) {
            if (n == 2) {
                for (int64_t i = 0; i + 1 < n_tok; ++i) feature(c.feats.pair(ids[i], ids[i + 1]));
            } else {
                for (int64_t i = 0; i + n <= n_tok; ++i)
                    feature(c.feats.seq(&ids[i], static_cast<uint32_t>(n)));
            }
        }
        c.nnz.push_back(static_cast<uint32_t>(c.cnt.size() - before));
    }
    c.df.resize(c.feats.size());
}

// One shard of the global feature set: the features whose hash falls in it.
// Token sequences are referenced in place (in a chunk's rank_arena).
class FeatureShard {
public:
    FeatureShard() { rehash(16); }

    // Returns the shard id of the feature and whether it was inserted.
    int32_t get_or_insert(uint64_t h, const uint32_t *t, uint32_t n, bool &inserted) {
        const uint64_t k2 = (uint64_t(t[0]) << 32) | (n >= 2 ? t[1] : 0);
        size_t i = h & mask_;
        for (;;) {
            Slot &sl = slots_[i];
            if (sl.id < 0) break;
            if (sl.hash == h && sl.len == n && sl.k2 == k2 &&
                (n <= 2 || std::memcmp(ptr_[sl.id], t, sizeof(uint32_t) * n) == 0)) {
                inserted = false;
                return sl.id;
            }
            i = (i + 1) & mask_;
        }
        const int32_t id = static_cast<int32_t>(ptr_.size());
        slots_[i] = Slot{h, k2, id, n};
        ptr_.push_back(t);
        df.push_back(0);
        if (ptr_.size() * 2 > slots_.size()) rehash(slots_.size() * 2);
        inserted = true;
        return id;
    }

    std::vector<int64_t> df;   // shard id -> document frequency
    std::vector<int32_t> gid;  // shard id -> global id

private:
    struct Slot {
        uint64_t hash = 0;
        uint64_t k2 = 0;  // first two tokens: decides equality for n <= 2
        int32_t id = -1;
        uint32_t len = 0;
    };
    void rehash(size_t n) {
        std::vector<Slot> old;
        old.swap(slots_);
        slots_.assign(n, Slot{});
        mask_ = n - 1;
        for (const Slot &sl : old) {
            if (sl.id < 0) continue;
            size_t i = sl.hash & mask_;
            while (slots_[i].id >= 0) i = (i + 1) & mask_;
            slots_[i] = sl;
        }
    }
    std::vector<Slot> slots_;
    size_t mask_ = 0;
    std::vector<const uint32_t *> ptr_;
};

struct FitResult {
    std::vector<FitChunk> chunks;
    std::vector<size_t> bounds;
    StringTable gtok;  // global tokens, first-seen order
    std::vector<std::string_view> tok_by_rank;
    // Global features in first-seen order: tokens as ranks, and length.
    std::vector<const uint32_t *> gtoks;
    std::vector<uint32_t> glen;
    std::vector<int32_t> col;  // global id -> column, or -1 if pruned
    size_t n_kept = 0;
    size_t n_docs = 0;
    std::vector<int32_t> indices, values;
    std::vector<int64_t> indptr;
};

// Counting, merging, pruning and sorting; needs no Python and no GIL.
// bounds: chunk k holds documents [bounds[k], bounds[k+1]); bounds[0] == 0
// and bounds.back() == n_docs.
inline void fit_vocab(const WordTable &wt, const FitParams &p, const std::string_view *docs,
                      size_t n_docs, const std::vector<size_t> &bounds, int n_threads,
                      FitResult &r) {
    r.n_docs = n_docs;
    r.bounds = bounds;
    const size_t n_chunks = bounds.size() - 1;
    r.chunks.resize(n_chunks);

    // 1. Count each chunk independently.
    parallel_for(n_chunks, n_threads, [&](size_t k) {
        count_chunk(wt, p, docs + bounds[k], bounds[k + 1] - bounds[k], r.chunks[k]);
    });

    // 2. Global tokens in first-seen order, then their sorted ranks.
    std::vector<std::vector<int32_t>> tok_gid(n_chunks);
    for (size_t k = 0; k < n_chunks; ++k) {
        FitChunk &c = r.chunks[k];
        tok_gid[k].resize(c.toks.size());
        for (size_t t = 0; t < c.toks.size(); ++t)
            tok_gid[k][t] = r.gtok.get_or_insert(c.toks.term(static_cast<int32_t>(t)));
    }
    const size_t n_tok = r.gtok.size();
    std::vector<int32_t> order(n_tok);
    for (size_t i = 0; i < n_tok; ++i) order[i] = static_cast<int32_t>(i);
    // First two bytes (a one-byte term, from the char analyzers, has 0 as
    // its second; it sorts first among terms sharing its first byte, and
    // ties within a bucket are left to the full comparison).
    auto tok_bucket = [&](int32_t id) -> size_t {
        std::string_view s = r.gtok.term(id);  // terms are never empty
        const size_t b1 = s.size() > 1 ? static_cast<unsigned char>(s[1]) : 0;
        return (size_t(static_cast<unsigned char>(s[0])) << 8) | b1;
    };
    parallel_sort(order, 65536, tok_bucket,
                  [&](int32_t a, int32_t b) { return r.gtok.term(a) < r.gtok.term(b); },
                  n_threads);
    std::vector<uint32_t> rank(n_tok);
    r.tok_by_rank.resize(n_tok);
    for (size_t i = 0; i < n_tok; ++i) {
        rank[order[i]] = static_cast<uint32_t>(i);
        r.tok_by_rank[i] = r.gtok.term(order[i]);
    }

    // 3. Features as token ranks, with their hashes.
    parallel_for(n_chunks, n_threads, [&](size_t k) {
        FitChunk &c = r.chunks[k];
        const std::vector<uint32_t> &a = c.feats.arena();
        c.rank_arena.resize(a.size());
        for (size_t i = 0; i < a.size(); ++i) c.rank_arena[i] = rank[tok_gid[k][a[i]]];
        const size_t nf = c.feats.size();
        c.fhash.resize(nf);
        for (size_t f = 0; f < nf; ++f) {
            const int32_t lf = static_cast<int32_t>(f);
            c.fhash[f] = hash_ids(c.rank_toks(lf), c.feats.len(lf));
        }
        c.sid.resize(nf);
        c.first.resize(nf);
    });
    std::vector<std::vector<int32_t>>().swap(tok_gid);
    // Every term now lives in gtok; the chunks' own tables (all distinct
    // n-gram strings, for the char analyzers) are no longer needed.
    for (FitChunk &c : r.chunks) c.toks = StringTable();

    // 4. Merge. Each shard owns the features whose hash maps to it and visits
    // the chunks in order, so "first" marks the chunk a feature first occurs in.
    const size_t n_shards = static_cast<size_t>(std::max(1, n_threads));
    std::vector<FeatureShard> shards(n_shards);
    auto shard_of = [&](uint64_t h) { return static_cast<size_t>((h >> 40) % n_shards); };
    parallel_for(n_shards, n_threads, [&](size_t s) {
        FeatureShard &sh = shards[s];
        for (size_t k = 0; k < n_chunks; ++k) {
            FitChunk &c = r.chunks[k];
            const size_t nf = c.feats.size();
            for (size_t f = 0; f < nf; ++f) {
                const uint64_t h = c.fhash[f];
                if (shard_of(h) != s) continue;
                const int32_t lf = static_cast<int32_t>(f);
                bool ins;
                const int32_t id = sh.get_or_insert(h, c.rank_toks(lf), c.feats.len(lf), ins);
                sh.df[id] += c.df[f];
                c.sid[f] = id;
                c.first[f] = ins;
            }
        }
        sh.gid.assign(sh.df.size(), -1);
    });
    // Global ids in first-seen order: chunk order, then local order.
    for (size_t k = 0; k < n_chunks; ++k) {
        FitChunk &c = r.chunks[k];
        const size_t nf = c.feats.size();
        for (size_t f = 0; f < nf; ++f) {
            if (!c.first[f]) continue;
            const int32_t lf = static_cast<int32_t>(f);
            shards[shard_of(c.fhash[f])].gid[c.sid[f]] = static_cast<int32_t>(r.gtoks.size());
            r.gtoks.push_back(c.rank_toks(lf));
            r.glen.push_back(c.feats.len(lf));
        }
    }
    const size_t n_feat = r.gtoks.size();
    std::vector<int64_t> gdf(n_feat);
    parallel_for(n_shards, n_threads, [&](size_t s) {
        const FeatureShard &sh = shards[s];
        for (size_t i = 0; i < sh.gid.size(); ++i) gdf[sh.gid[i]] = sh.df[i];
    });
    parallel_for(n_chunks, n_threads, [&](size_t k) {
        FitChunk &c = r.chunks[k];
        const size_t nf = c.feats.size();
        c.gid.resize(nf);
        for (size_t f = 0; f < nf; ++f) c.gid[f] = shards[shard_of(c.fhash[f])].gid[c.sid[f]];
        std::vector<uint64_t>().swap(c.fhash);
        std::vector<int32_t>().swap(c.sid);
        std::vector<uint8_t>().swap(c.first);
        std::vector<int32_t>().swap(c.df);
    });
    std::vector<FeatureShard>().swap(shards);

    // 5. Document-frequency bounds, then sort the kept features.
    std::vector<int32_t> kept;
    kept.reserve(n_feat);
    if (p.prune) {
        for (size_t g = 0; g < n_feat; ++g) {
            const double df = static_cast<double>(gdf[g]);
            if (df >= p.low && df <= p.high) kept.push_back(static_cast<int32_t>(g));
        }
    }
    // Pruning everything is left to scikit-learn, which raises its own error.
    if (!p.prune || kept.empty()) {
        kept.resize(n_feat);
        for (size_t g = 0; g < n_feat; ++g) kept[g] = static_cast<int32_t>(g);
    }
    // Sort on a 64-bit prefix (first two token ranks, +1 so that a unigram
    // sorts before every n-gram that starts with it); it decides every
    // comparison except between longer n-grams sharing their first two
    // tokens, which fall back to the full sequence.
    std::vector<SortKey> sk(kept.size());
    const size_t nt = static_cast<size_t>(std::max(1, n_threads));
    parallel_for(nt, n_threads, [&](size_t w) {
        const size_t a = kept.size() * w / nt, b = kept.size() * (w + 1) / nt;
        for (size_t i = a; i < b; ++i) {
            const int32_t g = kept[i];
            const uint32_t *t = r.gtoks[g];
            sk[i].key = (uint64_t(t[0]) + 1) << 32 | (r.glen[g] >= 2 ? uint64_t(t[1]) + 1 : 0);
            sk[i].id = g;
        }
    });
    parallel_sort_keys(sk, n_tok + 1,
                       [&](int32_t a, int32_t b) {
                           const uint32_t *x = r.gtoks[a], *y = r.gtoks[b];
                           return std::lexicographical_compare(x, x + r.glen[a], y,
                                                               y + r.glen[b]);
                       },
                       n_threads);
    r.col.assign(n_feat, -1);
    for (size_t i = 0; i < sk.size(); ++i) r.col[sk[i].id] = static_cast<int32_t>(i);
    r.n_kept = sk.size();
}

// The matrix rows, once fit_vocab is done; needs no Python and no GIL.
inline void fit_rows(int n_threads, FitResult &r) {
    const size_t n_chunks = r.chunks.size();
    // Drop pruned features, order by global first-seen id, map to columns.
    parallel_for(n_chunks, n_threads, [&](size_t k) {
        FitChunk &c = r.chunks[k];
        // Sort each row on one 64-bit key: global id above, count below.
        std::vector<uint64_t> row;
        c.out_col.reserve(c.fid.size());
        c.out_cnt.reserve(c.fid.size());
        c.out_nnz.reserve(c.nnz.size());
        size_t e = 0;
        for (uint32_t nz : c.nnz) {
            row.clear();
            for (uint32_t j = 0; j < nz; ++j, ++e) {
                const int32_t g = c.gid[c.fid[e]];
                if (r.col[g] >= 0)
                    row.push_back((uint64_t(uint32_t(g)) << 32) | uint32_t(c.cnt[e]));
            }
            std::sort(row.begin(), row.end());
            for (uint64_t gc : row) {
                c.out_col.push_back(r.col[static_cast<int32_t>(gc >> 32)]);
                c.out_cnt.push_back(static_cast<int32_t>(gc & 0xffffffffu));
            }
            c.out_nnz.push_back(static_cast<uint32_t>(row.size()));
        }
        std::vector<int32_t>().swap(c.fid);
        std::vector<int32_t>().swap(c.cnt);
    });

    // Concatenate.
    std::vector<size_t> base(n_chunks + 1, 0);
    for (size_t k = 0; k < n_chunks; ++k) base[k + 1] = base[k] + r.chunks[k].out_col.size();
    r.indices.resize(base[n_chunks]);
    r.values.resize(base[n_chunks]);
    r.indptr.resize(r.n_docs + 1);
    r.indptr[0] = 0;
    parallel_for(n_chunks, n_threads, [&](size_t k) {
        FitChunk &c = r.chunks[k];
        std::copy(c.out_col.begin(), c.out_col.end(), r.indices.begin() + base[k]);
        std::copy(c.out_cnt.begin(), c.out_cnt.end(), r.values.begin() + base[k]);
        int64_t pos = static_cast<int64_t>(base[k]);
        size_t row = r.bounds[k];
        for (uint32_t nz : c.out_nnz) {
            pos += nz;
            r.indptr[++row] = pos;
        }
        std::vector<int32_t>().swap(c.out_col);
        std::vector<int32_t>().swap(c.out_cnt);
    });
}

}  // namespace vectorizerkit
