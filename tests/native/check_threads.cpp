// Race and determinism check for the native core, without Python: fitting
// (word 1 to 3-grams with stop words, char and char_wb n-grams, with
// document-frequency pruning) on 2, 4 and 7 threads must equal the
// single-threaded result, fixed-vocabulary counting runs on 4 threads at
// once, and hashing on 4 threads equals one thread. Build with
// ThreadSanitizer:
//
//   g++ -std=c++17 -O1 -g -fsanitize=thread -Isrc tests/native/check_threads.cpp \
//       -o /tmp/check_threads -pthread && /tmp/check_threads
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "fit.hpp"
#include "counter.hpp"
#include "hashing.hpp"
using namespace vectorizerkit;
static WordTable wt, sp;
static StringTable vt;
static int64_t lk(void *, std::string_view f) { return vt.find(f); }
int main() {
    wt.fill([](uint32_t c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80; });
    sp.fill([](uint32_t c) { return c == ' ' || (c >= 9 && c <= 13); });
    std::mt19937 rng(1);
    std::vector<std::string> words;
    for (int i = 0; i < 2000; ++i) { std::string w; int k = 2 + rng() % 6; for (int j = 0; j < k; ++j) w.push_back('a' + rng() % 12); words.push_back(w); }
    std::vector<std::string> docs(4000);
    for (auto &d : docs) { int k = rng() % 80; for (int j = 0; j < k; ++j) { d += words[rng() % (1 + rng() % 2000)]; d += ' '; } }
    std::vector<std::string_view> v(docs.begin(), docs.end());
    StringTable stop; stop.get_or_insert("aa"); stop.get_or_insert("ab");
    for (int mode : {kWord, kChar, kCharWb}) for (int mn = 1; mn <= 2; ++mn) for (int mx = mn; mx <= 3; ++mx) {
        FitParams p; p.mode = mode; p.spaces = &sp; p.min_n = mn; p.max_n = mx + (mode != kWord);
        p.stop = mode == kWord ? &stop : nullptr; p.prune = true; p.low = 2; p.high = 3000;
        FitResult ref; fit_vocab(wt, p, v.data(), v.size(), {0, v.size()}, 1, ref); fit_rows(1, ref);
        for (int t : {2, 4, 7}) {
            std::vector<size_t> b; for (int k = 0; k <= 2 * t; ++k) b.push_back(v.size() * k / (2 * t));
            FitResult r; fit_vocab(wt, p, v.data(), v.size(), b, t, r); fit_rows(t, r);
            if (r.indices != ref.indices || r.values != ref.values || r.indptr != ref.indptr || r.col != ref.col) { printf("MISMATCH %d %d %d %d\n", mode, mn, mx, t); return 1; }
        }
    }
    for (auto &w : words) vt.get_or_insert(w);
    std::vector<std::vector<int32_t>> out(4);
    for (int mode : {kWord, kChar, kCharWb}) {
        AnalyzerSpec spec; spec.mode = mode; spec.min_n = 1; spec.max_n = 2; spec.words = &wt; spec.spaces = &sp;
        parallel_for(4, 4, [&](size_t k) {
            FixedCounter c(spec, vt.size(), k % 2 == 0, &lk, nullptr);
            for (size_t i = k * 1000; i < (k + 1) * 1000; ++i) c.add_doc(v[i]);
            out[k] = c.indices_;
        });
        HashParams hp; hp.analyzer = spec; hp.analyzer.max_n = 3; hp.n_features = 1 << 12;
        HashChunk one; hash_chunk(hp, v.data(), v.size(), one);
        std::vector<HashChunk> four(4);
        parallel_for(4, 4, [&](size_t k) { hash_chunk(hp, v.data() + k * 1000, 1000, four[k]); });
        std::vector<int32_t> idx, val;
        for (auto &h : four) { idx.insert(idx.end(), h.indices.begin(), h.indices.end()); val.insert(val.end(), h.values.begin(), h.values.end()); }
        if (idx != one.indices || val != one.values) { printf("HASH MISMATCH %d\n", mode); return 1; }
    }
    printf("ok\n");
}
