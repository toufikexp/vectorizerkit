// Race and determinism check for the native core, without Python: fitting
// (1 to 3-grams, stop words, document-frequency pruning) on 2, 4 and 7
// threads must equal the single-threaded result, and fixed-vocabulary
// counting runs on 4 threads at once. Build with ThreadSanitizer:
//
//   g++ -std=c++17 -O1 -g -fsanitize=thread -Isrc tests/native/check_threads.cpp \
//       -o /tmp/check_threads -pthread && /tmp/check_threads
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "fit.hpp"
#include "counter.hpp"
using namespace vectorizerkit;
static WordTable wt;
static StringTable vt;
static int64_t lk(void *, std::string_view f) { return vt.find(f); }
int main() {
    wt.fill([](uint32_t c) { return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c >= 0x80; });
    std::mt19937 rng(1);
    std::vector<std::string> words;
    for (int i = 0; i < 2000; ++i) { std::string w; int k = 2 + rng() % 6; for (int j = 0; j < k; ++j) w.push_back('a' + rng() % 12); words.push_back(w); }
    std::vector<std::string> docs(4000);
    for (auto &d : docs) { int k = rng() % 80; for (int j = 0; j < k; ++j) { d += words[rng() % (1 + rng() % 2000)]; d += ' '; } }
    std::vector<std::string_view> v(docs.begin(), docs.end());
    StringTable stop; stop.get_or_insert("aa"); stop.get_or_insert("ab");
    for (int mn = 1; mn <= 2; ++mn) for (int mx = mn; mx <= 3; ++mx) {
        FitParams p; p.min_n = mn; p.max_n = mx; p.stop = &stop; p.prune = true; p.low = 2; p.high = 3000;
        FitResult ref; fit_vocab(wt, p, v.data(), v.size(), {0, v.size()}, 1, ref); fit_rows(1, ref);
        for (int t : {2, 4, 7}) {
            std::vector<size_t> b; for (int k = 0; k <= 2 * t; ++k) b.push_back(v.size() * k / (2 * t));
            FitResult r; fit_vocab(wt, p, v.data(), v.size(), b, t, r); fit_rows(t, r);
            if (r.indices != ref.indices || r.values != ref.values || r.indptr != ref.indptr || r.col != ref.col) { printf("MISMATCH %d %d %d\n", mn, mx, t); return 1; }
        }
    }
    for (auto &w : words) vt.get_or_insert(w);
    std::vector<std::vector<int32_t>> out(4);
    parallel_for(4, 4, [&](size_t k) {
        FixedCounter c(wt, 1, 2, nullptr, vt.size(), k % 2 == 0, &lk, nullptr);
        for (size_t i = k * 1000; i < (k + 1) * 1000; ++i) c.add_doc(v[i]);
        out[k] = c.indices_;
    });
    printf("ok\n");
}
