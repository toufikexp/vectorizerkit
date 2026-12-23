// Minimal fork-join helpers. Work is split into contiguous, deterministic
// pieces, so results never depend on the number of threads or on scheduling.
#pragma once

#include <algorithm>
#include <cstdint>
#include <exception>
#include <thread>
#include <vector>

namespace vectorizerkit {

// Runs fn(i) for i in [0, n) on up to n_threads threads (the caller's thread
// included). Rethrows the first exception after every thread has joined.
template <class Fn>
void parallel_for(size_t n, int n_threads, Fn &&fn) {
    const size_t t = std::min<size_t>(n, static_cast<size_t>(std::max(1, n_threads)));
    if (t <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    std::vector<std::exception_ptr> errs(t);
    auto run = [&](size_t w) {
        try {
            for (size_t i = w; i < n; i += t) fn(i);
        } catch (...) {
            errs[w] = std::current_exception();
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(t - 1);
    for (size_t w = 1; w < t; ++w) pool.emplace_back(run, w);
    run(0);
    for (auto &th : pool) th.join();
    for (auto &e : errs)
        if (e) std::rethrow_exception(e);
}

// Sorts ids with less(), where bucket(id) is a key in [0, n_buckets) that is
// monotone in the order (bucket(a) < bucket(b) implies less(a, b)). Buckets
// are grouped into contiguous ranges of similar size and each range is
// sorted on its own thread. Keys must be distinct, so the result is unique.
template <class Bucket, class Less>
void parallel_sort(std::vector<int32_t> &ids, size_t n_buckets, Bucket bucket, Less less,
                   int n_threads) {
    if (n_threads <= 1 || ids.size() < 50000 || n_buckets < 2) {
        std::sort(ids.begin(), ids.end(), less);
        return;
    }
    std::vector<size_t> start(n_buckets + 1, 0);
    for (int32_t id : ids) ++start[bucket(id) + 1];
    for (size_t b = 0; b < n_buckets; ++b) start[b + 1] += start[b];
    std::vector<int32_t> out(ids.size());
    {
        std::vector<size_t> pos(start.begin(), start.end() - 1);
        for (int32_t id : ids) out[pos[bucket(id)]++] = id;
    }
    // Cut the bucket sequence into ~4 pieces per thread for load balance.
    const size_t pieces = static_cast<size_t>(n_threads) * 4;
    const size_t target = (ids.size() + pieces - 1) / pieces;
    std::vector<size_t> cuts{0};
    for (size_t b = 1; b < n_buckets; ++b)
        if (start[b] - start[cuts.back()] >= target) cuts.push_back(b);
    cuts.push_back(n_buckets);
    parallel_for(cuts.size() - 1, n_threads, [&](size_t k) {
        std::sort(out.begin() + start[cuts[k]], out.begin() + start[cuts[k + 1]], less);
    });
    ids.swap(out);
}

struct SortKey {
    uint64_t key;
    int32_t id;
};

// Sorts by key, ties broken by tie_less(id_a, id_b). Buckets are key >> 32,
// in [0, n_buckets); ranges of buckets are sorted on separate threads.
template <class TieLess>
void parallel_sort_keys(std::vector<SortKey> &v, size_t n_buckets, TieLess tie_less,
                        int n_threads) {
    auto less = [&](const SortKey &a, const SortKey &b) {
        if (a.key != b.key) return a.key < b.key;
        return tie_less(a.id, b.id);
    };
    if (n_threads <= 1 || v.size() < 50000 || n_buckets < 2) {
        std::sort(v.begin(), v.end(), less);
        return;
    }
    std::vector<size_t> start(n_buckets + 1, 0);
    for (const SortKey &k : v) ++start[(k.key >> 32) + 1];
    for (size_t b = 0; b < n_buckets; ++b) start[b + 1] += start[b];
    std::vector<SortKey> out(v.size());
    {
        std::vector<size_t> pos(start.begin(), start.end() - 1);
        for (const SortKey &k : v) out[pos[k.key >> 32]++] = k;
    }
    const size_t pieces = static_cast<size_t>(n_threads) * 4;
    const size_t target = (v.size() + pieces - 1) / pieces;
    std::vector<size_t> cuts{0};
    for (size_t b = 1; b < n_buckets; ++b)
        if (start[b] - start[cuts.back()] >= target) cuts.push_back(b);
    cuts.push_back(n_buckets);
    parallel_for(cuts.size() - 1, n_threads, [&](size_t k) {
        std::sort(out.begin() + start[cuts[k]], out.begin() + start[cuts[k + 1]], less);
    });
    v.swap(out);
}

}  // namespace vectorizerkit
