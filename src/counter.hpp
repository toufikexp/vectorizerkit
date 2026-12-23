// Document-term counting with scikit-learn's feature order and id assignment.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "tokenize.hpp"
#include "vocab.hpp"

namespace vectorizerkit {

class Counter {
public:
    Counter(const WordTable &wt, int min_n, int max_n) : wt_(&wt), min_n_(min_n), max_n_(max_n) { indptr_.push_back(0); }

    StringTable vocab;  // fit mode: features in first-seen order
    StringTable stop;
    bool has_stop = false;

    // Fixed-vocabulary mode: lookup(ctx, feature) returns the user's column
    // index in [0, n_features) or -1 when the feature is out of vocabulary.
    // It may throw; the GIL policy is the caller's business.
    using Lookup = int64_t (*)(void *ctx, std::string_view feature);
    void set_fixed(size_t n_features, Lookup lookup, void *ctx) {
        fixed_ = true;
        lookup_ = lookup;
        lookup_ctx_ = ctx;
        slot_.assign(n_features, DocCount{});
    }
    void set_lookup(Lookup lookup, void *ctx) {
        lookup_ = lookup;
        lookup_ctx_ = ctx;
    }
    bool fixed() const { return fixed_; }

    void add_doc(std::string_view d) {
        if (++doc_no_ == 0) {  // 32-bit stamp wrapped: reset stamps
            for (auto &dc : slot_) dc.doc = 0;
            doc_no_ = 1;
        }
        doc_first_new_ = static_cast<int32_t>(vocab.size());
        touched_.clear();
        toks_.clear();
        tokenize_default(*wt_, d.data(), d.size(), toks_);

        const std::vector<std::string_view> *tk = &toks_;
        if (has_stop) {
            kept_.clear();
            for (auto t : toks_)
                if (stop.find(t) < 0) kept_.push_back(t);
            tk = &kept_;
        }
        const std::vector<std::string_view> &T = *tk;
        const long n_tok = static_cast<long>(T.size());

        if (max_n_ == 1) {
            for (auto t : T) feature(t);
        } else {
            long lo = min_n_;
            if (min_n_ == 1) {
                for (auto t : T) feature(t);
                lo = 2;
            }
            const long hi = std::min<long>(max_n_, n_tok);
            for (long n = lo; n <= hi; ++n) {
                for (long i = 0; i + n <= n_tok; ++i) {
                    scratch_.assign(T[i].data(), T[i].size());
                    for (long k = 1; k < n; ++k) {
                        scratch_.push_back(' ');
                        scratch_.append(T[i + k].data(), T[i + k].size());
                    }
                    feature(scratch_);
                }
            }
        }

        if (fixed_) {
            std::sort(touched_.begin(), touched_.end());
            for (int32_t id : touched_) {
                indices_.push_back(id);
                values_.push_back(static_cast<int32_t>(slot_[id].count));
            }
        } else {
            // Ids first seen in this document are assigned in increasing
            // order of appearance and exceed every earlier id, so only the
            // earlier ids need sorting; the new ones are already ascending.
            new_ids_.clear();
            size_t n_old = 0;
            for (int32_t id : touched_) {
                if (id < doc_first_new_)
                    touched_[n_old++] = id;
                else
                    new_ids_.push_back(id);
            }
            touched_.resize(n_old);
            std::sort(touched_.begin(), touched_.end());
            touched_.insert(touched_.end(), new_ids_.begin(), new_ids_.end());
            for (int32_t id : touched_) {
                indices_.push_back(id);
                values_.push_back(static_cast<int32_t>(slot_[id].count));
            }
        }
        indptr_.push_back(static_cast<int64_t>(indices_.size()));
    }

    std::vector<int32_t> values_, indices_;
    std::vector<int64_t> indptr_;

private:
    void feature(std::string_view f) {
        int32_t id;
        if (fixed_) {
            const int64_t ext = lookup_(lookup_ctx_, f);
            if (ext < 0) return;
            id = static_cast<int32_t>(ext);
        } else {
            id = vocab.get_or_insert(f);
        }
        if (static_cast<size_t>(id) >= slot_.size())
            slot_.resize(std::max<size_t>(slot_.size() * 2, static_cast<size_t>(id) + 1024));
        DocCount &dc = slot_[id];
        if (dc.doc != doc_no_) {
            dc.doc = doc_no_;
            dc.count = 1;
            touched_.push_back(id);
        } else {
            ++dc.count;
        }
    }

    const WordTable *wt_;
    int min_n_, max_n_;
    bool fixed_ = false;
    Lookup lookup_ = nullptr;
    void *lookup_ctx_ = nullptr;
    // Per-feature count for the current document; doc stamps avoid clearing.
    struct DocCount {
        uint32_t doc = 0;
        uint32_t count = 0;
    };
    uint32_t doc_no_ = 0;
    int32_t doc_first_new_ = 0;  // vocabulary size when the current doc started
    std::vector<DocCount> slot_;
    std::vector<int32_t> touched_, new_ids_;
    std::vector<std::string_view> toks_, kept_;
    std::string scratch_;
};

}  // namespace vectorizerkit
