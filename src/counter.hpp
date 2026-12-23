// Document-term counting against a fixed vocabulary (transform, or a
// user-supplied vocabulary), with scikit-learn's feature order, for any of
// the native analyzers.
#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "analyze.hpp"

namespace vectorizerkit {

class FixedCounter {
public:
    // lookup(ctx, feature) returns the user's column index in [0, n_features)
    // or -1 when the feature is out of vocabulary. It may throw; the GIL
    // policy is the caller's business.
    using Lookup = int64_t (*)(void *ctx, std::string_view feature);

    // dense: count in an array of n_features slots (fast per token, but
    // costs O(n_features) to set up); otherwise sort each document's hits,
    // which suits a few documents against a large vocabulary.
    FixedCounter(const AnalyzerSpec &spec, size_t n_features, bool dense, Lookup lookup,
                 void *ctx)
        : an_(spec), lookup_(lookup), lookup_ctx_(ctx), dense_(dense) {
        if (dense_) slot_.resize(n_features);
        indptr_.push_back(0);
    }

    void add_doc(std::string_view d) {
        if (dense_ && ++doc_no_ == 0) {  // 32-bit stamp wrapped: reset stamps
            for (auto &dc : slot_) dc.doc = 0;
            doc_no_ = 1;
        }
        touched_.clear();
        an_.run(d, [this](std::string_view f) { feature(f); });

        std::sort(touched_.begin(), touched_.end());
        if (dense_) {
            for (int32_t id : touched_) {
                indices_.push_back(id);
                values_.push_back(static_cast<int32_t>(slot_[id].count));
            }
        } else {
            // touched_ holds every hit; equal ids are adjacent after sorting.
            for (size_t i = 0; i < touched_.size();) {
                size_t j = i + 1;
                while (j < touched_.size() && touched_[j] == touched_[i]) ++j;
                indices_.push_back(touched_[i]);
                values_.push_back(static_cast<int32_t>(j - i));
                i = j;
            }
        }
        indptr_.push_back(static_cast<int64_t>(indices_.size()));
    }

    std::vector<int32_t> values_, indices_;
    std::vector<int64_t> indptr_;

private:
    void feature(std::string_view f) {
        const int64_t ext = lookup_(lookup_ctx_, f);
        if (ext < 0) return;
        const int32_t id = static_cast<int32_t>(ext);
        if (!dense_) {
            touched_.push_back(id);
            return;
        }
        DocCount &dc = slot_[id];
        if (dc.doc != doc_no_) {
            dc.doc = doc_no_;
            dc.count = 1;
            touched_.push_back(id);
        } else {
            ++dc.count;
        }
    }

    Analyzer an_;
    Lookup lookup_;
    void *lookup_ctx_;
    bool dense_;
    // Per-feature count for the current document; doc stamps avoid clearing.
    struct DocCount {
        uint32_t doc = 0;
        uint32_t count = 0;
    };
    uint32_t doc_no_ = 0;
    std::vector<DocCount> slot_;
    std::vector<int32_t> touched_;
};

}  // namespace vectorizerkit
