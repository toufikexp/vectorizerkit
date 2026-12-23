// Native counting core for nativevec.
//
// count_vocab() replaces scikit-learn's CountVectorizer._count_vocab for the
// "word" analyzer with the default token pattern. It reproduces the Python
// implementation's semantics exactly: preprocessing goes through the same
// Python callables (str.lower, sklearn's preprocessor, decode), tokenization
// follows Python's re rules for \b\w\w+\b, stop words are removed before
// n-grams, n-grams are joined by a single space and generated in the same
// order, and vocabulary ids are assigned in first-seen order so the returned
// dict has the same insertion order as scikit-learn's.
//
// Anything the native path cannot reproduce bit-for-bit raises
// NativeUnsupported; the Python wrapper then reruns scikit-learn's own code.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <Python.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tokenize.hpp"
#include "vocab.hpp"

namespace nb = nanobind;
using namespace nativevec;

namespace {

WordTable g_word_table;  // filled once at import, read-only afterwards

struct NativeUnsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

constexpr size_t kChunkDocs = 4096;

template <class T>
nb::ndarray<nb::numpy, T, nb::ndim<1>> to_numpy(std::vector<T> &&v) {
    auto *heap = new std::vector<T>(std::move(v));
    nb::capsule owner(heap, [](void *p) noexcept { delete static_cast<std::vector<T> *>(p); });
    return nb::ndarray<nb::numpy, T, nb::ndim<1>>(heap->data(), {heap->size()}, owner);
}

// UTF-8 view of a str; returns false if it cannot be encoded (lone surrogates).
bool utf8_view(PyObject *o, std::string_view &out) {
    Py_ssize_t n = 0;
    const char *s = PyUnicode_AsUTF8AndSize(o, &n);
    if (!s) {
        PyErr_Clear();
        return false;
    }
    out = std::string_view(s, static_cast<size_t>(n));
    return true;
}

void fill_table(StringTable &t, nb::handle seq) {
    for (nb::handle item : seq) {
        std::string_view sv;
        if (PyUnicode_Check(item.ptr()) && utf8_view(item.ptr(), sv)) t.get_or_insert(sv);
    }
}

class Counter {
public:
    Counter(int min_n, int max_n) : min_n_(min_n), max_n_(max_n) { indptr_.push_back(0); }

    StringTable vocab;
    StringTable stop;
    bool has_stop = false;
    bool fixed = false;
    std::vector<int32_t> ext;  // fixed vocabulary: internal id -> user index

    void reserve_fixed() {
        stamp_.assign(vocab.size(), 0);
        cnt_.assign(vocab.size(), 0);
    }

    void add_doc(std::string_view d) {
        ++doc_no_;
        touched_.clear();
        toks_.clear();
        tokenize_default(g_word_table, d.data(), d.size(), toks_);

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

        if (fixed) {
            std::sort(touched_.begin(), touched_.end(),
                      [this](int32_t a, int32_t b) { return ext[a] < ext[b]; });
            for (int32_t id : touched_) {
                indices_.push_back(ext[id]);
                values_.push_back(static_cast<int32_t>(cnt_[id]));
            }
        } else {
            std::sort(touched_.begin(), touched_.end());
            for (int32_t id : touched_) {
                indices_.push_back(id);
                values_.push_back(static_cast<int32_t>(cnt_[id]));
            }
        }
        indptr_.push_back(static_cast<int64_t>(indices_.size()));
    }

    std::vector<int32_t> values_, indices_;
    std::vector<int64_t> indptr_;

private:
    void feature(std::string_view f) {
        int32_t id = fixed ? vocab.find(f) : vocab.get_or_insert(f);
        if (id < 0) return;
        if (static_cast<size_t>(id) >= stamp_.size()) {
            size_t n = std::max<size_t>(stamp_.size() * 2, static_cast<size_t>(id) + 1024);
            stamp_.resize(n, 0);
            cnt_.resize(n, 0);
        }
        if (stamp_[id] != doc_no_) {
            stamp_[id] = doc_no_;
            cnt_[id] = 1;
            touched_.push_back(id);
        } else {
            ++cnt_[id];
        }
    }

    int min_n_, max_n_;
    uint64_t doc_no_ = 0;
    std::vector<uint64_t> stamp_;
    std::vector<uint32_t> cnt_;
    std::vector<int32_t> touched_;
    std::vector<std::string_view> toks_, kept_;
    std::string scratch_;
};

nb::tuple count_vocab(nb::list docs, nb::object decode, bool decode_all, bool lower,
                      nb::object preprocessor, nb::object stop_words, int min_n, int max_n,
                      nb::object fixed_terms, nb::object fixed_ids) {
    if (min_n < 1 || max_n < min_n)
        throw NativeUnsupported("ngram_range outside the natively supported domain");

    Counter c(min_n, max_n);
    if (!stop_words.is_none()) {
        fill_table(c.stop, stop_words);
        c.has_stop = c.stop.size() > 0;
    }
    if (!fixed_terms.is_none()) {
        c.fixed = true;
        nb::list terms = nb::cast<nb::list>(fixed_terms);
        nb::list ids = nb::cast<nb::list>(fixed_ids);
        for (size_t i = 0; i < terms.size(); ++i) {
            std::string_view sv;
            if (!PyUnicode_Check(terms[i].ptr()) || !utf8_view(terms[i].ptr(), sv)) continue;
            int32_t id = c.vocab.get_or_insert(sv);
            if (static_cast<size_t>(id) >= c.ext.size()) c.ext.resize(id + 1);
            c.ext[id] = nb::cast<int32_t>(ids[i]);
        }
        c.reserve_fixed();
    }

    const bool has_prep = !preprocessor.is_none();
    const size_t n_docs = docs.size();
    std::vector<nb::object> keep;
    std::vector<std::string_view> views;
    keep.reserve(kChunkDocs);
    views.reserve(kChunkDocs);

    for (size_t start = 0; start < n_docs; start += kChunkDocs) {
        const size_t stop = std::min(n_docs, start + kChunkDocs);
        keep.clear();
        views.clear();
        // Phase 1 (GIL held): decode and preprocess through Python callables.
        for (size_t i = start; i < stop; ++i) {
            nb::object d = docs[i];
            if (decode_all || !PyUnicode_Check(d.ptr())) d = decode(d);
            if (!PyUnicode_Check(d.ptr()))
                throw NativeUnsupported("a document is not a str after decoding");
            if (has_prep) {
                d = preprocessor(d);
                if (!PyUnicode_Check(d.ptr()))
                    throw NativeUnsupported("the preprocessor returned a non-str");
            } else if (lower) {
                d = d.attr("lower")();
                if (!PyUnicode_Check(d.ptr()))
                    throw NativeUnsupported("str.lower returned a non-str");
            }
            std::string_view sv;
            if (!utf8_view(d.ptr(), sv))
                throw NativeUnsupported("a document contains lone surrogates");
            views.push_back(sv);
            keep.push_back(std::move(d));
        }
        // Phase 2 (GIL released): tokenize, n-grams, count.
        {
            nb::gil_scoped_release nogil;
            for (auto sv : views) c.add_doc(sv);
        }
    }

    nb::object vocab = nb::none();
    if (!c.fixed) {
        nb::dict out;
        for (size_t id = 0; id < c.vocab.size(); ++id) {
            std::string_view t = c.vocab.term(static_cast<int32_t>(id));
            nb::str key(t.data(), t.size());
            out[key] = nb::int_(id);
        }
        vocab = std::move(out);
    }
    return nb::make_tuple(vocab, to_numpy(std::move(c.values_)), to_numpy(std::move(c.indices_)),
                          to_numpy(std::move(c.indptr_)));
}

std::vector<std::string> tokenize(nb::str s) {
    std::string_view sv;
    if (!utf8_view(s.ptr(), sv)) throw NativeUnsupported("string contains lone surrogates");
    std::vector<std::string_view> toks;
    tokenize_default(g_word_table, sv.data(), sv.size(), toks);
    return std::vector<std::string>(toks.begin(), toks.end());
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Native counting core for nativevec";
    g_word_table.fill([](uint32_t ch) {
        return Py_UNICODE_ISALNUM(static_cast<Py_UCS4>(ch)) || ch == '_';
    });

    nb::exception<NativeUnsupported>(m, "NativeUnsupported");

    m.def("count_vocab", &count_vocab, nb::arg("docs"), nb::arg("decode"),
          nb::arg("decode_all"), nb::arg("lower"), nb::arg("preprocessor").none(),
          nb::arg("stop_words").none(), nb::arg("min_n"), nb::arg("max_n"),
          nb::arg("fixed_terms").none(), nb::arg("fixed_ids").none(),
          "Count features of documents like CountVectorizer._count_vocab.\n\n"
          "Returns (vocabulary or None, values int32, indices int32, indptr int64).");
    m.def("tokenize", &tokenize, nb::arg("s"),
          "Tokens of s under the default pattern r'(?u)\\b\\w\\w+\\b' (no lowercasing).");
}
