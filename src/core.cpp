// Native counting core for vectorizerkit.
//
// count_vocab() replaces scikit-learn's CountVectorizer._count_vocab for the
// "word" analyzer with the default token pattern and for the "char" and
// "char_wb" analyzers; hash_transform() replaces the analysis and
// FeatureHasher step of HashingVectorizer.transform. They reproduce the Python
// implementation's semantics exactly: preprocessing goes through the same
// Python callables (str.lower, sklearn's preprocessor, decode), tokenization
// follows Python's re rules for \b\w\w+\b, stop words are removed before
// n-grams, and n-grams are generated in the same order. When fitting, it also
// applies the document-frequency bounds and the sorting that scikit-learn's
// _limit_features and _sort_features would apply next (see fit.hpp), so the
// O(vocabulary) work runs in C++ and in parallel.
//
// Preprocessing holds the GIL; tokenizing, counting, merging and sorting run
// without it, on several threads for large inputs. Work is split into fixed
// contiguous chunks, so the output is identical for every thread count.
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
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "counter.hpp"
#include "fit.hpp"
#include "hashing.hpp"
#include "parallel.hpp"

namespace nb = nanobind;
using namespace vectorizerkit;

namespace {

WordTable g_word_table;   // \w; filled once at import, read-only afterwards
WordTable g_space_table;  // \s and str.isspace (Py_UNICODE_ISSPACE); same

struct NativeUnsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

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

// A stop-word list prepared once, for immutable lists that are used again
// (such as scikit-learn's English list). Read-only after construction.
struct StopWords {
    StringTable table;
};

// Fixed vocabulary (transform, or a user-supplied vocabulary). Small batches
// look features up in the Python dict itself, which costs nothing up front;
// large batches first copy the dict into a native table and then run without
// the GIL, in parallel. Both give identical indices.
struct FixedVocab {
    PyObject *dict = nullptr;  // borrowed from the caller for the whole call
    int64_t n_features = 0;

    static int64_t check(int64_t v, int64_t n) {
        if (v < 0 || v >= n) throw NativeUnsupported("vocabulary index out of range");
        return v;
    }

    static int64_t value_index(PyObject *v, int64_t n) {
        long long x = PyLong_AsLongLong(v);
        if (x == -1 && PyErr_Occurred()) {
            PyErr_Clear();
            throw NativeUnsupported("vocabulary value is not an integer");
        }
        return check(x, n);
    }

    // GIL held.
    static int64_t lookup_dict(void *ctx, std::string_view f) {
        auto *fv = static_cast<FixedVocab *>(ctx);
        PyObject *key = PyUnicode_FromStringAndSize(f.data(), static_cast<Py_ssize_t>(f.size()));
        if (!key) throw nb::python_error();
#if PY_VERSION_HEX >= 0x030D0000
        PyObject *v = nullptr;
        int r = PyDict_GetItemRef(fv->dict, key, &v);
        Py_DECREF(key);
        if (r < 0) throw nb::python_error();
        if (r == 0) return -1;
        nb::object hold = nb::steal(v);
#else
        PyObject *v = PyDict_GetItemWithError(fv->dict, key);
        Py_DECREF(key);
        if (!v) {
            if (PyErr_Occurred()) throw nb::python_error();
            return -1;
        }
#endif
        return value_index(v, fv->n_features);
    }

    // GIL not required.
    static int64_t lookup_table(void *ctx, std::string_view f) {
        auto *fv = static_cast<FixedVocab *>(ctx);
        const uint64_t h = hash_bytes(f.data(), f.size());
        const Shard &sh = fv->shards[fv->shard_of(h)];
        const int32_t id = sh.table.find(f, h);
        return id < 0 ? -1 : sh.ext[id];
    }

    // Native table, split by hash into shards that are filled in parallel.
    struct Shard {
        StringTable table;
        std::vector<int32_t> ext;  // table id -> column index
    };
    std::vector<Shard> shards;
    size_t shard_of(uint64_t h) const { return static_cast<size_t>((h >> 40) % shards.size()); }

    // Called with the GIL held; releases it while filling the shards. Keys
    // that are not str, or not UTF-8 encodable, can never equal a token of a
    // natively processed document, so they are skipped.
    void build_table(int n_threads) {
        std::vector<nb::object> hold;  // keeps key buffers alive without the GIL
        std::vector<std::string_view> keys;
        std::vector<int32_t> cols;
        const size_t n = static_cast<size_t>(PyDict_Size(dict));
        hold.reserve(n);
        keys.reserve(n);
        cols.reserve(n);
        {
            // PyDict_Next returns borrowed references; on free-threaded
            // builds the dict must stay locked while they are read.
            nb::ft_object_guard guard(dict);
            Py_ssize_t pos = 0;
            PyObject *k, *v;
            while (PyDict_Next(dict, &pos, &k, &v)) {
                std::string_view sv;
                if (!PyUnicode_Check(k) || !utf8_view(k, sv)) continue;
                cols.push_back(static_cast<int32_t>(value_index(v, n_features)));
                keys.push_back(sv);
                hold.push_back(nb::borrow(k));
            }
        }
        const int t = keys.size() < 50000 ? 1 : std::max(1, n_threads);
        shards.assign(static_cast<size_t>(t), Shard{});
        nb::gil_scoped_release nogil;
        std::vector<uint64_t> hashes(keys.size());
        parallel_for(static_cast<size_t>(t), t, [&](size_t w) {
            const size_t a = keys.size() * w / t, b = keys.size() * (w + 1) / t;
            for (size_t i = a; i < b; ++i) hashes[i] = hash_bytes(keys[i].data(), keys[i].size());
        });
        parallel_for(static_cast<size_t>(t), t, [&](size_t s) {
            Shard &sh = shards[s];
            for (size_t i = 0; i < keys.size(); ++i) {
                if (shard_of(hashes[i]) != s) continue;
                const int32_t id = sh.table.get_or_insert(keys[i], hashes[i]);
                if (static_cast<size_t>(id) >= sh.ext.size()) sh.ext.resize(id + 1);
                sh.ext[id] = cols[i];
            }
        });
    }
};

// Documents after decoding and preprocessing (GIL held), as UTF-8 views
// kept alive by the objects in keep.
struct Prepared {
    std::vector<nb::object> keep;
    std::vector<std::string_view> views;
    size_t total_bytes = 0;
};

// Calls the same Python callables as scikit-learn's analyzer, document by
// document: decode, then the preprocessor or str.lower.
void prepare_docs(nb::list docs, nb::object decode, bool decode_all, bool lower,
                  nb::object preprocessor, bool char_offsets, Prepared &out) {
    const bool has_prep = !preprocessor.is_none();
    const size_t n_docs = docs.size();
    out.keep.reserve(n_docs);
    out.views.reserve(n_docs);
    for (size_t i = 0; i < n_docs; ++i) {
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
        // Character offsets are 32-bit (char_wb pads words by two bytes).
        if (char_offsets && sv.size() >= (size_t(1) << 32) - 8)
            throw NativeUnsupported("a document is larger than 4 GiB");
        out.views.push_back(sv);
        out.total_bytes += sv.size();
        out.keep.push_back(std::move(d));
    }
}

AnalyzerSpec make_spec(int mode, int min_n, int max_n, const StringTable *stop) {
    if (mode != kWord && mode != kChar && mode != kCharWb)
        throw NativeUnsupported("unknown analyzer mode");
    if (min_n < 1 || max_n < min_n)
        throw NativeUnsupported("ngram_range outside the natively supported domain");
    AnalyzerSpec spec;
    spec.mode = mode;
    spec.min_n = min_n;
    spec.max_n = max_n;
    spec.words = &g_word_table;
    spec.spaces = &g_space_table;
    spec.stop = mode == kWord ? stop : nullptr;
    return spec;
}

// Stop words for count_vocab and hash_transform: a prepared StopWords, any
// other iterable of str, or None.
const StringTable *stop_table(nb::object stop_words, StringTable &scratch) {
    const StringTable *ptr = nullptr;
    if (nb::isinstance<StopWords>(stop_words)) {
        ptr = &nb::cast<const StopWords &>(stop_words).table;
    } else if (!stop_words.is_none()) {
        fill_table(scratch, stop_words);
        ptr = &scratch;
    }
    if (ptr && ptr->size() == 0) ptr = nullptr;
    return ptr;
}

// Contiguous chunks of roughly equal byte size, at least min_bytes each.
std::vector<size_t> chunk_bounds(const std::vector<std::string_view> &views, size_t total_bytes,
                                 size_t n_chunks) {
    std::vector<size_t> b{0};
    const size_t n = views.size();
    if (n_chunks > 1 && n > 1) {
        size_t acc = 0;
        size_t k = 1;
        for (size_t i = 0; i < n && k < n_chunks; ++i) {
            acc += views[i].size() + 1;
            if (acc * n_chunks >= (total_bytes + n) * k && i + 1 < n) {
                b.push_back(i + 1);
                ++k;
            }
        }
    }
    b.push_back(n);
    return b;
}

// The vocabulary dict: kept features in first-seen order, each mapped to its
// column. Key bytes are joined without the GIL (in parallel); only object
// creation and insertion hold it.
nb::object build_vocab_dict(const FitResult &r, int n_threads) {
    std::vector<int32_t> ids;
    std::vector<size_t> off;
    std::vector<char> buf;
    std::vector<uint8_t> ascii;
    {
        nb::gil_scoped_release nogil;
        ids.reserve(r.n_kept);
        for (size_t g = 0; g < r.col.size(); ++g)
            if (r.col[g] >= 0) ids.push_back(static_cast<int32_t>(g));
        const size_t n = ids.size();
        off.assign(n + 1, 0);
        ascii.assign(n, 1);
        const int t = n < 50000 ? 1 : n_threads;
        auto part = [&](size_t w, size_t &lo, size_t &hi) {
            lo = n * w / t;
            hi = n * (w + 1) / t;
        };
        parallel_for(t, t, [&](size_t w) {
            size_t lo, hi;
            part(w, lo, hi);
            for (size_t i = lo; i < hi; ++i) {
                const uint32_t k = r.glen[ids[i]];
                const uint32_t *tk = r.gtoks[ids[i]];
                size_t len = k - 1;
                for (uint32_t j = 0; j < k; ++j) len += r.tok_by_rank[tk[j]].size();
                off[i + 1] = len;
            }
        });
        for (size_t i = 0; i < n; ++i) off[i + 1] += off[i];
        buf.resize(off[n]);
        parallel_for(t, t, [&](size_t w) {
            size_t lo, hi;
            part(w, lo, hi);
            for (size_t i = lo; i < hi; ++i) {
                const uint32_t k = r.glen[ids[i]];
                const uint32_t *tk = r.gtoks[ids[i]];
                char *p = buf.data() + off[i];
                unsigned char hi_bits = 0;
                for (uint32_t j = 0; j < k; ++j) {
                    if (j) *p++ = ' ';
                    std::string_view tok = r.tok_by_rank[tk[j]];
                    std::memcpy(p, tok.data(), tok.size());
                    for (char c : tok) hi_bits |= static_cast<unsigned char>(c);
                    p += tok.size();
                }
                ascii[i] = hi_bits < 0x80;
            }
        });
    }

    const size_t n = ids.size();
#if PY_VERSION_HEX < 0x030E0000
    nb::object out = nb::steal(_PyDict_NewPresized(static_cast<Py_ssize_t>(n)));
#else
    nb::object out = nb::steal(PyDict_New());
#endif
    if (!out.is_valid()) throw nb::python_error();
    for (size_t i = 0; i < n; ++i) {
        const char *s = buf.data() + off[i];
        const Py_ssize_t len = static_cast<Py_ssize_t>(off[i + 1] - off[i]);
        PyObject *key;
        if (ascii[i]) {
            key = PyUnicode_New(len, 127);
            if (key) std::memcpy(PyUnicode_DATA(key), s, static_cast<size_t>(len));
        } else {
            key = PyUnicode_DecodeUTF8(s, len, "strict");
        }
        if (!key) throw nb::python_error();
        PyObject *val = PyLong_FromLong(r.col[ids[i]]);
        if (!val) {
            Py_DECREF(key);
            throw nb::python_error();
        }
        const int rc = PyDict_SetItem(out.ptr(), key, val);
        Py_DECREF(key);
        Py_DECREF(val);
        if (rc < 0) throw nb::python_error();
    }
    return out;
}

// Returns (vocabulary or None, values int32, indices int32, indptr int64).
//
// Fit mode (fixed_vocab is None): the vocabulary holds the features whose
// document frequency is within [low, high] when prune is set (all of them if
// none would be left), in first-seen insertion order, each mapped to its rank
// in sorted order; the matrix already uses those ranks as columns, with each
// row in first-seen order. That is exactly the state scikit-learn reaches
// after _limit_features and _sort_features.
//
// Fixed mode: columns are the vocabulary's own indices, rows sorted by
// column, like scikit-learn's transform.
nb::tuple count_vocab(nb::list docs, nb::object decode, bool decode_all, bool lower,
                      nb::object preprocessor, nb::object stop_words, int mode, int min_n,
                      int max_n, nb::object fixed_vocab, bool prune, double low, double high,
                      int n_threads, size_t min_parallel_bytes) {
    StringTable stop_scratch;
    const AnalyzerSpec spec =
        make_spec(mode, min_n, max_n, mode == kWord ? stop_table(stop_words, stop_scratch) : nullptr);
    const StringTable *stop_ptr = spec.stop;

    FixedVocab fv;
    if (!fixed_vocab.is_none()) {
        if (!PyDict_CheckExact(fixed_vocab.ptr()))
            throw NativeUnsupported("vocabulary_ is not a plain dict");
        fv.dict = fixed_vocab.ptr();
        fv.n_features = static_cast<int64_t>(PyDict_Size(fv.dict));
    }

    Prepared pd;
    prepare_docs(docs, decode, decode_all, lower, preprocessor, mode != kWord, pd);
    const size_t n_docs = pd.views.size();
    const std::vector<std::string_view> &views = pd.views;
    const size_t total_bytes = pd.total_bytes;

    int threads = std::max(1, n_threads);
    if (total_bytes < min_parallel_bytes) threads = 1;
    const std::vector<size_t> bounds =
        chunk_bounds(views, total_bytes, threads > 1 ? 2 * static_cast<size_t>(threads) : 1);
    threads = std::min<int>(threads, static_cast<int>(bounds.size() - 1));

    if (fixed_vocab.is_none()) {
        FitParams p;
        p.mode = mode;
        p.spaces = &g_space_table;
        p.min_n = min_n;
        p.max_n = max_n;
        p.stop = stop_ptr;
        p.prune = prune;
        p.low = low;
        p.high = high;
        FitResult r;
        {
            nb::gil_scoped_release nogil;
            fit_vocab(g_word_table, p, views.data(), n_docs, bounds, threads, r);
        }
        nb::object vocab;
        if (threads <= 1) {
            {
                nb::gil_scoped_release nogil;
                fit_rows(1, r);
            }
            vocab = build_vocab_dict(r, 1);
        } else {
            // Rows are built on other threads while this one, holding the
            // GIL, creates the vocabulary dict.
            std::exception_ptr rows_err;
            std::thread rows([&] {
                try {
                    fit_rows(threads, r);
                } catch (...) {
                    rows_err = std::current_exception();
                }
            });
            try {
                vocab = build_vocab_dict(r, threads);
            } catch (...) {
                nb::gil_scoped_release nogil;
                rows.join();
                throw;
            }
            {
                nb::gil_scoped_release nogil;
                rows.join();
            }
            if (rows_err) std::rethrow_exception(rows_err);
        }
        return nb::make_tuple(vocab, to_numpy(std::move(r.values)),
                              to_numpy(std::move(r.indices)), to_numpy(std::move(r.indptr)));
    }

    // Fixed vocabulary. Reading the Python dict costs nothing up front but
    // ~150 ns per feature looked up, with the GIL held; a native table costs
    // ~30 ns per term to read out of the dict plus ~100 ns per term to fill
    // (spread over the threads), then lookups are cheap and parallel. So the
    // table is built only when the batch is large relative to the vocabulary.
    const size_t nf = static_cast<size_t>(fv.n_features);
    const size_t n_orders = static_cast<size_t>(max_n - min_n + 1);
    const size_t per_term = threads > 1 ? 4 : 12;  // bytes of text, ~7 per token
    // The char analyzers emit about one feature per byte and order, words
    // about one per 7 bytes.
    const size_t feat_scale = mode == kWord ? 1 : 7;
    // ~1 ns per slot to set up a dense counter vs ~15 ns per hit to sort.
    auto dense_for = [&](size_t bytes) { return nf <= 2 * bytes * n_orders * feat_scale; };
    if (total_bytes * n_orders * feat_scale <= per_term * nf) {
        FixedCounter c(spec, nf, dense_for(total_bytes), &FixedVocab::lookup_dict, &fv);
        for (auto sv : views) c.add_doc(sv);
        return nb::make_tuple(nb::none(), to_numpy(std::move(c.values_)),
                              to_numpy(std::move(c.indices_)), to_numpy(std::move(c.indptr_)));
    }
    fv.build_table(threads);
    const size_t n_chunks = bounds.size() - 1;
    std::vector<std::vector<int32_t>> vals(n_chunks), idx(n_chunks);
    std::vector<std::vector<int64_t>> ptr(n_chunks);
    std::vector<int32_t> values, indices;
    std::vector<int64_t> indptr;
    {
        nb::gil_scoped_release nogil;
        parallel_for(n_chunks, threads, [&](size_t k) {
            size_t bytes = 0;
            for (size_t i = bounds[k]; i < bounds[k + 1]; ++i) bytes += views[i].size();
            FixedCounter c(spec, nf, dense_for(bytes), &FixedVocab::lookup_table, &fv);
            for (size_t i = bounds[k]; i < bounds[k + 1]; ++i) c.add_doc(views[i]);
            vals[k] = std::move(c.values_);
            idx[k] = std::move(c.indices_);
            ptr[k] = std::move(c.indptr_);
        });
        size_t total = 0;
        for (auto &v : vals) total += v.size();
        values.reserve(total);
        indices.reserve(total);
        indptr.reserve(n_docs + 1);
        indptr.push_back(0);
        for (size_t k = 0; k < n_chunks; ++k) {
            const int64_t base = static_cast<int64_t>(values.size());
            values.insert(values.end(), vals[k].begin(), vals[k].end());
            indices.insert(indices.end(), idx[k].begin(), idx[k].end());
            for (size_t j = 1; j < ptr[k].size(); ++j) indptr.push_back(base + ptr[k][j]);
        }
    }
    return nb::make_tuple(nb::none(), to_numpy(std::move(values)), to_numpy(std::move(indices)),
                          to_numpy(std::move(indptr)));
}

// HashingVectorizer: the rows FeatureHasher.transform builds from the
// analyzer's features, after sum_duplicates (columns sorted, equal columns
// summed, zeros kept). Returns (values int32, indices int32, indptr int64,
// max_hits), where max_hits is the largest number of features summed into
// one entry (the caller checks that the target dtype sums them exactly).
nb::tuple hash_transform(nb::list docs, nb::object decode, bool decode_all, bool lower,
                         nb::object preprocessor, nb::object stop_words, int mode, int min_n,
                         int max_n, int64_t n_features, bool alternate_sign, int n_threads,
                         size_t min_parallel_bytes) {
    if (n_features < 1 || n_features > 2147483647)
        throw NativeUnsupported("n_features outside the natively supported domain");
    StringTable stop_scratch;
    HashParams hp;
    hp.analyzer =
        make_spec(mode, min_n, max_n, mode == kWord ? stop_table(stop_words, stop_scratch) : nullptr);
    hp.n_features = n_features;
    hp.alternate_sign = alternate_sign;

    Prepared pd;
    prepare_docs(docs, decode, decode_all, lower, preprocessor, mode != kWord, pd);
    const size_t n_docs = pd.views.size();

    int threads = std::max(1, n_threads);
    if (pd.total_bytes < min_parallel_bytes) threads = 1;
    const std::vector<size_t> bounds = chunk_bounds(
        pd.views, pd.total_bytes, threads > 1 ? 2 * static_cast<size_t>(threads) : 1);
    const size_t n_chunks = bounds.size() - 1;
    threads = std::min<int>(threads, static_cast<int>(n_chunks));

    std::vector<HashChunk> chunks(n_chunks);
    std::vector<int32_t> values, indices;
    std::vector<int64_t> indptr;
    uint64_t max_hits = 0;
    {
        nb::gil_scoped_release nogil;
        parallel_for(n_chunks, threads, [&](size_t k) {
            hash_chunk(hp, pd.views.data() + bounds[k], bounds[k + 1] - bounds[k], chunks[k]);
        });
        size_t total = 0;
        for (auto &c : chunks) total += c.indices.size();
        values.reserve(total);
        indices.reserve(total);
        indptr.reserve(n_docs + 1);
        indptr.push_back(0);
        for (auto &c : chunks) {
            values.insert(values.end(), c.values.begin(), c.values.end());
            indices.insert(indices.end(), c.indices.begin(), c.indices.end());
            int64_t pos = indptr.back();
            for (uint32_t nz : c.nnz) indptr.push_back(pos += nz);
            max_hits = std::max(max_hits, c.max_hits);
            std::vector<int32_t>().swap(c.indices);
            std::vector<int32_t>().swap(c.values);
        }
    }
    return nb::make_tuple(to_numpy(std::move(values)), to_numpy(std::move(indices)),
                          to_numpy(std::move(indptr)), max_hits);
}

std::vector<std::string> tokenize(nb::str s) {
    std::string_view sv;
    if (!utf8_view(s.ptr(), sv)) throw NativeUnsupported("string contains lone surrogates");
    std::vector<std::string_view> toks;
    tokenize_default(g_word_table, sv.data(), sv.size(), toks);
    return std::vector<std::string>(toks.begin(), toks.end());
}

std::vector<std::string> char_ngrams_py(nb::str s, int mode, int min_n, int max_n) {
    std::string_view sv;
    if (!utf8_view(s.ptr(), sv)) throw NativeUnsupported("string contains lone surrogates");
    Analyzer an(make_spec(mode, min_n, max_n, nullptr));
    std::vector<std::string> out;
    an.run(sv, [&](std::string_view f) { out.emplace_back(f); });
    return out;
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "Native counting core for vectorizerkit";
    g_word_table.fill([](uint32_t ch) {
        return Py_UNICODE_ISALNUM(static_cast<Py_UCS4>(ch)) || ch == '_';
    });
    // re's \s for str patterns and str.split() both use Py_UNICODE_ISSPACE.
    g_space_table.fill([](uint32_t ch) { return Py_UNICODE_ISSPACE(static_cast<Py_UCS4>(ch)) != 0; });

    m.attr("ANALYZER_WORD") = static_cast<int>(kWord);
    m.attr("ANALYZER_CHAR") = static_cast<int>(kChar);
    m.attr("ANALYZER_CHAR_WB") = static_cast<int>(kCharWb);

    nb::exception<NativeUnsupported>(m, "NativeUnsupported");

    nb::class_<StopWords>(m, "StopWords", "Stop words prepared for count_vocab.")
        .def("__init__", [](StopWords *self, nb::iterable words) {
            new (self) StopWords();
            fill_table(self->table, words);
        })
        .def("__len__", [](const StopWords &s) { return s.table.size(); });

    m.def("count_vocab", &count_vocab, nb::arg("docs"), nb::arg("decode"),
          nb::arg("decode_all"), nb::arg("lower"), nb::arg("preprocessor").none(),
          nb::arg("stop_words").none(), nb::arg("analyzer"), nb::arg("min_n"),
          nb::arg("max_n"), nb::arg("fixed_vocab").none(), nb::arg("prune"), nb::arg("low"), nb::arg("high"),
          nb::arg("n_threads"), nb::arg("min_parallel_bytes"),
          "Count features of documents like CountVectorizer._count_vocab followed by\n"
          "_limit_features (document-frequency bounds) and _sort_features.\n\n"
          "Returns (vocabulary or None, values int32, indices int32, indptr int64).");
    m.def("hash_transform", &hash_transform, nb::arg("docs"), nb::arg("decode"),
          nb::arg("decode_all"), nb::arg("lower"), nb::arg("preprocessor").none(),
          nb::arg("stop_words").none(), nb::arg("analyzer"), nb::arg("min_n"),
          nb::arg("max_n"), nb::arg("n_features"), nb::arg("alternate_sign"),
          nb::arg("n_threads"), nb::arg("min_parallel_bytes"),
          "Rows of HashingVectorizer's FeatureHasher step after sum_duplicates.\n\n"
          "Returns (values int32, indices int32, indptr int64, max_hits).");
    m.def("char_ngrams", &char_ngrams_py, nb::arg("s"), nb::arg("analyzer"), nb::arg("min_n"),
          nb::arg("max_n"),
          "Features of s under the char or char_wb analyzer (no preprocessing).");
    m.def("murmurhash3_32", [](nb::bytes b) {
        return murmurhash3_32(b.c_str(), b.size(), 0);
    }, nb::arg("key"), "MurmurHash3_x86_32 of key with seed 0, as a signed int.");
    m.def("tokenize", &tokenize, nb::arg("s"),
          "Tokens of s under the default pattern r'(?u)\\b\\w\\w+\\b' (no lowercasing).");
}
