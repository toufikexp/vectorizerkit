// Native counting core for vectorizerkit.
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

#include "counter.hpp"

namespace nb = nanobind;
using namespace vectorizerkit;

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

// Fixed vocabulary (transform, or a user-supplied vocabulary). Lookups start
// in the Python dict itself, which costs nothing up front; once the input seen
// so far is large relative to the vocabulary, a native table is built from
// the dict and the rest runs without the GIL. Both give identical indices.
struct FixedVocab {
    PyObject *dict = nullptr;  // borrowed from the caller for the whole call
    int64_t n_features = 0;
    StringTable table;
    std::vector<int32_t> ext;  // table id -> column index
    bool table_ready = false;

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
        int32_t id = fv->table.find(f);
        return id < 0 ? -1 : fv->ext[id];
    }

    // GIL held. Keys that are not str, or not UTF-8 encodable, can never
    // equal a token of a natively processed document, so they are skipped.
    void build_table() {
        Py_ssize_t pos = 0;
        PyObject *k, *v;
        while (PyDict_Next(dict, &pos, &k, &v)) {
            std::string_view sv;
            if (!PyUnicode_Check(k) || !utf8_view(k, sv)) continue;
            int32_t id = table.get_or_insert(sv);
            if (static_cast<size_t>(id) >= ext.size()) ext.resize(id + 1);
            ext[id] = static_cast<int32_t>(value_index(v, n_features));
        }
        table_ready = true;
    }
};

nb::tuple count_vocab(nb::list docs, nb::object decode, bool decode_all, bool lower,
                      nb::object preprocessor, nb::object stop_words, int min_n, int max_n,
                      nb::object fixed_vocab) {
    if (min_n < 1 || max_n < min_n)
        throw NativeUnsupported("ngram_range outside the natively supported domain");

    Counter c(g_word_table, min_n, max_n);
    if (!stop_words.is_none()) {
        fill_table(c.stop, stop_words);
        c.has_stop = c.stop.size() > 0;
    }
    FixedVocab fv;
    size_t bytes_seen = 0;
    if (!fixed_vocab.is_none()) {
        if (!PyDict_CheckExact(fixed_vocab.ptr()))
            throw NativeUnsupported("vocabulary_ is not a plain dict");
        fv.dict = fixed_vocab.ptr();
        fv.n_features = static_cast<int64_t>(PyDict_Size(fv.dict));
        c.set_fixed(static_cast<size_t>(fv.n_features), &FixedVocab::lookup_dict, &fv);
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
        // Phase 2: tokenize, n-grams, count. Without the GIL unless the
        // fixed vocabulary is still being read from the Python dict.
        if (c.fixed() && !fv.table_ready) {
            for (auto sv : views) bytes_seen += sv.size();
            // Building costs ~100 ns per term; dict lookups cost ~40 ns more
            // per token (~6-7 bytes) than the table.
            if (bytes_seen > 16 * static_cast<size_t>(fv.n_features)) {
                fv.build_table();
                c.set_lookup(&FixedVocab::lookup_table, &fv);
            }
        }
        if (!c.fixed() || fv.table_ready) {
            nb::gil_scoped_release nogil;
            for (auto sv : views) c.add_doc(sv);
        } else {
            for (auto sv : views) c.add_doc(sv);
        }
    }

    nb::object vocab = nb::none();
    if (!c.fixed()) {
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
    m.doc() = "Native counting core for vectorizerkit";
    g_word_table.fill([](uint32_t ch) {
        return Py_UNICODE_ISALNUM(static_cast<Py_UCS4>(ch)) || ch == '_';
    });

    nb::exception<NativeUnsupported>(m, "NativeUnsupported");

    m.def("count_vocab", &count_vocab, nb::arg("docs"), nb::arg("decode"),
          nb::arg("decode_all"), nb::arg("lower"), nb::arg("preprocessor").none(),
          nb::arg("stop_words").none(), nb::arg("min_n"), nb::arg("max_n"),
          nb::arg("fixed_vocab").none(),
          "Count features of documents like CountVectorizer._count_vocab.\n\n"
          "Returns (vocabulary or None, values int32, indices int32, indptr int64).");
    m.def("tokenize", &tokenize, nb::arg("s"),
          "Tokens of s under the default pattern r'(?u)\\b\\w\\w+\\b' (no lowercasing).");
}
