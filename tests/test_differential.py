"""Property-based differential tests against scikit-learn.

Random corpora (ASCII, mixed scripts, combining marks, digits, punctuation,
empty documents) and random parameter combinations are run through both
implementations, and everything observable is compared exactly: the fitted
matrix and a transform on other documents, vocabulary_ with its insertion
order and value types, get_feature_names_out, idf_, warnings, and the type
and message of any exception. Thread count and the parallel threshold are
drawn too, so the multi-threaded path is covered on small inputs.

HYPOTHESIS_PROFILE=thorough raises the number of examples.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sklearn.feature_extraction import text as sk

import vectorizerkit as nv
from vectorizerkit import _vectorizers as nv_impl

from test_parity import assert_same_fitted, assert_same_matrix

settings.register_profile(
    "default", max_examples=150, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.register_profile(
    "thorough", max_examples=3000, deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

WORDS = ["the", "and", "of", "a", "an", "is", "aa", "bb", "ab", "ba", "über", "Straße",
         "café", "CAFÉ", "naïve", "İstanbul", "ΣΟΦΙΑ", "σοφία", "中文", "日本語",
         "x_y", "__", "12", "٣٤", "Ⅻ", "ﬁne", "e\u0301t\u00e9", "data", "Data", "DATA"]
SEPARATORS = [" ", "  ", "\t", "\n", ", ", ". ", "-", "'", "\u00a0", "\u3000", "!", "",
              "\r\n", " \t ", "\x1c", "\x85", "\u2028", "\u1680", "\u200b", "\x0b\x0c"]

word = st.one_of(
    st.sampled_from(WORDS),
    st.text(alphabet=st.characters(codec="utf-8", exclude_categories=("Cs",)),
            min_size=1, max_size=6),
    st.text(alphabet="abcdefgh", min_size=1, max_size=4),
)


@st.composite
def documents(draw, max_docs=25):
    n = draw(st.integers(0, max_docs))
    docs = []
    for _ in range(n):
        k = draw(st.integers(0, 20))
        parts = []
        for _ in range(k):
            parts.append(draw(word))
            parts.append(draw(st.sampled_from(SEPARATORS)))
        docs.append("".join(parts))
    return docs


def df_bound(lo_int, hi_int):
    return st.one_of(st.integers(lo_int, hi_int), st.floats(0.0, 1.0, allow_nan=False))


@st.composite
def count_params(draw):
    p = {}
    lo = draw(st.integers(1, 3))
    hi = draw(st.integers(lo, 4))
    if (lo, hi) != (1, 1):
        p["ngram_range"] = (lo, hi)
    if draw(st.booleans()):
        p["min_df"] = draw(df_bound(1, 4))
    if draw(st.booleans()):
        p["max_df"] = draw(df_bound(1, 8))
    if draw(st.booleans()):
        p["max_features"] = draw(st.integers(1, 60))
    stop = draw(st.sampled_from([None, "english", ["the", "and", "aa", "über", "Data"]]))
    if stop is not None:
        p["stop_words"] = stop
    for name in ("binary", "lowercase"):
        if draw(st.booleans()):
            p[name] = not getattr(sk.CountVectorizer(), name)
    acc = draw(st.sampled_from([None, "ascii", "unicode"]))
    if acc:
        p["strip_accents"] = acc
    dtype = draw(st.sampled_from([None, np.int32, np.float32, np.float64]))
    if dtype is not None:
        p["dtype"] = dtype
    return p


@st.composite
def char_params(draw):
    """count_params with a char analyzer (stop_words etc. are then ignored)."""
    p = draw(count_params())
    p["analyzer"] = draw(st.sampled_from(["char", "char_wb"]))
    lo = draw(st.integers(1, 5))
    p["ngram_range"] = (lo, draw(st.integers(lo, lo + 4)))
    if draw(st.booleans()):
        p.pop("stop_words", None)
    return p


@st.composite
def tfidf_params(draw):
    p = draw(st.one_of(count_params(), char_params()))
    p.pop("dtype", None)
    if draw(st.booleans()):
        p["dtype"] = draw(st.sampled_from([np.float32, np.float64]))
    p["norm"] = draw(st.sampled_from(["l2", "l1", None]))
    for name in ("use_idf", "smooth_idf", "sublinear_tf"):
        if draw(st.booleans()):
            p[name] = not getattr(sk.TfidfVectorizer(), name)
    return p


threading_conf = st.tuples(st.integers(1, 5), st.sampled_from([0, 1 << 20]))


def outcome(fn):
    """('ok', value, warnings) or ('err', type, message, warnings)."""
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        try:
            value = fn()
        except Exception as exc:  # noqa: BLE001 - compared below
            return ("err", type(exc), str(exc), sorted({str(w.message) for w in rec}))
    return ("ok", value, sorted({str(w.message) for w in rec}))


def compare(ours_cls, ref_cls, params, docs, unseen, conf):
    threads, min_bytes = conf
    old = nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES
    nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = threads, min_bytes
    nv.set_fallback_warnings(False)
    fallbacks = []
    real_fallback = nv_impl._fallback
    nv_impl._fallback = lambda name, reason: fallbacks.append(reason)
    try:
        ours, ref = ours_cls(**params), ref_cls(**params)
        a = outcome(lambda: ours.fit_transform(docs))
        b = outcome(lambda: ref.fit_transform(docs))
        assert a[0] == b[0], (a, b)
        if a[0] == "err":
            assert a[1:] == b[1:]
            return
        assert a[2] == b[2]  # same warnings
        assert_same_matrix(a[1], b[1])
        assert_same_fitted(ours, ref)
        ta = outcome(lambda: ours.transform(unseen))
        tb = outcome(lambda: ref.transform(unseen))
        assert ta[0] == tb[0], (ta, tb)
        if ta[0] == "err":
            assert ta[1:] == tb[1:]
        else:
            assert ta[2] == tb[2]
            assert_same_matrix(ta[1], tb[1])
        # Every generated configuration is one the native core supports.
        assert not fallbacks, fallbacks
    finally:
        nv_impl._fallback = real_fallback
        nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = old
        nv.set_fallback_warnings(True)


@given(docs=documents(), unseen=documents(8), params=count_params(), conf=threading_conf)
def test_count_vectorizer_matches(docs, unseen, params, conf):
    compare(nv.CountVectorizer, sk.CountVectorizer, params, docs, unseen, conf)


@given(docs=documents(), unseen=documents(8), params=char_params(), conf=threading_conf)
def test_count_vectorizer_char_matches(docs, unseen, params, conf):
    compare(nv.CountVectorizer, sk.CountVectorizer, params, docs, unseen, conf)


@given(docs=documents(), unseen=documents(8), params=tfidf_params(), conf=threading_conf)
def test_tfidf_vectorizer_matches(docs, unseen, params, conf):
    compare(nv.TfidfVectorizer, sk.TfidfVectorizer, params, docs, unseen, conf)


@given(docs=documents(), unseen=documents(8), conf=threading_conf, data=st.data())
def test_fixed_vocabulary_matches(docs, unseen, conf, data):
    analyzer = data.draw(st.sampled_from(["word", "char", "char_wb"]))
    pool = sorted({w.lower() for w in WORDS} | {"aa bb", "the and", "zz", "Upper"})
    if analyzer != "word":
        pool += ["a", "e", " a", "b ", " d", "ab", "ta", "aa ", "中", " 中文 ", "ü"]
    terms = data.draw(st.lists(st.sampled_from(pool), min_size=1, max_size=20, unique=True))
    kind = data.draw(st.sampled_from(["list", "dict", "set"]))
    if kind == "list":
        vocab = terms
    elif kind == "set":
        vocab = set(terms)
    else:
        perm = data.draw(st.permutations(range(len(terms))))
        vocab = {t: int(i) for t, i in zip(terms, perm)}
    params = {"vocabulary": vocab, "ngram_range": data.draw(st.sampled_from([(1, 1), (1, 2), (2, 2)])),
              "analyzer": analyzer}
    compare(nv.CountVectorizer, sk.CountVectorizer, params, docs, unseen, conf)


@st.composite
def hashing_params(draw):
    p = draw(st.one_of(count_params(), char_params()))
    for name in ("min_df", "max_df", "max_features", "dtype"):
        p.pop(name, None)
    if draw(st.booleans()):
        p["n_features"] = draw(st.one_of(st.integers(1, 64), st.sampled_from([2**10, 2**20, 2**31 - 2])))
    if draw(st.booleans()):
        p["alternate_sign"] = False
    p["norm"] = draw(st.sampled_from(["l2", "l1", None]))
    dtype = draw(st.sampled_from([None, np.float32, np.int64, np.int32]))
    if dtype is not None:
        if dtype in (np.int64, np.int32):
            p["norm"] = None
        p["dtype"] = dtype
    return p


@given(docs=documents(), unseen=documents(8), params=hashing_params(), conf=threading_conf)
def test_hashing_vectorizer_matches(docs, unseen, params, conf):
    threads, min_bytes = conf
    old = nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES
    nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = threads, min_bytes
    nv.set_fallback_warnings(False)
    fallbacks = []
    real_fallback = nv_impl._fallback
    nv_impl._fallback = lambda name, reason: fallbacks.append(reason)
    try:
        ours, ref = nv.HashingVectorizer(**params), sk.HashingVectorizer(**params)
        for batch in (docs, unseen):
            a = outcome(lambda: ours.fit_transform(batch))
            b = outcome(lambda: ref.fit_transform(batch))
            assert a[0] == b[0], (a, b)
            if a[0] == "err":
                assert a[1:] == b[1:]
                continue
            assert a[2] == b[2]
            assert_same_matrix(a[1], b[1])
        # Every generated configuration is one the native core supports.
        assert not fallbacks, fallbacks
    finally:
        nv_impl._fallback = real_fallback
        nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = old
        nv.set_fallback_warnings(True)


@pytest.mark.parametrize("seed", range(3))
def test_large_random_corpus_all_thread_counts(seed):
    """Bigger corpus: identical output for 1..8 threads, against scikit-learn."""
    rng = np.random.default_rng(seed)
    vocab = np.array(WORDS + [f"w{i}" for i in range(400)])
    docs = [" ".join(rng.choice(vocab, size=rng.integers(0, 60))) for _ in range(3000)]
    unseen = [" ".join(rng.choice(vocab, size=rng.integers(0, 60))) for _ in range(500)]
    for params in ({}, {"ngram_range": (1, 3), "min_df": 2, "max_df": 0.8},
                   {"max_features": 300, "ngram_range": (1, 2)},
                   {"analyzer": "char", "ngram_range": (1, 4), "min_df": 2},
                   {"analyzer": "char_wb", "ngram_range": (2, 5), "max_features": 2000}):
        for threads in (1, 2, 3, 8):
            compare(nv.CountVectorizer, sk.CountVectorizer, params, docs, unseen, (threads, 0))
    for params in ({}, {"ngram_range": (1, 2), "n_features": 2**12},
                   {"analyzer": "char_wb", "ngram_range": (2, 4), "alternate_sign": False}):
        ref = sk.HashingVectorizer(**params).transform(docs)
        for threads in (1, 2, 3, 8):
            old = nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES
            nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = threads, 0
            try:
                assert_same_matrix(nv.HashingVectorizer(**params).transform(docs), ref)
            finally:
                nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = old
