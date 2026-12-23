"""Bit-for-bit parity of vectorizerkit against scikit-learn.

Every case fits both implementations on the same corpus and compares the
matrix type, shape, dtypes, indptr/indices/data arrays, vocabulary_ (content
and insertion order), get_feature_names_out, the set of fitted attributes,
idf_ for TF-IDF, and transform() on unseen documents. Cases marked native
also assert that no NativeFallbackWarning was raised, so a silent fallback
cannot make a native test pass.
"""

from __future__ import annotations

import pickle
import re
import warnings

import numpy as np
import pytest
import scipy.sparse as sp
import sklearn
from sklearn.base import clone
from sklearn.feature_extraction import text as sk

import vectorizerkit as nv
from vectorizerkit import _core

from corpora import CORPORA, TRICKY, edge_docs, synthetic

_CACHE: dict[str, list[str]] = {}


def corpus(name):
    if name not in _CACHE:
        _CACHE[name] = CORPORA[name]()
    return _CACHE[name]


def held_out(name):
    docs = corpus(name)
    # Unseen documents: reversed word order plus OOV and tricky text.
    return [" ".join(reversed(d.split())) for d in docs[:50]] + [TRICKY, "zzzunseen qqq", ""]


def assert_same_matrix(a, b):
    assert type(a) is type(b)
    assert sp.issparse(a) and a.format == b.format == "csr"
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.indices.dtype == b.indices.dtype
    assert a.indptr.dtype == b.indptr.dtype
    assert a.has_sorted_indices == b.has_sorted_indices
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    # Exact equality, including float bits for TF-IDF.
    assert a.data.tobytes() == b.data.tobytes()


def assert_same_fitted(ours, ref):
    assert ours.vocabulary_ == ref.vocabulary_
    assert list(ours.vocabulary_.items()) == list(ref.vocabulary_.items())
    assert [type(v) for v in ours.vocabulary_.values()] == [
        type(v) for v in ref.vocabulary_.values()
    ]
    np.testing.assert_array_equal(ours.get_feature_names_out(), ref.get_feature_names_out())
    ours_attrs = {k for k in vars(ours) if k.endswith("_") and not k.startswith("__")}
    ref_attrs = {k for k in vars(ref) if k.endswith("_") and not k.startswith("__")}
    assert ours_attrs == ref_attrs
    if hasattr(ref, "idf_") and getattr(ref, "use_idf", False):
        assert ours.idf_.tobytes() == ref.idf_.tobytes()


def run_pair(ours_cls, ref_cls, params, docs, unseen, expect_native):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_cls(**params).fit_transform(docs)
    except ValueError:
        # Some corpus/parameter pairs prune every term; then the error must match.
        _raises_same(lambda: ours_cls(**params).fit_transform(docs),
                     lambda: ref_cls(**params).fit_transform(docs))
        return None
    ours = ours_cls(**params)
    ref = ref_cls(**params)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        Xo = ours.fit_transform(docs)
        To = ours.transform(unseen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xr = ref.fit_transform(docs)
        Tr = ref.transform(unseen)
    fallbacks = [w for w in rec if issubclass(w.category, nv.NativeFallbackWarning)]
    if expect_native:
        assert not fallbacks, [str(w.message) for w in fallbacks]
    else:
        assert fallbacks, "expected a NativeFallbackWarning"
    # Non-fallback warnings (e.g. stop-word consistency) must match too.
    others = sorted({str(w.message) for w in rec} - {str(w.message) for w in fallbacks})
    with warnings.catch_warnings(record=True) as rec_ref:
        warnings.simplefilter("always")
        ref_cls(**params).fit_transform(docs)
    assert others == sorted({str(w.message) for w in rec_ref})
    assert_same_matrix(Xo, Xr)
    assert_same_matrix(To, Tr)
    assert_same_fitted(ours, ref)
    return ours


CUSTOM_STOP = ["the", "and", "of", "über", "x", "aa", "Straße"]

NATIVE_COUNT_PARAMS = [
    {},
    {"lowercase": False},
    {"ngram_range": (1, 2)},
    {"ngram_range": (2, 3)},
    {"ngram_range": (1, 3), "lowercase": False},
    {"ngram_range": (3, 3)},
    {"stop_words": "english"},
    {"stop_words": CUSTOM_STOP},
    {"stop_words": "english", "ngram_range": (1, 2)},
    {"min_df": 2},
    {"min_df": 0.01},
    {"max_df": 0.5},
    {"max_df": 5},
    {"min_df": 2, "max_df": 0.9, "ngram_range": (1, 2)},
    {"max_features": 50},
    {"max_features": 7, "ngram_range": (1, 2)},
    {"max_features": 100, "min_df": 2},
    {"binary": True},
    {"dtype": np.float32},
    {"dtype": np.int32, "binary": True},
    {"strip_accents": "ascii"},
    {"strip_accents": "unicode", "lowercase": False},
    {"preprocessor": lambda s: s.replace("a", "o")},
    {"token_pattern": r"\b\w\w+\b"},
]

FALLBACK_COUNT_PARAMS = [
    {"analyzer": "char", "ngram_range": (2, 3)},
    {"analyzer": "char_wb", "ngram_range": (1, 3)},
    {"analyzer": lambda s: s.split()},
    {"tokenizer": str.split, "token_pattern": None},
    {"token_pattern": r"(?u)\b\w+\b"},
]


def _ids(params):
    return ",".join(f"{k}={getattr(v, '__name__', v)}" for k, v in params.items()) or "default"


CORPUS_NAMES = list(CORPORA)


@pytest.mark.parametrize("name", CORPUS_NAMES)
@pytest.mark.parametrize("params", NATIVE_COUNT_PARAMS, ids=_ids)
def test_count_native(name, params):
    docs = corpus(name)
    run_pair(nv.CountVectorizer, sk.CountVectorizer, params, docs, held_out(name), True)


@pytest.mark.parametrize("name", ["synthetic", "unicode"])
@pytest.mark.parametrize("params", FALLBACK_COUNT_PARAMS, ids=_ids)
def test_count_fallback(name, params):
    run_pair(nv.CountVectorizer, sk.CountVectorizer, params, corpus(name), held_out(name), False)


TFIDF_PARAMS = [
    {},
    {"norm": "l1"},
    {"norm": None},
    {"use_idf": False},
    {"smooth_idf": False},
    {"sublinear_tf": True},
    {"ngram_range": (1, 2), "min_df": 2, "stop_words": "english"},
    {"max_features": 64, "binary": True},
    {"dtype": np.float32},
]


@pytest.mark.parametrize("name", ["synthetic", "unicode", "realish"])
@pytest.mark.parametrize("params", TFIDF_PARAMS, ids=_ids)
def test_tfidf_native(name, params):
    run_pair(nv.TfidfVectorizer, sk.TfidfVectorizer, params, corpus(name), held_out(name), True)


def test_tfidf_fallback():
    run_pair(
        nv.TfidfVectorizer,
        sk.TfidfVectorizer,
        {"analyzer": "char_wb", "ngram_range": (2, 4)},
        corpus("synthetic"),
        held_out("synthetic"),
        False,
    )


@pytest.mark.parametrize("vocab_kind", ["list", "dict", "set", "dict_shuffled"])
@pytest.mark.parametrize("name", ["synthetic", "unicode"])
def test_fixed_vocabulary(name, vocab_kind):
    docs = corpus(name)
    terms = list(sk.CountVectorizer(max_features=200).fit(docs).vocabulary_)
    terms += ["notinanydoc", "Upper", "two words"]
    if vocab_kind == "list":
        vocab = terms
    elif vocab_kind == "set":
        vocab = set(terms)
    elif vocab_kind == "dict":
        vocab = {t: i for i, t in enumerate(terms)}
    else:
        rng = np.random.default_rng(0)
        perm = rng.permutation(len(terms))
        vocab = {t: int(perm[i]) for i, t in enumerate(terms)}
    for cls in (nv.CountVectorizer, nv.TfidfVectorizer):
        ref_cls = getattr(sk, cls.__name__)
        run_pair(cls, ref_cls, {"vocabulary": vocab, "ngram_range": (1, 2)}, docs,
                 held_out(name), True)


def test_bytes_and_input_modes(tmp_path):
    docs = corpus("unicode")[:80]
    run_pair(nv.CountVectorizer, sk.CountVectorizer, {}, [d.encode("utf-8") for d in docs],
             [d.encode() for d in held_out("unicode")], True)
    latin = [d.encode("latin-1", "replace") for d in corpus("synthetic")[:50]]
    run_pair(nv.CountVectorizer, sk.CountVectorizer,
             {"encoding": "latin-1"}, latin, latin[:5], True)
    paths = []
    for i, d in enumerate(docs[:20]):
        p = tmp_path / f"{i}.txt"
        p.write_text(d, encoding="utf-8")
        paths.append(str(p))
    run_pair(nv.CountVectorizer, sk.CountVectorizer, {"input": "filename"}, paths, paths[:3], True)


def test_generator_input_and_sparse_interface():
    docs = corpus("synthetic")
    a = nv.CountVectorizer().fit_transform(d for d in docs)
    b = sk.CountVectorizer().fit_transform(docs)
    assert_same_matrix(a, b)
    with sklearn.config_context(sparse_interface="sparray"):
        a = nv.TfidfVectorizer().fit_transform(docs)
        b = sk.TfidfVectorizer().fit_transform(docs)
    assert isinstance(a, sp.csr_array)
    assert_same_matrix(a, b)


def test_lone_surrogates_fall_back():
    docs = ["good doc here", "bad \ud800 doc", "another good one"]
    run_pair(nv.CountVectorizer, sk.CountVectorizer, {}, docs, docs, False)


def _raises_same(fn_ours, fn_ref):
    with pytest.raises(Exception) as ref_exc:
        fn_ref()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", nv.NativeFallbackWarning)
        with pytest.raises(type(ref_exc.value)) as our_exc:
            fn_ours()
    assert str(our_exc.value) == str(ref_exc.value)


@pytest.mark.parametrize(
    "params, docs",
    [
        ({"stop_words": ["only", "stop"]}, ["only stop", "stop only stop"]),
        ({}, ["a b c", "", "!"]),
        ({"min_df": 5}, ["aa bb", "cc dd"]),
        ({"min_df": 3, "max_df": 1}, ["aa bb", "cc dd"]),
        ({"ngram_range": (2, 1)}, ["aa bb"]),
        ({}, "a single string"),
        ({}, ["fine", np.nan]),
        ({}, ["fine", 3]),
        ({"preprocessor": lambda s: 1 / 0}, ["aa"]),
        ({"vocabulary": {"aa": 0, "bb": 0}}, ["aa"]),
        ({"vocabulary": {"aa": 0, "bb": 2}}, ["aa"]),
        ({"vocabulary": []}, ["aa"]),
    ],
)
def test_errors_match(params, docs):
    _raises_same(lambda: nv.CountVectorizer(**params).fit_transform(docs),
                 lambda: sk.CountVectorizer(**params).fit_transform(docs))


def test_not_fitted_matches():
    _raises_same(lambda: nv.CountVectorizer().transform(["aa"]),
                 lambda: sk.CountVectorizer().transform(["aa"]))


def test_estimator_api():
    docs = corpus("synthetic")
    v = nv.TfidfVectorizer(ngram_range=(1, 2), min_df=2)
    assert v.get_params() == sk.TfidfVectorizer(ngram_range=(1, 2), min_df=2).get_params()
    c = clone(v)
    assert type(c) is nv.TfidfVectorizer
    v.fit(docs)
    w = pickle.loads(pickle.dumps(v))
    assert_same_matrix(w.transform(docs[:20]), v.transform(docs[:20]))
    assert repr(nv.CountVectorizer(min_df=3)) == "CountVectorizer(min_df=3)"


def test_hashing_fallback():
    docs = corpus("unicode")
    for params in ({}, {"n_features": 2**10, "alternate_sign": False, "norm": "l1"}):
        with pytest.warns(nv.NativeFallbackWarning):
            a = nv.HashingVectorizer(**params).fit_transform(docs)
        b = sk.HashingVectorizer(**params).fit_transform(docs)
        assert_same_matrix(a, b)


def test_tokenizer_every_code_point():
    """The native tokenizer agrees with re on every non-surrogate code point."""
    pat = re.compile(r"(?u)\b\w\w+\b")
    pieces = []
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        c = chr(cp)
        # c inside a word, doubled alone, and next to a non-word char.
        pieces.append(f"a{c}b {c}{c} {c}! ")
    s = "".join(pieces)
    assert _core.tokenize(s) == pat.findall(s)


def test_tokenizer_fuzz():
    pat = re.compile(r"(?u)\b\w\w+\b")
    for d in corpus("fuzz") + corpus("unicode") + edge_docs() + synthetic(50):
        assert _core.tokenize(d) == pat.findall(d)


@pytest.mark.parametrize("n_unseen", [1, 5, 2000])
def test_transform_dict_and_table_paths(n_unseen):
    """Small batches read the fitted dict directly; large ones build a table."""
    docs = corpus("synthetic")
    unseen = (held_out("synthetic") * 50)[:n_unseen]
    for params in ({}, {"ngram_range": (1, 2), "min_df": 2}, {"max_features": 300}):
        ours = nv.CountVectorizer(**params).fit(docs)
        ref = sk.CountVectorizer(**params).fit(docs)
        assert_same_matrix(ours.transform(unseen), ref.transform(unseen))
