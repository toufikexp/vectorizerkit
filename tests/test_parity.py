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
    # Same instance attributes, fitted or private (nothing extra left behind).
    assert set(vars(ours)) == set(vars(ref))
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

NATIVE_CHAR_PARAMS = [
    {"analyzer": "char"},
    {"analyzer": "char", "ngram_range": (2, 3)},
    {"analyzer": "char", "ngram_range": (1, 5), "min_df": 2},
    {"analyzer": "char", "ngram_range": (4, 4), "lowercase": False},
    {"analyzer": "char", "ngram_range": (1, 3), "strip_accents": "unicode", "max_features": 300},
    {"analyzer": "char", "ngram_range": (2, 2), "max_df": 0.5, "binary": True},
    {"analyzer": "char_wb"},
    {"analyzer": "char_wb", "ngram_range": (1, 3)},
    {"analyzer": "char_wb", "ngram_range": (2, 5), "min_df": 3},
    {"analyzer": "char_wb", "ngram_range": (3, 6), "strip_accents": "ascii", "lowercase": False},
    {"analyzer": "char_wb", "ngram_range": (5, 9), "dtype": np.float32},
    # The char analyzers ignore these parameters (scikit-learn warns).
    {"analyzer": "char", "ngram_range": (1, 2), "stop_words": "english"},
    {"analyzer": "char_wb", "tokenizer": str.split, "token_pattern": None},
    {"analyzer": "char", "token_pattern": r"\S+"},
    {"analyzer": "char_wb", "preprocessor": lambda s: s.replace("a", "  ")},
]

FALLBACK_COUNT_PARAMS = [
    {"analyzer": lambda s: s.split()},
    {"tokenizer": str.split, "token_pattern": None},
    {"token_pattern": r"(?u)\b\w+\b"},
    {"analyzer": "char", "ngram_range": (0, 2)},
]


def _ids(params):
    return ",".join(f"{k}={getattr(v, '__name__', v)}" for k, v in params.items()) or "default"


CORPUS_NAMES = list(CORPORA)


@pytest.mark.parametrize("name", CORPUS_NAMES)
@pytest.mark.parametrize("params", NATIVE_COUNT_PARAMS, ids=_ids)
def test_count_native(name, params):
    docs = corpus(name)
    run_pair(nv.CountVectorizer, sk.CountVectorizer, params, docs, held_out(name), True)


@pytest.mark.parametrize("name", CORPUS_NAMES)
@pytest.mark.parametrize("params", NATIVE_CHAR_PARAMS, ids=_ids)
def test_count_char_native(name, params):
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
    {"analyzer": "char_wb", "ngram_range": (2, 4)},
    {"analyzer": "char", "ngram_range": (1, 3), "sublinear_tf": True, "min_df": 2},
]


@pytest.mark.parametrize("name", ["synthetic", "unicode", "realish"])
@pytest.mark.parametrize("params", TFIDF_PARAMS, ids=_ids)
def test_tfidf_native(name, params):
    run_pair(nv.TfidfVectorizer, sk.TfidfVectorizer, params, corpus(name), held_out(name), True)


def test_tfidf_fallback():
    run_pair(
        nv.TfidfVectorizer,
        sk.TfidfVectorizer,
        {"analyzer": lambda s: s.split(), "ngram_range": (2, 4)},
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


@pytest.mark.parametrize("analyzer", ["char", "char_wb"])
@pytest.mark.parametrize("name", ["synthetic", "unicode"])
def test_fixed_vocabulary_char(name, analyzer):
    docs = corpus(name)
    terms = list(sk.CountVectorizer(analyzer=analyzer, ngram_range=(1, 3), max_features=300)
                 .fit(docs).vocabulary_)
    terms += ["notinanydoc", " a", "e ", "Up"]
    for cls in (nv.CountVectorizer, nv.TfidfVectorizer):
        ref_cls = getattr(sk, cls.__name__)
        run_pair(cls, ref_cls, {"vocabulary": terms, "analyzer": analyzer, "ngram_range": (1, 3)},
                 docs, held_out(name), True)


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
    run_pair(nv.CountVectorizer, sk.CountVectorizer, {"input": "filename", "analyzer": "char_wb"},
             paths, paths[:3], True)
    for cls in ("CountVectorizer", "HashingVectorizer"):
        for analyzer in ("word", "char"):
            a = getattr(nv, cls)(input="filename", analyzer=analyzer).fit_transform(paths)
            b = getattr(sk, cls)(input="filename", analyzer=analyzer).fit_transform(paths)
            assert_same_matrix(a, b)


class _TextFile:
    """A file object whose contents can be read once."""

    def __init__(self, text):
        self._text = text

    def read(self):
        text, self._text = self._text, ""
        return text


@pytest.mark.parametrize("cls", ["CountVectorizer", "TfidfVectorizer", "HashingVectorizer"])
@pytest.mark.parametrize("analyzer", ["word", "char_wb"])
def test_input_file_objects(cls, analyzer):
    """input="file" reads each file once, also when a batch falls back."""
    texts = corpus("unicode")[:40]
    for bad in (None, "lone \ud800 surrogate"):
        docs = texts + ([bad] if bad else [])
        ours = getattr(nv, cls)(input="file", analyzer=analyzer)
        ref = getattr(sk, cls)(input="file", analyzer=analyzer)
        try:
            ref.fit_transform([_TextFile(t) for t in docs])
        except UnicodeEncodeError:
            # HashingVectorizer encodes features to UTF-8 and fails on the
            # surrogate inside a character n-gram; the error must match.
            _raises_same(lambda: ours.fit_transform([_TextFile(t) for t in docs]),
                         lambda: ref.fit_transform([_TextFile(t) for t in docs]))
            continue
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            a = ours.fit_transform([_TextFile(t) for t in docs])
        b = ref.fit_transform([_TextFile(t) for t in docs])
        assert_same_matrix(a, b)
        fell_back = any(issubclass(w.category, nv.NativeFallbackWarning) for w in rec)
        assert fell_back == (bad is not None)
        assert_same_matrix(ours.transform([_TextFile(t) for t in docs]),
                           ref.transform([_TextFile(t) for t in docs]))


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


@pytest.mark.parametrize("analyzer", ["word", "char", "char_wb"])
def test_lone_surrogates_fall_back(analyzer):
    docs = ["good doc here", "bad \ud800 doc", "another good one"]
    run_pair(nv.CountVectorizer, sk.CountVectorizer, {"analyzer": analyzer}, docs, docs, False)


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
        ({"analyzer": "char", "ngram_range": (3, 2)}, ["aa bb"]),
        ({"analyzer": "char_wb"}, ["fine", np.nan]),
        ({"analyzer": "char"}, ["fine", 3]),
        ({"analyzer": "char", "min_df": 5}, ["aa bb", "cc dd"]),
        ({"analyzer": "char_wb", "preprocessor": lambda s: 1 / 0}, ["aa"]),
        ({"analyzer": "char"}, ["", ""]),
        ({"ngram_range": (1.0, 2.0)}, ["aa bb"]),
        ({"analyzer": "char", "ngram_range": (1, 2.5)}, ["aa bb"]),
        ({"analyzer": "bogus"}, ["aa"]),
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


HASHING_PARAMS = [
    {},
    {"ngram_range": (1, 2)},
    {"ngram_range": (2, 4), "lowercase": False},
    {"n_features": 2**10, "alternate_sign": False, "norm": "l1"},
    {"n_features": 1},
    {"n_features": 3, "norm": None},
    {"n_features": 2**31 - 2},
    {"n_features": np.int64(2**18)},
    {"alternate_sign": False, "norm": None, "binary": True},
    {"binary": True},
    {"stop_words": "english", "ngram_range": (1, 3)},
    {"stop_words": CUSTOM_STOP},
    {"strip_accents": "unicode"},
    {"preprocessor": lambda s: s.replace("a", "o")},
    {"dtype": np.float32},
    {"dtype": np.float32, "norm": "l1", "ngram_range": (1, 2)},
    {"dtype": np.int64, "norm": None},
    {"dtype": np.int32, "norm": None, "alternate_sign": False},
    {"dtype": "float64"},
    {"token_pattern": r"\b\w\w+\b"},
    {"analyzer": "char"},
    {"analyzer": "char", "ngram_range": (1, 4), "n_features": 2**12},
    {"analyzer": "char_wb", "ngram_range": (2, 5)},
    {"analyzer": "char_wb", "ngram_range": (3, 3), "alternate_sign": False, "norm": None},
    {"analyzer": "char_wb", "ngram_range": (1, 2), "dtype": np.float32, "binary": True},
    {"analyzer": "char", "stop_words": "english", "tokenizer": str.split},
]

HASHING_FALLBACK_PARAMS = [
    {"analyzer": lambda s: s.split()},
    {"tokenizer": str.split, "token_pattern": None},
    {"token_pattern": r"(?u)\b\w+\b"},
    {"dtype": np.int16, "norm": None},
    {"dtype": np.int8, "norm": None},
    {"dtype": np.bool_, "norm": None},
    {"analyzer": "char", "ngram_range": (0, 2)},
]


def run_hashing(params, docs, expect_native):
    ours = nv.HashingVectorizer(**params)
    ref = sk.HashingVectorizer(**params)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        a = ours.fit_transform(docs)
        a2 = ours.transform(docs[:7])
    fallbacks = [w for w in rec if issubclass(w.category, nv.NativeFallbackWarning)]
    others = sorted({str(w.message) for w in rec} - {str(w.message) for w in fallbacks})
    with warnings.catch_warnings(record=True) as rec_ref:
        warnings.simplefilter("always")
        b = ref.fit_transform(docs)
        b2 = ref.transform(docs[:7])
    assert others == sorted({str(w.message) for w in rec_ref})
    if expect_native:
        assert not fallbacks, [str(w.message) for w in fallbacks]
    else:
        assert fallbacks, "expected a NativeFallbackWarning"
    assert_same_matrix(a, b)
    assert_same_matrix(a2, b2)
    assert a.has_canonical_format == b.has_canonical_format
    assert set(vars(ours)) == set(vars(ref))


@pytest.mark.parametrize("name", CORPUS_NAMES)
@pytest.mark.parametrize("params", HASHING_PARAMS, ids=_ids)
def test_hashing_native(name, params):
    run_hashing(params, corpus(name), True)


@pytest.mark.parametrize("params", HASHING_FALLBACK_PARAMS, ids=_ids)
def test_hashing_fallback(params):
    run_hashing(params, corpus("unicode"), False)


def test_hashing_sparse_interface_and_inputs():
    docs = corpus("synthetic")
    with sklearn.config_context(sparse_interface="spmatrix"):
        a = nv.HashingVectorizer().transform(docs)
        b = sk.HashingVectorizer().transform(docs)
    assert isinstance(a, sp.csr_matrix) and not isinstance(a, sp.csr_array)
    assert_same_matrix(a, b)
    for make in (lambda: (d for d in docs), lambda: tuple(docs), lambda: np.array(docs, dtype=object)):
        assert_same_matrix(nv.HashingVectorizer().transform(make()),
                           sk.HashingVectorizer().transform(make()))
    enc = [d.encode("utf-8") for d in corpus("unicode")]
    assert_same_matrix(nv.HashingVectorizer(analyzer="char").transform(enc),
                       sk.HashingVectorizer(analyzer="char").transform(enc))


@pytest.mark.parametrize(
    "params, docs",
    [
        ({}, []),
        ({}, "a single string"),
        ({}, ["fine", np.nan]),
        ({"analyzer": "char"}, ["fine", 3]),
        ({"ngram_range": (2, 1)}, ["aa bb"]),
        ({"ngram_range": (1.0, 2.0)}, ["aa bb"]),
        ({"preprocessor": lambda s: 1 / 0}, ["aa"]),
        ({"norm": "l3"}, ["aa"]),
        ({"n_features": 0}, ["aa"]),
        ({"n_features": 2.0**10}, ["aa"]),
        ({"analyzer": "bogus"}, ["aa"]),
        ({"alternate_sign": "yes"}, ["aa"]),
        ({"dtype": np.float16, "norm": None}, ["aa"]),
        ({"n_features": 2**31 - 1}, ["aa"]),
        ({"n_features": 2**31}, ["aa"]),
    ],
)
@pytest.mark.parametrize("method", ["fit_transform", "transform"])
def test_hashing_errors_match(params, docs, method):
    """Same error, or the same result where transform() skips validation."""
    if method == "transform" and params.get("n_features") == 0:
        # transform() does not validate parameters; scikit-learn's own code
        # divides by zero there (SIGFPE), and so does the fallback.
        pytest.skip("crashes the interpreter in scikit-learn itself")
    ours = lambda: getattr(nv.HashingVectorizer(**params), method)(docs)  # noqa: E731
    ref = lambda: getattr(sk.HashingVectorizer(**params), method)(docs)  # noqa: E731
    try:
        expected = ref()
    except Exception:  # noqa: BLE001
        _raises_same(ours, ref)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", nv.NativeFallbackWarning)
        assert_same_matrix(ours(), expected)


def test_murmurhash_matches_sklearn():
    from sklearn.utils import murmurhash3_32

    rng = np.random.default_rng(0)
    keys = [rng.bytes(int(n)) for n in rng.integers(0, 40, size=20000)]
    keys += ["é".encode(), "中文".encode(), b"", b"\x00", b"\xff" * 7]
    for k in keys:
        assert _core.murmurhash3_32(k) == murmurhash3_32(k, seed=0)


def test_hashing_int_min_column():
    """The one hash value whose absolute value overflows (h == -2**31)."""
    from sklearn.utils import murmurhash3_32

    key = "aaaiTBFZ"  # found by inverting MurmurHash3 for a two-block key
    assert murmurhash3_32(key.encode(), seed=0) == -(2**31)
    docs = [key, f"{key} {key} other", "x " + key]
    for n_features in (1, 7, 2**20, 2**31 - 2):
        for alternate_sign in (True, False):
            params = {"n_features": n_features, "norm": None, "lowercase": False,
                      "alternate_sign": alternate_sign}
            assert_same_matrix(nv.HashingVectorizer(**params).transform(docs),
                               sk.HashingVectorizer(**params).transform(docs))


def test_char_ngrams_every_code_point():
    """The char analyzers agree with scikit-learn on every code point."""
    cps = [chr(c) for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    cases = [
        ("".join(cps), "char", (1, 2)),
        ("  ".join(cps), "char", (1, 3)),
        (" x ".join(cps), "char_wb", (1, 3)),
        ("y".join(cps), "char_wb", (2, 2)),
    ]
    for text, analyzer, (lo, hi) in cases:
        v = sk.CountVectorizer(analyzer=analyzer, ngram_range=(lo, hi))
        ref = (v._char_ngrams if analyzer == "char" else v._char_wb_ngrams)(text)
        mode = _core.ANALYZER_CHAR if analyzer == "char" else _core.ANALYZER_CHAR_WB
        assert _core.char_ngrams(text, mode, lo, hi) == ref


def test_char_ngrams_fuzz():
    rng = np.random.default_rng(0)
    alphabet = list("ab c.\t\n\r\x0b\x0c") + ["\x1c", "\x1f", "\x85", "\xa0", "\u1680",
                                         "\u2000", "\u2028", "\u3000", "\u200b", "é",
                                         "e\u0301", "中", "😀", "  "]
    for _ in range(5000):
        text = "".join(rng.choice(alphabet, size=int(rng.integers(0, 16))))
        lo = int(rng.integers(1, 5))
        hi = lo + int(rng.integers(0, 4))
        for analyzer, mode in (("char", _core.ANALYZER_CHAR), ("char_wb", _core.ANALYZER_CHAR_WB)):
            v = sk.CountVectorizer(analyzer=analyzer, ngram_range=(lo, hi))
            ref = (v._char_ngrams if analyzer == "char" else v._char_wb_ngrams)(text)
            assert _core.char_ngrams(text, mode, lo, hi) == ref, (text, analyzer, lo, hi)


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
    for params in ({}, {"ngram_range": (1, 2), "min_df": 2}, {"max_features": 300},
                   {"analyzer": "char_wb", "ngram_range": (2, 5)},
                   {"analyzer": "char", "ngram_range": (1, 3), "min_df": 2}):
        ours = nv.CountVectorizer(**params).fit(docs)
        ref = sk.CountVectorizer(**params).fit(docs)
        assert_same_matrix(ours.transform(unseen), ref.transform(unseen))
