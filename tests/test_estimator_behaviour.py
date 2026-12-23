"""Estimator behaviour beyond the output arrays, compared with scikit-learn.

clone, get_params/set_params, pickling and deepcopy, use inside Pipeline and
GridSearchCV (also with worker processes), unusual inputs (generators,
tuples, numpy arrays, empty corpora, all-empty documents), refitting,
warnings, scikit-learn's estimator checks, determinism across thread counts,
concurrent use from Python threads, and memory across repeated fits.
"""

from __future__ import annotations

import copy
import gc
import pickle
import random
import sys
import threading
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.feature_extraction import text as sk
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.estimator_checks import check_estimator

import vectorizerkit as nv
from vectorizerkit import _vectorizers as nv_impl

from corpora import synthetic
from test_parity import _raises_same, assert_same_fitted, assert_same_matrix

CLASSES = ["CountVectorizer", "TfidfVectorizer", "HashingVectorizer"]
DOCS = synthetic(300, seed=3)
LABELS = [len(d) % 2 for d in DOCS]


def pair(name, **params):
    return getattr(nv, name)(**params), getattr(sk, name)(**params)


@pytest.mark.parametrize("name", CLASSES)
def test_params_clone_and_repr(name):
    ours, ref = pair(name, ngram_range=(1, 2), lowercase=False)
    assert ours.get_params() == ref.get_params()
    assert repr(ours) == repr(ref)
    c = clone(ours)
    assert type(c) is type(ours) and c.get_params() == ours.get_params()
    ours.set_params(ngram_range=(1, 3), binary=True)
    ref.set_params(ngram_range=(1, 3), binary=True)
    assert ours.get_params() == ref.get_params()


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
def test_pickle_and_deepcopy(name):
    ours, ref = pair(name, ngram_range=(1, 2), min_df=2)
    ours.fit(DOCS)
    ref.fit(DOCS)
    for clone_of in (lambda e: pickle.loads(pickle.dumps(e)), copy.deepcopy):
        o2 = clone_of(ours)
        assert type(o2) is type(ours)
        assert_same_fitted(o2, ref)
        assert_same_matrix(o2.transform(DOCS[:40]), ref.transform(DOCS[:40]))
        # A copy refits exactly like a fresh estimator.
        assert_same_matrix(o2.fit_transform(DOCS[50:]), clone(ref).fit_transform(DOCS[50:]))
    # The pickle carries the same state as scikit-learn's. scikit-learn adds
    # its version stamp only for classes defined in its own modules.
    assert set(ours.__getstate__()) == set(ref.__getstate__()) - {"_sklearn_version"}
    # Unfitted round-trip.
    u = pickle.loads(pickle.dumps(getattr(nv, name)(max_features=10)))
    assert u.get_params() == getattr(sk, name)(max_features=10).get_params()


def test_hashing_pickle():
    ours, ref = pair("HashingVectorizer", n_features=2**12)
    o2 = pickle.loads(pickle.dumps(ours))
    assert_same_matrix(o2.transform(DOCS), ref.transform(DOCS))


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_pipeline_and_grid_search(n_jobs):
    grid = {"vec__ngram_range": [(1, 1), (1, 2)], "vec__min_df": [1, 2], "clf__C": [0.5, 2.0]}
    results = []
    for mod in (nv, sk):
        pipe = Pipeline([("vec", mod.TfidfVectorizer()), ("clf", LogisticRegression(max_iter=500))])
        gs = GridSearchCV(pipe, grid, cv=3, n_jobs=n_jobs).fit(DOCS, LABELS)
        results.append(gs)
    ours, ref = results
    assert ours.best_params_ == ref.best_params_
    np.testing.assert_array_equal(ours.cv_results_["mean_test_score"],
                                  ref.cv_results_["mean_test_score"])
    np.testing.assert_array_equal(ours.predict_proba(DOCS[:30]), ref.predict_proba(DOCS[:30]))
    assert type(ours.best_estimator_.named_steps["vec"]) is nv.TfidfVectorizer


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize(
    "make",
    [
        lambda d: (x for x in d),
        tuple,
        lambda d: np.array(d, dtype=object),
        lambda d: np.array(d),
        lambda d: iter(list(d)),
    ],
    ids=["generator", "tuple", "ndarray-object", "ndarray-str", "iterator"],
)
def test_input_containers(name, make):
    ours, ref = pair(name, ngram_range=(1, 2))
    assert_same_matrix(ours.fit_transform(make(DOCS)), ref.fit_transform(make(DOCS)))
    assert_same_fitted(ours, ref)
    assert_same_matrix(ours.transform(make(DOCS[:20])), ref.transform(make(DOCS[:20])))


@pytest.mark.parametrize("name", ["CountVectorizer", "TfidfVectorizer"])
@pytest.mark.parametrize(
    "docs",
    [[], [""], ["", "", " "], ["!!", "?"], ["a", "b c"], ["solo"], ["ab"] * 3],
    ids=["empty", "one-empty", "all-blank", "punct", "short-tokens", "one-doc", "repeat"],
)
@pytest.mark.parametrize("params", [{}, {"ngram_range": (2, 3)}, {"min_df": 2}, {"max_df": 0.5}])
def test_degenerate_corpora(name, docs, params):
    ours, ref = pair(name, **params)
    try:
        expected = ref.fit_transform(docs)
    except Exception:
        _raises_same(lambda: getattr(nv, name)(**params).fit_transform(docs),
                     lambda: getattr(sk, name)(**params).fit_transform(docs))
        return
    assert_same_matrix(ours.fit_transform(docs), expected)
    assert_same_fitted(ours, ref)
    for unseen in ([""], []):
        try:
            expected_t = ref.transform(unseen)
        except Exception:
            _raises_same(lambda: ours.transform(unseen), lambda: ref.transform(unseen))
            continue
        assert_same_matrix(ours.transform(unseen), expected_t)


def test_refit_and_fit_then_transform():
    ours, ref = pair("CountVectorizer", ngram_range=(1, 2), min_df=2)
    for docs in (DOCS, DOCS[:100], synthetic(80, seed=11), DOCS):
        assert_same_matrix(ours.fit_transform(docs), ref.fit_transform(docs))
        assert_same_fitted(ours, ref)
    a = nv.CountVectorizer(ngram_range=(1, 2)).fit(DOCS).transform(DOCS)
    b = sk.CountVectorizer(ngram_range=(1, 2)).fit(DOCS).transform(DOCS)
    assert_same_matrix(a, b)


@pytest.mark.parametrize(
    "name, params",
    [
        ("HashingVectorizer", {}),
        ("CountVectorizer", {"analyzer": "char", "ngram_range": (2, 3)}),
        ("CountVectorizer", {"tokenizer": str.split, "token_pattern": None}),
        ("CountVectorizer", {}),
        ("TfidfVectorizer", {"ngram_range": (1, 2)}),
    ],
)
def test_no_extra_warnings_by_default(name, params):
    """With default settings only scikit-learn's own warnings are raised."""
    nv.set_fallback_warnings(False)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ours = getattr(nv, name)(**params)
            ours.fit_transform(DOCS)
            ours.transform(DOCS[:5])
    finally:
        nv.set_fallback_warnings(True)


@pytest.mark.parametrize("name", CLASSES)
def test_check_estimator_same_as_sklearn(name):
    """scikit-learn's estimator checks give the same verdicts as for its class.

    (For string-input estimators scikit-learn skips most checks.)
    """
    def verdicts(est):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sorted((r["check_name"], r["status"]) for r in check_estimator(est, on_fail=None))

    ours, ref = pair(name)
    assert verdicts(ours) == verdicts(ref)


def _big_corpus(n=6000, seed=0):
    rng = random.Random(seed)
    words = ["".join(rng.choices("abcdefghijklmnop", k=rng.randint(2, 7))) for _ in range(3000)]
    weights = [1 / (i + 1) for i in range(len(words))]
    return [" ".join(rng.choices(words, weights, k=rng.randint(0, 120))) for _ in range(n)]


BIG = _big_corpus()


def _with_threads(n):
    class Ctx:
        def __enter__(self):
            self.old = nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES
            nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = n, 0

        def __exit__(self, *exc):
            nv_impl._num_threads, nv_impl._PARALLEL_MIN_BYTES = self.old

    return Ctx()


@pytest.mark.parametrize("params", [{}, {"ngram_range": (1, 3), "min_df": 2}])
def test_identical_across_thread_counts_and_runs(params):
    ref = sk.CountVectorizer(**params)
    expected = ref.fit_transform(BIG)
    expected_t = ref.transform(BIG[:1000])
    for n in (1, 2, 3, 4, 7, 16):
        for _ in range(2):
            with _with_threads(n):
                ours = nv.CountVectorizer(**params)
                assert_same_matrix(ours.fit_transform(BIG), expected)
                assert_same_fitted(ours, ref)
                assert_same_matrix(ours.transform(BIG[:1000]), expected_t)


def test_concurrent_python_threads():
    """Several Python threads fitting and transforming at once."""
    configs = [{}, {"ngram_range": (1, 2)}, {"min_df": 3}, {"ngram_range": (2, 2), "max_features": 500}]
    expected = {}
    for i, p in enumerate(configs):
        ref = sk.CountVectorizer(**p)
        expected[i] = (ref.fit_transform(BIG), ref.transform(BIG[:500]), ref)
    shared = nv.CountVectorizer(ngram_range=(1, 2)).fit(BIG)
    shared_ref = sk.CountVectorizer(ngram_range=(1, 2)).fit(BIG).transform(BIG[:2000])
    errors = []

    def work(i):
        try:
            for _ in range(3):
                ours = nv.CountVectorizer(**configs[i % len(configs)])
                X, T, ref = expected[i % len(configs)]
                assert_same_matrix(ours.fit_transform(BIG), X)
                assert_same_fitted(ours, ref)
                assert_same_matrix(ours.transform(BIG[:500]), T)
                # One fitted estimator shared by every thread.
                assert_same_matrix(shared.transform(BIG[:2000]), shared_ref)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    with _with_threads(3):
        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, errors[0]


def _rss_mb():
    with open("/proc/self/statm") as f:
        pages = int(f.read().split()[1])
    import resource

    return pages * resource.getpagesize() / 2**20


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_repeated_fit_does_not_grow_memory():
    def run():
        with _with_threads(4):
            v = nv.TfidfVectorizer(ngram_range=(1, 2), min_df=2)
            v.fit_transform(BIG)
            v.transform(BIG[:2000])
            nv.CountVectorizer(vocabulary=v.vocabulary_).transform(BIG[:3000])

    for _ in range(5):  # warm up allocator pools
        run()
    gc.collect()
    before = _rss_mb()
    for _ in range(40):
        run()
    gc.collect()
    growth = _rss_mb() - before
    assert growth < 25, f"RSS grew by {growth:.1f} MB over 40 fits"
