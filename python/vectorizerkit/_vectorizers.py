"""Drop-in subclasses of scikit-learn's text vectorizers.

Each class inherits scikit-learn's own class, so constructor signatures,
parameter validation, get_params/set_params, pickling, max_features, binary,
dtype and the TF-IDF weighting are scikit-learn's code. ``_count_vocab`` is
replaced by the native core when the configuration is one the core
reproduces exactly; when fitting, the core also applies the min_df/max_df
bounds and the sort that ``_limit_features`` and ``_sort_features`` would
apply, so those see an already-final vocabulary. In HashingVectorizer, the
analysis and FeatureHasher step of ``transform`` runs in the core; scipy's
``sum_duplicates`` and scikit-learn's ``normalize`` still run on its
output. Every other configuration
runs scikit-learn's own implementation and logs the reason on the
``vectorizerkit`` logger (DEBUG); :func:`set_fallback_warnings` turns that
into a :class:`NativeFallbackWarning`.
"""

from __future__ import annotations

import logging
import os
import threading
import warnings
from itertools import compress
from numbers import Integral

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction import text as _sktext
from sklearn.utils._sparse import _align_api_if_sparse
from sklearn.utils.fixes import _IS_32BIT

from . import _core

__all__ = [
    "CountVectorizer",
    "TfidfVectorizer",
    "HashingVectorizer",
    "NativeFallbackWarning",
    "get_num_threads",
    "set_num_threads",
    "set_fallback_warnings",
]

_log = logging.getLogger("vectorizerkit")

# Patterns that the native tokenizer reproduces. For str patterns in
# Python 3, (?u) is the default, so both spell the same regex.
_NATIVE_TOKEN_PATTERNS = frozenset({r"(?u)\b\w\w+\b", r"\b\w\w+\b"})


_INT32_MAX = int(np.iinfo(np.int32).max)

_WORD = _core.ANALYZER_WORD
_CHAR_MODES = {"char": _core.ANALYZER_CHAR, "char_wb": _core.ANALYZER_CHAR_WB}

# FeatureHasher dtypes whose sum_duplicates the core reproduces exactly: the
# summed values are integers, exact in these types (float32 up to 2**24
# features per entry, checked per call).
_HASH_DTYPES = frozenset(np.dtype(t) for t in (np.float64, np.float32, np.int64, np.int32))
_FLOAT32_EXACT = 1 << 24


def _analyzer_mode(est):
    """The core's analyzer mode for est's configuration, or None.

    Only plain attribute checks, so that unusual values reach scikit-learn's
    own code and fail (or not) exactly as they do there.
    """
    analyzer = est.analyzer
    if type(analyzer) is not str:
        return None
    if type(est.input) is not str or type(est.lowercase) not in (bool, np.bool_):
        return None
    if analyzer == "word":
        tp = est.token_pattern
        if est.tokenizer is None and type(tp) is str and tp in _NATIVE_TOKEN_PATTERNS:
            return _WORD
        return None
    # The char analyzers ignore tokenizer, token_pattern and stop_words.
    return _CHAR_MODES.get(analyzer)


def _is_int(v):
    return isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_))


def _ngram_bounds(ngram_range):
    """(min_n, max_n) as ints if the core supports them, else None.

    Other values (floats, bools, 0, bounds past 2**31) keep scikit-learn's
    behaviour, errors included.
    """
    if type(ngram_range) is tuple and len(ngram_range) == 2:  # the usual case
        lo, hi = ngram_range
        if type(lo) is int and type(hi) is int:
            return ngram_range if 1 <= lo <= hi <= _INT32_MAX else None
    try:
        lo, hi = ngram_range
    except (TypeError, ValueError):
        return None
    if not (_is_int(lo) and _is_int(hi)):
        return None
    lo, hi = int(lo), int(hi)
    if not 1 <= lo <= hi <= _INT32_MAX:
        return None
    return lo, hi


def _repr(v):
    try:
        return repr(v)
    except Exception:  # noqa: BLE001 - only used in a log message
        return f"<{type(v).__name__}>"


def _unsupported_reason(est):
    analyzer = est.analyzer
    if callable(analyzer):
        return "a callable analyzer is not native"
    if type(analyzer) is not str or (analyzer != "word" and analyzer not in _CHAR_MODES):
        return f"analyzer={_repr(analyzer)} is not native"
    if type(est.input) is not str:
        return f"input={_repr(est.input)} is not native"
    if type(est.lowercase) not in (bool, np.bool_):
        return f"lowercase={_repr(est.lowercase)} is not native"
    if analyzer == "word":
        if est.tokenizer is not None:
            return "a custom tokenizer is not native"
        tp = est.token_pattern
        if not (type(tp) is str and tp in _NATIVE_TOKEN_PATTERNS):
            return f"token_pattern={_repr(tp)} is not native"
    return f"ngram_range={_repr(est.ngram_range)} is not native"


class _ReadOnce:
    """A file-like document whose read() result is kept.

    With input="file", decoding reads the file object. If the core then
    hands the batch to scikit-learn's code, that code decodes again; the
    proxy gives it the same contents instead of an exhausted file. Reads still
    happen lazily, in scikit-learn's order, so errors are the same.
    """

    __slots__ = ("_doc", "_read", "_value")

    def __init__(self, doc):
        self._doc = doc
        self._read = False

    def read(self):
        if not self._read:
            self._value = self._doc.read()
            self._read = True
        return self._value


def _documents(est, raw_documents):
    # A copy even of a list: preprocessors and other threads may change the
    # caller's list while the core walks it.
    docs = list(raw_documents)
    if est.input == "file":  # a str (checked by _analyzer_mode)
        docs = [_ReadOnce(d) for d in docs]
    return docs


def _prepare_args(est, mode):
    """decode, decode_all, lower, preprocessor and stop words for the core."""
    if est.preprocessor is None and not est.strip_accents:
        preprocessor = None
        lower = bool(est.lowercase)
    else:
        preprocessor = est.build_preprocessor()
        lower = False
    stop_words = _native_stop_words(est.get_stop_words()) if mode == _WORD else None
    return est.decode, est.input != "content", lower, preprocessor, stop_words

# Inputs smaller than this run on one thread: starting threads costs more
# than it saves. Results never depend on the thread count.
_PARALLEL_MIN_BYTES = 1 << 20
if os.environ.get("VECTORIZERKIT_PARALLEL_MIN_BYTES", "").strip().isdigit():
    # For tests: run small inputs through the multi-threaded path too.
    _PARALLEL_MIN_BYTES = int(os.environ["VECTORIZERKIT_PARALLEL_MIN_BYTES"])


def _default_num_threads() -> int:
    env = os.environ.get("VECTORIZERKIT_NUM_THREADS", "").strip()
    if env:
        try:
            return max(1, int(env))
        except ValueError:
            pass
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    # Merging per-thread vocabularies is serial, so returns flatten out.
    return max(1, min(n, 8))


_num_threads = _default_num_threads()


def get_num_threads() -> int:
    """Number of threads the native core uses for large inputs."""
    return _num_threads


def set_num_threads(n: int) -> None:
    """Set the number of threads the native core uses for large inputs.

    The default is the number of available CPUs (at most 8), or the value of
    the ``VECTORIZERKIT_NUM_THREADS`` environment variable. Output is
    identical for every setting.
    """
    global _num_threads
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    _num_threads = int(n)


# Vocabularies returned by the native fit are already in scikit-learn's
# sorted state (values are sorted ranks, insertion order is first-seen, the
# matrix uses those columns). _count_vocab records that in this attribute and
# _sort_features then skips the O(V) re-sort, which would be a no-op. The
# attribute is removed again by the last step of fit (and left out of pickles).
_PRESORTED_ATTR = "_vectorizerkit_presorted"

# Below this many features scikit-learn's own _sort_features and
# _limit_features loops are faster than the vectorized versions.
_SMALL_VOCAB = 2000


# Native copies of immutable stop-word sets (scikit-learn's English list is
# one frozenset object), keyed by identity; each entry holds its set alive.
_stop_cache: dict[int, tuple[frozenset, object]] = {}
_stop_cache_lock = threading.Lock()


def _native_stop_words(stop_words):
    if stop_words is None:
        return None
    if type(stop_words) is not frozenset:
        return list(stop_words)
    key = id(stop_words)
    with _stop_cache_lock:
        hit = _stop_cache.get(key)
        if hit is not None and hit[0] is stop_words:
            return hit[1]
    native = _core.StopWords(stop_words)
    with _stop_cache_lock:
        if len(_stop_cache) >= 16:
            _stop_cache.clear()
        _stop_cache[key] = (stop_words, native)
    return native


class NativeFallbackWarning(UserWarning):
    """The requested configuration ran on scikit-learn's implementation."""


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


_fallback_warnings = _env_flag("VECTORIZERKIT_FALLBACK_WARNINGS")


def set_fallback_warnings(enabled: bool) -> None:
    """Emit a :class:`NativeFallbackWarning` whenever scikit-learn's code runs.

    Off by default, so that the classes raise exactly the warnings
    scikit-learn raises (code that turns warnings into errors keeps working).
    The reason is always logged on the ``vectorizerkit`` logger at DEBUG
    level. The ``VECTORIZERKIT_FALLBACK_WARNINGS=1`` environment variable
    sets the initial value.
    """
    global _fallback_warnings
    _fallback_warnings = bool(enabled)


def _fallback(cls_name: str, reason: str) -> None:
    if not (_fallback_warnings or _log.isEnabledFor(logging.DEBUG)):
        return
    msg = (
        f"{cls_name}: {reason}; using scikit-learn's implementation "
        "(results are identical, speed is scikit-learn's)."
    )
    _log.debug(msg)
    if _fallback_warnings:
        warnings.warn(msg, NativeFallbackWarning, stacklevel=4)


class _NativeCountMixin:
    """Replaces CountVectorizer._count_vocab with the native core."""

    def _native_unsupported_reason(self):
        return _unsupported_reason(self)

    def _count_vocab(self, raw_documents, fixed_vocab):
        if not fixed_vocab:
            self.__dict__.pop(_PRESORTED_ATTR, None)
        mode = _analyzer_mode(self)
        bounds = _ngram_bounds(self.ngram_range) if mode is not None else None
        # Configurations the core does not support pay only this check.
        if bounds is None:
            if _fallback_warnings or _log.isEnabledFor(logging.DEBUG):
                _fallback(type(self).__name__, self._native_unsupported_reason())
            return super()._count_vocab(raw_documents, fixed_vocab)
        name = type(self).__name__

        # Same validation and stop-word consistency warning as scikit-learn.
        self.build_analyzer()

        docs = _documents(self, raw_documents)
        decode, decode_all, lower, preprocessor, stop_words = _prepare_args(self, mode)
        min_n, max_n = bounds

        fixed = None
        prune, low, high = False, 0.0, 0.0
        if fixed_vocab:
            fixed = self.vocabulary_
            if type(fixed) is not dict:
                fixed = dict(fixed)
        else:
            # The same document-count bounds CountVectorizer.fit_transform
            # computes next. If they are inconsistent, scikit-learn raises
            # after counting, so nothing is pruned here.
            n_doc = len(docs)
            max_df, min_df = self.max_df, self.min_df
            high = max_df if isinstance(max_df, Integral) else max_df * n_doc
            low = min_df if isinstance(min_df, Integral) else min_df * n_doc
            prune = not high < low
            low, high = float(low), float(high)

        try:
            vocab, values, j_indices, indptr = _core.count_vocab(
                docs,
                decode,
                decode_all,
                lower,
                preprocessor,
                stop_words,
                mode,
                min_n,
                max_n,
                fixed,
                prune,
                low,
                high,
                _num_threads,
                _PARALLEL_MIN_BYTES,
            )
        except _core.NativeUnsupported as exc:
            _fallback(name, str(exc))
            return super()._count_vocab(docs, fixed_vocab)

        if fixed_vocab:
            vocabulary = self.vocabulary_
        else:
            vocabulary = vocab
            if not vocabulary:
                raise ValueError(
                    "empty vocabulary; perhaps the documents only contain stop words"
                )

        # Mirror scikit-learn's index dtype choice and matrix construction.
        if indptr[-1] > _INT32_MAX:
            if _IS_32BIT:
                raise ValueError(
                    (
                        "sparse CSR array has {} non-zero "
                        "elements and requires 64 bit indexing, "
                        "which is unsupported with 32 bit Python."
                    ).format(indptr[-1])
                )
            indices_dtype = np.int64
        else:
            indices_dtype = np.int32
        j_indices = np.asarray(j_indices, dtype=indices_dtype)
        indptr = np.asarray(indptr, dtype=indices_dtype)

        X = sp.csr_array(
            (values, j_indices, indptr),
            shape=(len(indptr) - 1, len(vocabulary)),
            dtype=self.dtype,
        )
        if fixed_vocab:
            # Rows come out sorted by column; record it as sort_indices() would.
            X.has_sorted_indices = True
        else:
            # Rows are in first-seen order, as scikit-learn leaves them after
            # remapping ids in _sort_features; no sorted-indices flag is cached.
            self.__dict__[_PRESORTED_ATTR] = vocabulary
        return vocabulary, _align_api_if_sparse(X)

    def __getstate__(self):
        state = super().__getstate__()
        state.pop(_PRESORTED_ATTR, None)
        return state


class _FastPostprocessMixin:
    """scikit-learn's _sort_features/_limit_features without per-term bytecode.

    Same results, same in-place dict mutation, same value types (int after
    sorting, numpy int64 after pruning) and same insertion order; the O(V)
    loops run inside C builtins (sorted, map, zip, dict.update) instead of a
    Python for-loop, which matters once n-grams make V large.
    """

    def _sort_features(self, X, vocabulary):
        if self.__dict__.get(_PRESORTED_ATTR) is vocabulary:
            if self.max_features is None:  # last step of fit
                del self.__dict__[_PRESORTED_ATTR]
            # Already sorted; only make the values plain ints, as sklearn's
            # sort leaves them (pruning may have made them numpy ints).
            vals = list(vocabulary.values())
            if vals and type(vals[0]) is not int:
                vocabulary.update(zip(list(vocabulary), map(int, vals)))
            return X
        if len(vocabulary) < _SMALL_VOCAB:
            return super()._sort_features(X, vocabulary)
        terms = list(vocabulary)
        old = np.fromiter(vocabulary.values(), dtype=np.intp, count=len(terms))
        rank = dict(zip(sorted(terms), range(len(terms))))
        new_vals = list(map(rank.__getitem__, terms))
        vocabulary.update(zip(terms, new_vals))
        map_index = np.empty(len(terms), dtype=X.indices.dtype)
        map_index[old] = new_vals
        X.indices = map_index.take(X.indices, mode="clip")
        return X

    def _limit_features(self, X, vocabulary, high=None, low=None, limit=None):
        presorted = self.__dict__.get(_PRESORTED_ATTR) is vocabulary
        if not presorted and len(vocabulary) < _SMALL_VOCAB:
            return super()._limit_features(X, vocabulary, high, low, limit)
        try:
            return self._limit_features_impl(X, vocabulary, high, low, limit, presorted)
        finally:
            if limit is not None:  # last step of fit
                self.__dict__.pop(_PRESORTED_ATTR, None)

    def _limit_features_impl(self, X, vocabulary, high, low, limit, presorted):
        if high is None and low is None and limit is None:
            return X, set()

        dfs = _sktext._document_frequency(X)
        mask = np.ones(len(dfs), dtype=bool)
        if high is not None:
            mask &= dfs <= high
        if low is not None:
            mask &= dfs >= low
        if limit is not None and mask.sum() > limit:
            tfs = np.asarray(X.sum(axis=0)).ravel()
            mask_inds = (-tfs[mask]).argsort()[:limit]
            new_mask = np.zeros(len(dfs), dtype=bool)
            new_mask[np.where(mask)[0][mask_inds]] = True
            mask = new_mask

        if (
            len(mask) > 0
            and X.indices.dtype == np.int32
            and presorted
            and mask.all()
        ):
            # Nothing is removed: sklearn's X[:, kept_indices] equals X, and
            # this X caches no sorted-indices flag, like that fresh matrix.
            if limit is not None:
                # Last step of fit: values become numpy ints, as in sklearn.
                terms = list(vocabulary)
                old = np.fromiter(vocabulary.values(), dtype=np.intp, count=len(terms))
                # (np.int_ is the type np.cumsum gives there: C long with
                # numpy 1.x, which is 32-bit on Windows.)
                vocabulary.update(zip(terms, old.astype(np.int_)))
            # Otherwise _sort_features runs next and resets them to int.
            return X
        if len(vocabulary) < _SMALL_VOCAB:
            return super()._limit_features(X, vocabulary, high, low, limit)

        new_indices = np.cumsum(mask) - 1  # maps old indices to new
        terms = list(vocabulary)
        old = np.fromiter(vocabulary.values(), dtype=np.intp, count=len(terms))
        keep = mask[old]
        kept_terms = list(compress(terms, keep.tolist()))
        vocabulary.clear()
        # Iterating a numpy array yields numpy int64 scalars, as in sklearn.
        vocabulary.update(zip(kept_terms, new_indices[old[keep]]))
        kept_indices = np.where(mask)[0]
        if len(kept_indices) == 0:
            raise ValueError(
                "After pruning, no terms remain. Try a lower min_df or a higher max_df."
            )
        return X[:, kept_indices]


class CountVectorizer(_NativeCountMixin, _FastPostprocessMixin, _sktext.CountVectorizer):
    __doc__ = _sktext.CountVectorizer.__doc__


class TfidfVectorizer(_NativeCountMixin, _FastPostprocessMixin, _sktext.TfidfVectorizer):
    __doc__ = _sktext.TfidfVectorizer.__doc__


class HashingVectorizer(_sktext.HashingVectorizer):
    __doc__ = _sktext.HashingVectorizer.__doc__

    def _native_hash_config(self):
        """(mode, min_n, max_n, n_features, alternate_sign, dtype), or None."""
        mode = _analyzer_mode(self)
        bounds = _ngram_bounds(self.ngram_range) if mode is not None else None
        if bounds is None:
            return None
        n_features = self.n_features
        if not (_is_int(n_features) and 1 <= n_features <= _INT32_MAX):
            return None
        alternate_sign = self.alternate_sign
        if type(alternate_sign) not in (bool, np.bool_):
            return None
        try:
            dtype = np.dtype(self.dtype)
        except Exception:  # noqa: BLE001 - scikit-learn reports it
            return None
        if dtype not in _HASH_DTYPES:
            return None
        return (mode, *bounds, int(n_features), bool(alternate_sign), dtype)

    def _native_unsupported_reason(self):
        if _analyzer_mode(self) is None or _ngram_bounds(self.ngram_range) is None:
            return _unsupported_reason(self)
        for name in ("n_features", "alternate_sign", "dtype"):
            value = getattr(self, name)
            if name == "n_features" and _is_int(value) and 1 <= value <= _INT32_MAX:
                continue
            if name == "alternate_sign" and type(value) in (bool, np.bool_):
                continue
            if name == "dtype":
                try:
                    if np.dtype(value) in _HASH_DTYPES:
                        continue
                except Exception:  # noqa: BLE001
                    pass
            return f"{name}={_repr(value)} is not native"
        return "configuration is not native"

    def transform(self, X):
        conf = self._native_hash_config()
        # Configurations the core does not support pay only this check.
        if conf is None:
            if _fallback_warnings or _log.isEnabledFor(logging.DEBUG):
                _fallback(type(self).__name__, self._native_unsupported_reason())
            return super().transform(X)
        mode, min_n, max_n, n_features, alternate_sign, dtype = conf

        # The same steps, checks and warnings as scikit-learn's transform.
        if isinstance(X, str):
            raise ValueError(
                "Iterable over raw text documents expected, string object received."
            )
        self._validate_ngram_range()
        self.build_analyzer()
        docs = _documents(self, X)
        if not docs:
            # scikit-learn's error for an empty batch.
            return super().transform(docs)

        decode, decode_all, lower, preprocessor, stop_words = _prepare_args(self, mode)
        try:
            values, indices, indptr, max_hits = _core.hash_transform(
                docs, decode, decode_all, lower, preprocessor, stop_words, mode,
                min_n, max_n, n_features, alternate_sign, _num_threads,
                _PARALLEL_MIN_BYTES,
            )
        except _core.NativeUnsupported as exc:
            _fallback(type(self).__name__, str(exc))
            return super().transform(docs)
        if dtype == np.float32 and max_hits > _FLOAT32_EXACT:
            _fallback(type(self).__name__, "a float32 sum would not be exact")
            return super().transform(docs)

        # FeatureHasher.transform's matrix, from the rows it would sum.
        if indptr[-1] > _INT32_MAX:
            indices = indices.astype(np.int64)
        else:
            indptr = indptr.astype(np.int32)
        X = sp.csr_array(
            (values.astype(dtype), indices, indptr),
            dtype=self.dtype,
            shape=(len(indptr) - 1, self.n_features),
        )
        X.sum_duplicates()  # already summed and sorted: only sets the flags
        X = _align_api_if_sparse(X)

        if self.binary:
            X.data.fill(1)
        if self.norm is not None:
            X = _sktext.normalize(X, norm=self.norm, copy=False)
        return _align_api_if_sparse(X)
