"""Drop-in subclasses of scikit-learn's text vectorizers.

Each class inherits scikit-learn's own class, so constructor signatures,
parameter validation, get_params/set_params, pickling, min_df/max_df,
max_features, feature sorting, binary, dtype and the TF-IDF weighting are
scikit-learn's code. Only the per-token hot loop, ``_count_vocab``, is
replaced by the native core when the configuration is one the core
reproduces exactly; every other configuration runs scikit-learn's own
implementation and emits a :class:`NativeFallbackWarning` naming the reason.
"""

from __future__ import annotations

import warnings
from itertools import compress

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
]

# Patterns that the native tokenizer reproduces. For str patterns in
# Python 3, (?u) is the default, so both spell the same regex.
_NATIVE_TOKEN_PATTERNS = frozenset({r"(?u)\b\w\w+\b", r"\b\w\w+\b"})


class NativeFallbackWarning(UserWarning):
    """The requested configuration ran on scikit-learn's implementation."""


def _fallback(cls_name: str, reason: str) -> None:
    warnings.warn(
        f"{cls_name}: {reason}; using scikit-learn's implementation "
        "(results are identical, speed is scikit-learn's).",
        NativeFallbackWarning,
        stacklevel=4,
    )


class _NativeCountMixin:
    """Replaces CountVectorizer._count_vocab with the native core."""

    def _native_unsupported_reason(self):
        if callable(self.analyzer):
            return "a callable analyzer is not native yet"
        if self.analyzer != "word":
            return f"analyzer={self.analyzer!r} is not native yet"
        if self.tokenizer is not None:
            return "a custom tokenizer is not native yet"
        if self.token_pattern not in _NATIVE_TOKEN_PATTERNS:
            return f"token_pattern={self.token_pattern!r} is not native yet"
        return None

    def _count_vocab(self, raw_documents, fixed_vocab):
        name = type(self).__name__
        reason = self._native_unsupported_reason()
        if reason is not None:
            _fallback(name, reason)
            return super()._count_vocab(raw_documents, fixed_vocab)

        # Same validation and stop-word consistency warning as scikit-learn.
        self.build_analyzer()

        docs = raw_documents if isinstance(raw_documents, list) else list(raw_documents)

        if self.preprocessor is None and not self.strip_accents:
            preprocessor = None
            lower = bool(self.lowercase)
        else:
            preprocessor = self.build_preprocessor()
            lower = False

        stop_words = self.get_stop_words()
        if stop_words is not None:
            stop_words = list(stop_words)

        min_n, max_n = (int(v) for v in self.ngram_range)

        fixed = None
        if fixed_vocab:
            fixed = self.vocabulary_
            if type(fixed) is not dict:
                fixed = dict(fixed)

        try:
            vocab, values, j_indices, indptr = _core.count_vocab(
                docs,
                self.decode,
                self.input != "content",
                lower,
                preprocessor,
                stop_words,
                min_n,
                max_n,
                fixed,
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
        if indptr[-1] > np.iinfo(np.int32).max:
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
        X.sort_indices()
        return vocabulary, _align_api_if_sparse(X)


class _FastPostprocessMixin:
    """scikit-learn's _sort_features/_limit_features without per-term bytecode.

    Same results, same in-place dict mutation, same value types (int after
    sorting, numpy int64 after pruning) and same insertion order; the O(V)
    loops run inside C builtins (sorted, map, zip, dict.update) instead of a
    Python for-loop, which matters once n-grams make V large.
    """

    def _sort_features(self, X, vocabulary):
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

    def transform(self, X):
        _fallback(type(self).__name__, "HashingVectorizer is not native yet")
        return super().transform(X)
