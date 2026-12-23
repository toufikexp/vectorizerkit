"""vectorizerkit: native drop-in replacements for scikit-learn's text vectorizers."""

from ._vectorizers import (
    CountVectorizer,
    HashingVectorizer,
    NativeFallbackWarning,
    TfidfVectorizer,
)

__version__ = "0.1.0.dev0"
__all__ = [
    "CountVectorizer",
    "TfidfVectorizer",
    "HashingVectorizer",
    "NativeFallbackWarning",
]
