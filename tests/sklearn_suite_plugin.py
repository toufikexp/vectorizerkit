"""pytest plugin: run scikit-learn's own text-vectorizer tests on vectorizerkit.

Loaded with ``-p sklearn_suite_plugin`` before scikit-learn's test module is
imported, it replaces CountVectorizer, TfidfVectorizer and HashingVectorizer
in sklearn.feature_extraction.text with vectorizerkit's classes, so every
test (and every parametrization over those classes) exercises them.
"""

import sklearn.feature_extraction.text as _text

import vectorizerkit as _vk

_text.CountVectorizer = _vk.CountVectorizer
_text.TfidfVectorizer = _vk.TfidfVectorizer
_text.HashingVectorizer = _vk.HashingVectorizer


def pytest_report_header(config):
    return "sklearn text tests running on vectorizerkit's classes"
