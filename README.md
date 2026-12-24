# vectorizerkit

Fast C++ drop-in replacements for scikit-learn's `CountVectorizer`,
`TfidfVectorizer` and `HashingVectorizer`: same classes, same parameters,
identical output, typically 6 to 17 times faster to fit on large text sets.

```bash
pip install vectorizerkit
```

```python
# from sklearn.feature_extraction.text import TfidfVectorizer
from vectorizerkit import TfidfVectorizer

docs = ["The quick brown fox", "jumps over the lazy dog", "The dog sleeps"]
vectorizer = TfidfVectorizer(ngram_range=(1, 2))
X = vectorizer.fit_transform(docs)
vectorizer.get_feature_names_out()
```

Changing the import is the only change. Each class is a subclass of
scikit-learn's own, so `Pipeline`, `GridSearchCV`, `clone`, pickling and
`get_params` work as before.

## Same results

Matrices, vocabularies (including their order), fitted attributes, warnings
and errors are compared with scikit-learn's bit for bit: on fixed corpora,
on every Unicode code point, on random corpora and parameters, and with
scikit-learn's own test suite run on these classes. All of it runs for
every system and Python version that has a wheel. See
[testing](https://github.com/toufikexp/vectorizerkit/blob/main/docs/testing.md).

## Speed

`fit_transform` on synthetic text (20,000 documents for the word analyzer,
5,000 for the char analyzers), 4 threads, Python 3.13:

| Configuration | scikit-learn | vectorizerkit | Speedup |
|---|---:|---:|---:|
| `CountVectorizer()` | 2.82 s | 0.21 s | 13.5x |
| `CountVectorizer(ngram_range=(1, 2))` | 12.10 s | 1.40 s | 8.6x |
| `TfidfVectorizer()` | 2.39 s | 0.22 s | 10.7x |
| `HashingVectorizer()` | 1.91 s | 0.12 s | 16.0x |
| `HashingVectorizer(ngram_range=(1, 2))` | 4.28 s | 0.25 s | 17.4x |
| `CountVectorizer(analyzer="char", ngram_range=(1, 3))` | 4.75 s | 0.40 s | 11.9x |
| `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)` | 9.38 s | 0.90 s | 10.5x |

Small batches gain less: from about the same speed on a single document to 3 to
5 times faster on 1,000. Fitting with n-grams can use more memory than
scikit-learn, up to about 45% in the cases measured. The full tables,
including `transform` and memory, are in
[benchmarks](https://github.com/toufikexp/vectorizerkit/blob/main/docs/benchmarks.md).

## What runs natively

| Configuration | Runs in |
|---|---|
| `analyzer="word"` with the default `token_pattern` | C++ |
| `analyzer="char"` or `"char_wb"` | C++ |
| any `ngram_range` from 1 up, `lowercase`, `strip_accents`, `preprocessor`, `stop_words`, `min_df`, `max_df`, `max_features`, `vocabulary`, `binary`, `input`, `encoding` | C++ |
| a custom `tokenizer`, `token_pattern` or callable `analyzer` | scikit-learn |

Anything the C++ core cannot reproduce exactly runs scikit-learn's own code, so
the result is the same and only the speed differs. To see when that happens:

```python
import vectorizerkit

vectorizerkit.set_fallback_warnings(True)  # or VECTORIZERKIT_FALLBACK_WARNINGS=1
```

The complete list of cases and how the core works are in
[design](https://github.com/toufikexp/vectorizerkit/blob/main/docs/design.md).

## Threads

Inputs over 1 MB of text use several threads: by default one per available
CPU, at most 8. The setting never changes the result.

```python
vectorizerkit.set_num_threads(4)  # or VECTORIZERKIT_NUM_THREADS=4
```

## Requirements

- Python 3.12 to 3.15, including free-threaded 3.14 and 3.15
- scikit-learn 1.10. The classes override private scikit-learn methods, so each
  release supports only the scikit-learn versions it has been tested with.
- Wheels: Linux x86_64 and aarch64 (glibc 2.28 or later), macOS 11 or later on
  Apple silicon and 10.15 or later on Intel, Windows x64 and arm64

Installing from source needs a C++17 compiler:
`pip install git+https://github.com/toufikexp/vectorizerkit`

## License

BSD-3-Clause. Parts of the wrapper follow scikit-learn's code, and the
wheels include nanobind and robin-map; their licenses are in
[licenses](https://github.com/toufikexp/vectorizerkit/tree/main/licenses).
