# vectorizerkit

Fast C++ drop-in replacements for scikit-learn's `CountVectorizer`,
`TfidfVectorizer` and `HashingVectorizer`: same classes, same parameters,
identical output, 6 to 14 times faster to fit on public text datasets with 4
threads and 3 to 7 times faster with one.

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

`fit_transform` on public datasets, median of 3 runs, 4-vCPU Xeon, Python 3.13:

| Dataset | Configuration | scikit-learn | 1 thread | 4 threads |
|---|---|---:|---:|---:|
| AG News, 120,000 news items | `TfidfVectorizer()` | 3.95 s | 0.82 s (4.8x) | 0.38 s (10.5x) |
| AG News | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 11.7 s | 2.25 s (5.2x) | 1.03 s (11.3x) |
| AG News | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 33.1 s | 7.36 s (4.5x) | 3.48 s (9.5x) |
| DBpedia, 560,000 abstracts | `CountVectorizer(ngram_range=(1, 2))` | 82.5 s | 18.3 s (4.5x) | 8.64 s (9.5x) |
| DBpedia | `HashingVectorizer()` | 16.5 s | 3.50 s (4.7x) | 1.64 s (10.1x) |
| WikiText-103, 26,586 long articles | `CountVectorizer()` | 51.3 s | 16.0 s (3.2x) | 8.24 s (6.2x) |

Only the vectorizer gets faster. Training a classifier on AG News took
9.7 s instead of 20.6 s with `LinearSVC`, and 42 s instead of 50 s with the slower
`LogisticRegression`, with identical predictions.

Fitting can use more memory than scikit-learn: usually up to about 1.5 times,
and 3.2 times in the worst case measured, 480 MB of long articles. Small
batches gain less speed: from about the same on a single document to 3 to 5 times
on 1,000.

All cases, `transform` and the script that downloads the data and repeats
the comparison are in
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
