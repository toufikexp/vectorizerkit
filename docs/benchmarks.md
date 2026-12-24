# Benchmarks

Synthetic corpus: 20,000 documents of 150 tokens (3M tokens, 23 MB),
Zipf-distributed over a 30,000-word vocabulary; `transform` on 5,000 unseen
documents. The `char` and `char_wb` cases use the first 5,000 documents
(and 1,250 unseen ones), because scikit-learn needs about 3 s per 1,000
documents for them. 4-vCPU Xeon @ 2.10 GHz, Python 3.13, scikit-learn 1.10,
numpy 2.5, 4 threads. Best of 3 runs. Every native result is checked equal to
scikit-learn's. This shared machine is noisy: scikit-learn's own times vary
by up to 30% between runs, so compare within a row (the speedup in brackets)
rather than across rows.

## Large inputs

`fit_transform`:

| Configuration | docs | scikit-learn | vectorizerkit |
|---|---:|---:|---:|
| `CountVectorizer()` | 20,000 | 2.82 s | 0.21 s (13.5x) |
| `CountVectorizer(ngram_range=(1, 2))` | 20,000 | 12.10 s | 1.40 s (8.6x) |
| `CountVectorizer(stop_words="english", min_df=2)` | 20,000 | 2.34 s | 0.23 s (10.2x) |
| `TfidfVectorizer()` | 20,000 | 2.39 s | 0.22 s (10.7x) |
| `CountVectorizer(ngram_range=(1, 2), min_df=2)` | 20,000 | 7.67 s | 0.67 s (11.5x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 20,000 | 11.87 s | 1.39 s (8.5x) |
| `HashingVectorizer()` | 20,000 | 1.91 s | 0.12 s (16.0x) |
| `HashingVectorizer(ngram_range=(1, 2))` | 20,000 | 4.28 s | 0.25 s (17.4x) |
| `HashingVectorizer(alternate_sign=False, norm=None, n_features=262144)` | 20,000 | 1.39 s | 0.12 s (11.1x) |
| `CountVectorizer(analyzer="char", ngram_range=(1, 3))` | 5,000 | 4.75 s | 0.40 s (11.9x) |
| `CountVectorizer(analyzer="char_wb", ngram_range=(2, 5))` | 5,000 | 11.39 s | 1.15 s (9.9x) |
| `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)` | 5,000 | 9.38 s | 0.90 s (10.5x) |
| `CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)` | 5,000 | 15.92 s | 1.78 s (9.0x) |
| `HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4))` | 5,000 | 6.57 s | 0.46 s (14.4x) |
| `HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=262144)` | 5,000 | 6.47 s | 0.44 s (14.7x) |

`transform` (fitted on the same documents; for `HashingVectorizer`, which is
stateless, the same operation on the unseen documents):

| Configuration | scikit-learn | vectorizerkit |
|---|---:|---:|
| `CountVectorizer()` | 0.433 s | 0.029 s (14.9x) |
| `CountVectorizer(ngram_range=(1, 2))` | 1.294 s | 0.312 s (4.2x) |
| `CountVectorizer(stop_words="english", min_df=2)` | 0.589 s | 0.032 s (18.6x) |
| `TfidfVectorizer()` | 0.341 s | 0.029 s (12.0x) |
| `CountVectorizer(ngram_range=(1, 2), min_df=2)` | 1.157 s | 0.101 s (11.4x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 1.266 s | 0.143 s (8.8x) |
| `HashingVectorizer()` | 0.352 s | 0.031 s (11.2x) |
| `HashingVectorizer(ngram_range=(1, 2))` | 0.611 s | 0.062 s (9.9x) |
| `HashingVectorizer(alternate_sign=False, norm=None, n_features=262144)` | 0.390 s | 0.029 s (13.3x) |
| `CountVectorizer(analyzer="char", ngram_range=(1, 3))` | 1.279 s | 0.079 s (16.1x) |
| `CountVectorizer(analyzer="char_wb", ngram_range=(2, 5))` | 2.483 s | 0.174 s (14.2x) |
| `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)` | 2.212 s | 0.151 s (14.7x) |
| `CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)` | 3.299 s | 0.235 s (14.1x) |
| `HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4))` | 1.552 s | 0.107 s (14.5x) |
| `HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=262144)` | 1.315 s | 0.099 s (13.3x) |

## Small inputs

`bench/bench_small_inputs.py`: median of 31 interleaved pairs, speed relative
to scikit-learn (1.00 means equal).

| Documents | native configurations | fallback configurations |
|---:|---|---|
| 1 | 1.04x to 2.55x | 0.93x to 1.02x |
| 10 | 1.32x to 3.79x | 0.99x to 1.07x |
| 100 | 2.24x to 4.51x | 0.98x to 1.01x |
| 1,000 | 3.35x to 5.31x | 0.99x to 1.05x |

A fallback is scikit-learn's own code plus a dispatch check of well under a
microsecond, so its ratio is 1.00 within measurement noise.

## Other systems

Lowest and highest speedup over the 15 configurations above, on GitHub's
shared 4-CPU machines (3 on Apple silicon), Python 3.13, with a smaller corpus
(6,000 documents, 1,500 for the char analyzers). These machines run other jobs
at the same time, so single figures vary a lot between runs.

| System | `fit_transform` | `transform` |
|---|---|---|
| Linux x86_64 | 6.7x to 13.1x | 2.9x to 13.2x |
| Linux aarch64 | 9.9x to 25.7x | 4.3x to 21.6x |
| Windows x64 | 6.5x to 13.4x | 2.0x to 13.7x |
| Windows arm64 | 9.1x to 27.1x | 4.3x to 20.8x |
| macOS Apple silicon | 7.5x to 26.0x | 3.4x to 11.9x |
| macOS Intel (3 runs) | 6.3x to 26.5x | 1.9x to 22.1x |

An earlier run on a busy Intel Mac measured one row, `CountVectorizer()`
`fit_transform`, at 0.9x; repeated in the three runs above it was 6.6x to 10.3x.

On small inputs (1 to 1,000 documents) every native configuration was at least
as fast as scikit-learn on all of them, from 1.03x upward.

## Memory

Peak memory of one `fit_transform` (extra resident memory, same corpus):

| Configuration | docs | scikit-learn | vectorizerkit |
|---|---:|---:|---:|
| `CountVectorizer(ngram_range=(1, 2))` | 20,000 | 483 MB | 690 MB |
| `CountVectorizer(analyzer="char_wb", ngram_range=(2, 5))` | 5,000 | 330 MB | 468 MB |
| `CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)` | 5,000 | 465 MB | 619 MB |
| `HashingVectorizer()` | 20,000 | 62 MB | 67 MB |
| `HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4))` | 5,000 | 253 MB | 173 MB |

Fitting counts each chunk of documents with its own tables so that threads
never share state; a feature present in several chunks is held once per
chunk until the merge, which costs memory. `HashingVectorizer` keeps no
vocabulary and uses about as much as scikit-learn or less.

## Run them

```bash
python bench/bench_fit_transform.py --docs 20000 --tokens 150 --json run.json
python bench/bench_small_inputs.py --pairs 31 --json small.json
```

The recorded runs behind these tables are
`bench/results/2026-12-23-py313-xeon-coverage.json` and
`bench/results/2026-12-23-py313-xeon-coverage-small.json`.
