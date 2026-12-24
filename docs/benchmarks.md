# Benchmarks

Two sets of figures: [public datasets](#public-datasets), which anyone can
repeat with one command, and [synthetic text](#synthetic-text), used to compare
versions and systems.

## Public datasets

| Dataset | Documents fitted | Held out for `transform` | Terms |
|---|---|---|---|
| [Movie reviews](https://www.cs.cornell.edu/people/pabo/movie-review-data/) (Pang and Lee, 2004) | 1,800 reviews of about 3,900 characters | fold 10 (200) | CC BY 4.0 |
| AG News (Zhang et al., 2015) | 120,000 news items of about 240 characters | test set (7,600) | non-commercial use |
| DBpedia ontology (Zhang et al., 2015) | 560,000 abstracts of about 300 characters | test set (70,000) | CC BY-SA, GFDL |
| WikiText-103 (Merity et al., 2016), word-level version | 26,586 Wikipedia articles of about 18,000 characters | every tenth article (2,953) | CC BY-SA |

The script downloads movie reviews from NLTK's data repository and the other
three from the fast.ai collection in the AWS Open Data registry, and checks
their SHA-256. No dataset is included in this repository.

4-vCPU Xeon @ 2.10 GHz, Linux, Python 3.13, scikit-learn 1.10.0, numpy 2.5.5.
Each measurement is a new process, and scikit-learn, vectorizerkit on one
thread and vectorizerkit on four take turns. The figures are medians of 3 runs,
5 for movie reviews. scikit-learn's vectorizers use one thread. This is a shared
machine: the slowest run of a case was often 10% to 40% slower than its fastest,
and at most 90%. These runs used a build from source; the wheel on PyPI gave
the same speedups within that noise on movie reviews and AG News.

In every case, both matrices, the vocabulary with its order and the IDF
weights are byte for byte the same as scikit-learn's.

Rows with fewer documents than the table above use only the first ones, to keep
scikit-learn's time and memory within reach of the machine.

### `fit_transform`

| Dataset | Configuration | docs | scikit-learn | 1 thread | 4 threads |
|---|---|---:|---:|---:|---:|
| Movie reviews | `CountVectorizer()` | 1,800 | 0.90 s | 0.21 s (4.2x) | 0.096 s (9.4x) |
| Movie reviews | `CountVectorizer(ngram_range=(1, 2))` | 1,800 | 3.90 s | 0.99 s (3.9x) | 0.44 s (8.8x) |
| Movie reviews | `TfidfVectorizer()` | 1,800 | 0.75 s | 0.22 s (3.4x) | 0.12 s (6.2x) |
| Movie reviews | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 1,800 | 2.93 s | 0.69 s (4.3x) | 0.31 s (9.5x) |
| Movie reviews | `HashingVectorizer()` | 1,800 | 0.53 s | 0.15 s (3.6x) | 0.049 s (10.9x) |
| Movie reviews | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 1,800 | 7.60 s | 1.47 s (5.2x) | 0.69 s (10.9x) |
| AG News | `CountVectorizer()` | 120,000 | 3.13 s | 0.75 s (4.2x) | 0.31 s (10.2x) |
| AG News | `CountVectorizer(ngram_range=(1, 2))` | 120,000 | 12.9 s | 3.19 s (4.0x) | 1.35 s (9.6x) |
| AG News | `TfidfVectorizer()` | 120,000 | 3.95 s | 0.82 s (4.8x) | 0.38 s (10.5x) |
| AG News | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 120,000 | 11.7 s | 2.25 s (5.2x) | 1.03 s (11.3x) |
| AG News | `HashingVectorizer()` | 120,000 | 2.77 s | 0.40 s (7.0x) | 0.21 s (12.9x) |
| AG News | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 120,000 | 33.1 s | 7.36 s (4.5x) | 3.48 s (9.5x) |
| DBpedia ontology | `CountVectorizer()` | 560,000 | 21.3 s | 5.52 s (3.8x) | 2.26 s (9.4x) |
| DBpedia ontology | `CountVectorizer(ngram_range=(1, 2))` | 560,000 | 82.5 s | 18.3 s (4.5x) | 8.64 s (9.5x) |
| DBpedia ontology | `TfidfVectorizer()` | 560,000 | 19.1 s | 5.32 s (3.6x) | 2.89 s (6.6x) |
| DBpedia ontology | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 560,000 | 58.4 s | 15.5 s (3.8x) | 6.18 s (9.5x) |
| DBpedia ontology | `HashingVectorizer()` | 560,000 | 16.5 s | 3.50 s (4.7x) | 1.64 s (10.1x) |
| DBpedia ontology | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 100,000 | 40.4 s | 14.0 s (2.9x) | 4.70 s (8.6x) |
| WikiText-103 | `CountVectorizer()` | 26,586 | 51.3 s | 16.0 s (3.2x) | 8.24 s (6.2x) |
| WikiText-103 | `CountVectorizer(ngram_range=(1, 2))` | 5,000 | 41.3 s | 12.1 s (3.4x) | 5.50 s (7.5x) |
| WikiText-103 | `TfidfVectorizer()` | 26,586 | 54.0 s | 12.7 s (4.3x) | 6.88 s (7.8x) |
| WikiText-103 | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 5,000 | 40.7 s | 10.2 s (4.0x) | 4.31 s (9.4x) |
| WikiText-103 | `HashingVectorizer()` | 26,586 | 54.0 s | 13.5 s (4.0x) | 6.96 s (7.7x) |
| WikiText-103 | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 2,000 | 37.2 s | 6.70 s (5.6x) | 2.64 s (14.1x) |

Half of the cases are above 9.5x on four threads and above 4.2x on one. The
smallest gains on four threads, 6.2x, are word unigrams on movie reviews and
WikiText-103. With a custom `token_pattern`, which runs scikit-learn's own code,
the time on AG News was the same within noise.

### `transform` on held-out documents

| Dataset | Configuration | docs | scikit-learn | 1 thread | 4 threads |
|---|---|---:|---:|---:|---:|
| Movie reviews | `CountVectorizer()` | 200 | 0.086 s | 0.026 s (3.4x) | 0.022 s (3.9x) |
| Movie reviews | `CountVectorizer(ngram_range=(1, 2))` | 200 | 0.24 s | 0.16 s (1.5x) | 0.15 s (1.7x) |
| Movie reviews | `TfidfVectorizer()` | 200 | 0.095 s | 0.028 s (3.4x) | 0.024 s (3.9x) |
| Movie reviews | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 200 | 0.19 s | 0.092 s (2.1x) | 0.077 s (2.5x) |
| Movie reviews | `HashingVectorizer()` | 200 | 0.078 s | 0.016 s (4.8x) | 0.013 s (5.9x) |
| Movie reviews | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 200 | 0.82 s | 0.15 s (5.4x) | 0.15 s (5.5x) |
| AG News | `CountVectorizer()` | 7,600 | 0.17 s | 0.049 s (3.5x) | 0.023 s (7.7x) |
| AG News | `CountVectorizer(ngram_range=(1, 2))` | 7,600 | 0.49 s | 0.35 s (1.4x) | 0.37 s (1.3x) |
| AG News | `TfidfVectorizer()` | 7,600 | 0.25 s | 0.055 s (4.5x) | 0.025 s (9.9x) |
| AG News | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 7,600 | 0.54 s | 0.30 s (1.8x) | 0.13 s (4.3x) |
| AG News | `HashingVectorizer()` | 7,600 | 0.19 s | 0.024 s (7.9x) | 0.013 s (14.0x) |
| AG News | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 7,600 | 2.35 s | 0.47 s (5.0x) | 0.21 s (11.1x) |
| DBpedia ontology | `CountVectorizer()` | 70,000 | 2.18 s | 0.73 s (3.0x) | 0.32 s (6.8x) |
| DBpedia ontology | `CountVectorizer(ngram_range=(1, 2))` | 70,000 | 6.47 s | 3.46 s (1.9x) | 1.84 s (3.5x) |
| DBpedia ontology | `TfidfVectorizer()` | 70,000 | 2.06 s | 0.65 s (3.2x) | 0.30 s (6.8x) |
| DBpedia ontology | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 70,000 | 5.28 s | 2.52 s (2.1x) | 0.91 s (5.8x) |
| DBpedia ontology | `HashingVectorizer()` | 70,000 | 2.00 s | 0.46 s (4.4x) | 0.23 s (8.7x) |
| DBpedia ontology | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 20,000 | 8.49 s | 2.18 s (3.9x) | 0.72 s (11.8x) |
| WikiText-103 | `CountVectorizer()` | 2,953 | 6.32 s | 1.43 s (4.4x) | 0.69 s (9.1x) |
| WikiText-103 | `CountVectorizer(ngram_range=(1, 2))` | 1,000 | 6.16 s | 3.81 s (1.6x) | 1.15 s (5.3x) |
| WikiText-103 | `TfidfVectorizer()` | 2,953 | 5.87 s | 1.49 s (3.9x) | 0.60 s (9.7x) |
| WikiText-103 | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 1,000 | 6.20 s | 2.53 s (2.4x) | 0.86 s (7.2x) |
| WikiText-103 | `HashingVectorizer()` | 2,953 | 6.19 s | 1.39 s (4.5x) | 0.77 s (8.0x) |
| WikiText-103 | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 500 | 10.4 s | 1.76 s (5.9x) | 0.48 s (21.8x) |

Word bigrams gain least here. Before counting a large batch, vectorizerkit
copies the vocabulary into a table of its own, which weighs more when the
vocabulary is large and the batch is small.

### Training a classifier

AG News, `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` and a
scikit-learn classifier: fit on 120,000 documents, then predict the 7,600 in the
test set. The coefficients and predictions are identical. Each figure is its own
median, so a row's parts may not add up exactly to its total.

| Classifier | Vectorizer | Vectorizing | Training | Total | Accuracy |
|---|---|---:|---:|---:|---:|
| `LinearSVC` | scikit-learn | 11.9 s | 8.6 s | 20.6 s | 92.86% |
| `LinearSVC` | vectorizerkit, 1 thread | 2.3 s | 8.2 s | 10.5 s (2.0x) | 92.86% |
| `LinearSVC` | vectorizerkit, 4 threads | 1.1 s | 8.6 s | 9.7 s (2.1x) | 92.86% |
| `LogisticRegression` | scikit-learn | 11.2 s | 40.2 s | 50.0 s | 92.00% |
| `LogisticRegression` | vectorizerkit, 1 thread | 2.8 s | 40.0 s | 43.1 s (1.2x) | 92.00% |
| `LogisticRegression` | vectorizerkit, 4 threads | 1.2 s | 40.8 s | 42.0 s (1.2x) | 92.00% |

vectorizerkit does not change the classifier's own time, so the slower the
classifier, the smaller the overall gain.

### Memory

Peak extra memory during `fit_transform`. The ratio is to scikit-learn's.

| Dataset | Configuration | scikit-learn | 1 thread | 4 threads |
|---|---|---:|---:|---:|
| Movie reviews | `CountVectorizer()` | 25 MB | 28 MB (1.14x) | 38 MB (1.54x) |
| Movie reviews | `CountVectorizer(ngram_range=(1, 2))` | 166 MB | 164 MB (0.99x) | 212 MB (1.28x) |
| Movie reviews | `TfidfVectorizer()` | 25 MB | 28 MB (1.11x) | 38 MB (1.50x) |
| Movie reviews | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 144 MB | 114 MB (0.79x) | 147 MB (1.03x) |
| Movie reviews | `HashingVectorizer()` | 32 MB | 17 MB (0.54x) | 19 MB (0.58x) |
| Movie reviews | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 172 MB | 186 MB (1.08x) | 229 MB (1.33x) |
| AG News | `CountVectorizer()` | 103 MB | 110 MB (1.07x) | 129 MB (1.25x) |
| AG News | `CountVectorizer(ngram_range=(1, 2))` | 475 MB | 480 MB (1.01x) | 638 MB (1.34x) |
| AG News | `TfidfVectorizer()` | 104 MB | 111 MB (1.07x) | 129 MB (1.24x) |
| AG News | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 393 MB | 415 MB (1.06x) | 496 MB (1.26x) |
| AG News | `HashingVectorizer()` | 128 MB | 96 MB (0.75x) | 75 MB (0.59x) |
| AG News | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 1,171 MB | 1,020 MB (0.87x) | 1,019 MB (0.87x) |
| DBpedia ontology | `CountVectorizer()` | 618 MB | 783 MB (1.27x) | 885 MB (1.43x) |
| DBpedia ontology | `CountVectorizer(ngram_range=(1, 2))` | 2,477 MB | 2,446 MB (0.99x) | 3,005 MB (1.21x) |
| DBpedia ontology | `TfidfVectorizer()` | 618 MB | 783 MB (1.27x) | 886 MB (1.43x) |
| DBpedia ontology | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 2,128 MB | 1,945 MB (0.91x) | 2,189 MB (1.03x) |
| DBpedia ontology | `HashingVectorizer()` | 480 MB | 615 MB (1.28x) | 533 MB (1.11x) |
| DBpedia ontology | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 1,260 MB | 1,077 MB (0.85x) | 1,157 MB (0.92x) |
| WikiText-103 | `CountVectorizer()` | 575 MB | 1,760 MB (3.06x) | 1,818 MB (3.16x) |
| WikiText-103 | `CountVectorizer(ngram_range=(1, 2))` | 1,128 MB | 836 MB (0.74x) | 1,307 MB (1.16x) |
| WikiText-103 | `TfidfVectorizer()` | 575 MB | 1,760 MB (3.06x) | 1,818 MB (3.16x) |
| WikiText-103 | `TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)` | 1,016 MB | 603 MB (0.59x) | 856 MB (0.84x) |
| WikiText-103 | `HashingVectorizer()` | 1,825 MB | 1,705 MB (0.93x) | 1,608 MB (0.88x) |
| WikiText-103 | `TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2)` | 314 MB | 287 MB (0.91x) | 344 MB (1.09x) |

Word unigrams on WikiText-103 are the worst case, at 3.2 times scikit-learn's
memory. vectorizerkit keeps a preprocessed copy of every document until the
counting is done, and a second, UTF-8 copy of those with non-ASCII characters
(nine in ten WikiText articles), while scikit-learn handles one document at a
time. The extra memory follows the size of the text, so it matters most when the
text is large and the vocabulary is small next to it.

### Run it

```bash
python bench/bench_real_datasets.py --list                       # datasets and terms
python bench/bench_real_datasets.py --datasets ag_news           # about 20 minutes
python bench/bench_real_datasets.py --json real.json             # all of it, about 85 minutes
```

The run behind these tables, with every single measurement, is
`bench/results/2026-12-24-py313-xeon-real.json`.

## Synthetic text

Synthetic corpus: 20,000 documents of 150 tokens (3M tokens, 23 MB),
Zipf-distributed over a 30,000-word vocabulary; `transform` on 5,000 unseen
documents. The `char` and `char_wb` cases use the first 5,000 documents
(and 1,250 unseen ones), because scikit-learn needs about 3 s per 1,000
documents for them. 4-vCPU Xeon @ 2.10 GHz, Python 3.13, scikit-learn 1.10,
numpy 2.5, 4 threads. Best of 3 runs. Every native result is checked equal to
scikit-learn's. This shared machine is noisy: scikit-learn's own times vary
by up to 30% between runs, so compare within a row (the speedup in brackets)
rather than across rows.

### Large inputs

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

### Small inputs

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

### Other systems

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

### Memory on synthetic text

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

### Run them

```bash
python bench/bench_fit_transform.py --docs 20000 --tokens 150 --json run.json
python bench/bench_small_inputs.py --pairs 31 --json small.json
```

The recorded runs behind these tables are
`bench/results/2026-12-23-py313-xeon-coverage.json` and
`bench/results/2026-12-23-py313-xeon-coverage-small.json`.
