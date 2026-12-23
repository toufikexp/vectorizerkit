# vectorizerkit

Fast C++ drop-in replacements for scikit-learn's CountVectorizer, TfidfVectorizer and HashingVectorizer, with identical output and the same API, for the word, char and char_wb analyzers.

Built in C++17 with nanobind. Output is checked bit-for-bit against scikit-learn.

```python
from vectorizerkit import CountVectorizer, TfidfVectorizer, HashingVectorizer
```

## Design

Each class subclasses scikit-learn's own class, so constructor signatures,
parameter validation, `get_params`/`set_params`, `clone`, pickling,
`max_features`, `binary`, `dtype`, sparse-interface config and the TF-IDF
weighting are scikit-learn's code. Three private methods are replaced:

- `_count_vocab` (the per-token loop plus the `re.findall` tokenizer or the
  character n-gram slicing, 70% to 95% of scikit-learn's time) runs in
  `src/` when the configuration is natively supported. Preprocessing still calls the same Python callables
  (`str.lower`, sklearn's `build_preprocessor()`, `decode`), so lowercasing,
  `strip_accents`, custom preprocessors, `input="file"/"filename"` and byte
  decoding behave identically. Tokenization reproduces Python `re` semantics
  for `\b\w\w+\b`; the `\w` table is filled from the running interpreter's
  Unicode database at import, and a test checks every code point.
- The `char` and `char_wb` analyzers follow `_char_ngrams` and
  `_char_wb_ngrams` exactly: n-grams are counted in code points, runs of two
  or more whitespace characters become one space (a single whitespace
  character is kept as it is, as `re.sub(r"\s\s+", " ", ...)` does), words
  for `char_wb` are what `str.split()` returns, padded with one space, and a
  word no longer than n is counted once. The whitespace table also comes from
  the interpreter (`Py_UNICODE_ISSPACE`, which both `re` and `str.split`
  use). As in scikit-learn, these analyzers ignore `tokenizer`,
  `token_pattern` and `stop_words`.
- When fitting, the core also applies the `min_df`/`max_df` bounds and sorts
  the vocabulary, producing exactly the state scikit-learn reaches after
  `_limit_features` and `_sort_features`: values are sorted ranks, the dict
  keeps first-seen insertion order, and each matrix row lists its features in
  first-seen order. `_sort_features` / `_limit_features` recognise that state
  and skip work that would change nothing; on scikit-learn's own counting
  (fallbacks) they keep scikit-learn's results, in-place dict mutation and
  value types, with the O(V) loops vectorized for large vocabularies.
- `HashingVectorizer.transform` runs the analyzer and FeatureHasher's
  hashing in `src/`: each feature's UTF-8 bytes go through MurmurHash3
  (x86, 32-bit, seed 0, the hash `sklearn.utils.murmurhash3_32` computes),
  the column is `abs(h) % n_features` (with scikit-learn's special case for
  `h == -2**31`) and the sign follows `alternate_sign`. Each row comes back
  with its columns summed and sorted, zeros kept, which is the matrix
  FeatureHasher holds after `sum_duplicates`; scipy's `sum_duplicates`, then
  `binary`, scikit-learn's `normalize` and the sparse-interface conversion
  run on it unchanged.

### Native fit

1. Documents are preprocessed with the GIL held, then split into contiguous
   chunks of similar byte size.
2. Each chunk is tokenized and counted on its own thread, without the GIL,
   with its own token table. N-grams are keyed by token ids (a bigram is one
   64-bit key), so the joined `"a b"` string is built once per distinct
   feature instead of once per occurrence.
3. Chunks are merged in order: a feature first seen in chunk *c* is absent
   from earlier chunks, so numbering new features chunk by chunk, in each
   chunk's own first-seen order, reproduces the global first-seen order.
   The merge is sharded by hash across threads.
4. Features are sorted the way Python sorts `str` (code point order, which is
   UTF-8 byte order). Tokens never contain a space and every byte that can
   follow a shared prefix is above `0x20`, so `"t1 t2"` strings sort like
   their token sequences; features are sorted as sequences of token ranks,
   in parallel, without building strings.
5. Rows are rebuilt on worker threads while the main thread creates the
   vocabulary dict (the one step that must hold the GIL).

The work is split into fixed chunks, so the output is identical for any
number of threads; the test suite checks this against scikit-learn for 1 to
16 threads.

`transform` with a fitted vocabulary looks terms up in the Python dict for
small batches; large batches copy the dict into a native table (in parallel)
and count without the GIL. Small batches against a large vocabulary sort
each document's hits instead of allocating a counter per feature.

### Threads

```python
import vectorizerkit
vectorizerkit.set_num_threads(4)   # default: available CPUs, at most 8
```

`VECTORIZERKIT_NUM_THREADS` sets the default. Inputs under 1 MB of text run
on one thread. Results do not depend on the setting.

### Fallbacks

Anything the native core cannot reproduce exactly runs scikit-learn's own
implementation. That is logged on the `vectorizerkit` logger at DEBUG
level; `vectorizerkit.set_fallback_warnings(True)` (or
`VECTORIZERKIT_FALLBACK_WARNINGS=1`) also emits a `NativeFallbackWarning`.
By default no extra warning is raised, so code that turns warnings into
errors behaves as with scikit-learn.

| Configuration | Path |
|---|---|
| `analyzer="word"`, default `token_pattern`, no custom `tokenizer` | native |
| `analyzer="char"` or `"char_wb"` (any `tokenizer`, `token_pattern`, `stop_words`, which these analyzers ignore) | native |
| ... with any `lowercase`, `strip_accents`, `preprocessor`, `ngram_range` from 1 up, `min_df`/`max_df`/`max_features`, `vocabulary`, `binary`, `dtype`, `input`, `encoding` | native |
| `TfidfVectorizer` with the above (counting native, weighting is sklearn's sparse code) | native |
| `HashingVectorizer` with the analyzers above, any `n_features`, `alternate_sign`, `norm`, `binary`, and `dtype` float64, float32, int64 or int32 | native |
| callable `analyzer` | fallback: the analyzer is arbitrary Python code |
| custom `tokenizer` or non-default `token_pattern` with `analyzer="word"` | fallback: arbitrary Python code or regex |
| `HashingVectorizer` with another `dtype` (float16, int8, int16, bool, ...) | fallback: scipy sums duplicates in that type, where rounding or wraparound depends on summation order |
| `ngram_range` starting at 0, or with non-integer bounds | fallback, so that scikit-learn's own output or error is kept |
| documents with lone surrogates, non-str after decoding/preprocessing | fallback (for `HashingVectorizer` scikit-learn then raises its own encoding error if a surrogate lands in a feature) |
| an empty batch for `HashingVectorizer.transform` | scikit-learn's code, for its own error |

The wrapper overrides private scikit-learn methods (and reproduces
`HashingVectorizer.transform` step by step), so `pyproject.toml` pins
`scikit-learn>=1.10,<1.11`, the version the test suites have been run on.

## Performance

Synthetic corpus: 20,000 documents of 150 tokens (3M tokens, 23 MB),
Zipf-distributed over a 30,000-word vocabulary; `transform` on 5,000 unseen
documents. The `char` and `char_wb` cases use the first 5,000 documents
(and 1,250 unseen ones), because scikit-learn needs about 3 s per 1,000
documents for them. 4-vCPU Xeon @ 2.10 GHz, Python 3.13, scikit-learn 1.10,
numpy 2.5, 4 threads. Best of 3 runs. "main" is the previous version
(native word analyzer only; the char analyzers and `HashingVectorizer` ran
scikit-learn's code). Every native result is checked equal to
scikit-learn's. This shared machine is noisy: scikit-learn's own times vary
by up to 30% between runs, so compare within a row of the same run (the
speedup in brackets) rather than across rows.

`fit_transform`:

| Configuration | docs | scikit-learn | main | this version |
|---|---:|---:|---:|---:|
| `CountVectorizer()` | 20,000 | 2.82 s | 0.22 s | 0.21 s (13.5x) |
| `CountVectorizer(ngram_range=(1, 2))` | 20,000 | 12.10 s | 1.29 s | 1.40 s (8.6x) |
| `CountVectorizer(stop_words="english", min_df=2)` | 20,000 | 2.34 s | 0.21 s | 0.23 s (10.2x) |
| `TfidfVectorizer()` | 20,000 | 2.39 s | 0.23 s | 0.22 s (10.7x) |
| `CountVectorizer(ngram_range=(1, 2), min_df=2)` | 20,000 | 7.67 s | 0.63 s | 0.67 s (11.5x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 20,000 | 11.87 s | 1.34 s | 1.39 s (8.5x) |
| `HashingVectorizer()` | 20,000 | 1.91 s | 1.55 s | 0.12 s (16.0x) |
| `HashingVectorizer(ngram_range=(1, 2))` | 20,000 | 4.28 s | 2.33 s | 0.25 s (17.4x) |
| `HashingVectorizer(alternate_sign=False, norm=None, n_features=262144)` | 20,000 | 1.39 s | 1.93 s | 0.12 s (11.1x) |
| `CountVectorizer(analyzer="char", ngram_range=(1, 3))` | 5,000 | 4.75 s | 6.18 s | 0.40 s (11.9x) |
| `CountVectorizer(analyzer="char_wb", ngram_range=(2, 5))` | 5,000 | 11.39 s | 10.66 s | 1.15 s (9.9x) |
| `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)` | 5,000 | 9.38 s | 7.06 s | 0.90 s (10.5x) |
| `CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)` | 5,000 | 15.92 s | 13.64 s | 1.78 s (9.0x) |
| `HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4))` | 5,000 | 6.57 s | 8.36 s | 0.46 s (14.4x) |
| `HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=262144)` | 5,000 | 6.47 s | 4.77 s | 0.44 s (14.7x) |

`transform` (fitted on the same documents; for `HashingVectorizer`, which is
stateless, the same operation on the unseen documents):

| Configuration | scikit-learn | main | this version |
|---|---:|---:|---:|
| `CountVectorizer()` | 0.433 s | 0.029 s | 0.029 s (14.9x) |
| `CountVectorizer(ngram_range=(1, 2))` | 1.294 s | 0.306 s | 0.312 s (4.2x) |
| `CountVectorizer(stop_words="english", min_df=2)` | 0.589 s | 0.034 s | 0.032 s (18.6x) |
| `TfidfVectorizer()` | 0.341 s | 0.028 s | 0.029 s (12.0x) |
| `CountVectorizer(ngram_range=(1, 2), min_df=2)` | 1.157 s | 0.098 s | 0.101 s (11.4x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 1.266 s | 0.158 s | 0.143 s (8.8x) |
| `HashingVectorizer()` | 0.352 s | 0.494 s | 0.031 s (11.2x) |
| `HashingVectorizer(ngram_range=(1, 2))` | 0.611 s | 0.616 s | 0.062 s (9.9x) |
| `HashingVectorizer(alternate_sign=False, norm=None, n_features=262144)` | 0.390 s | 0.387 s | 0.029 s (13.3x) |
| `CountVectorizer(analyzer="char", ngram_range=(1, 3))` | 1.279 s | 1.080 s | 0.079 s (16.1x) |
| `CountVectorizer(analyzer="char_wb", ngram_range=(2, 5))` | 2.483 s | 1.870 s | 0.174 s (14.2x) |
| `TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2)` | 2.212 s | 1.436 s | 0.151 s (14.7x) |
| `CountVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2)` | 3.299 s | 3.262 s | 0.235 s (14.1x) |
| `HashingVectorizer(analyzer="char_wb", ngram_range=(2, 4))` | 1.552 s | 2.091 s | 0.107 s (14.5x) |
| `HashingVectorizer(analyzer="char", ngram_range=(1, 3), n_features=262144)` | 1.315 s | 1.028 s | 0.099 s (13.3x) |

The word-analyzer paths are unchanged by this version: timed against main in
interleaved pairs in one process (the six word configurations above and
`max_features=300`, on the large corpus and on 1 to 1,000 documents, fit and
transform), main's time divided by this version's is 0.93 to 1.05, which is
the noise level.

Small inputs (`bench/bench_small_inputs.py`, median of 31 interleaved pairs,
speed relative to scikit-learn; 1.00 means equal):

| Documents | native configurations | fallback configurations |
|---:|---|---|
| 1 | 1.04x to 2.55x | 0.93x to 1.02x |
| 10 | 1.32x to 3.79x | 0.99x to 1.07x |
| 100 | 2.24x to 4.51x | 0.98x to 1.01x |
| 1,000 | 3.35x to 5.31x | 0.99x to 1.05x |

A fallback is scikit-learn's own code plus a dispatch check of well under a
microsecond, so its ratio is 1.00 within measurement noise.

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

Recorded runs are in `bench/results/` (`*-coverage*.json` for this version).

## Tests

| Suite | What it checks |
|---|---|
| `tests/test_parity.py` | Bit-for-bit output on fixed corpora (ASCII, mixed scripts, every code point, edge cases) for every class and analyzer, vocabulary order and value types, fitted attributes, errors; the char analyzers and MurmurHash3 against scikit-learn on every code point and random input, the `h == -2**31` column, file-object input |
| `tests/test_sklearn_suite.py` | scikit-learn's own `feature_extraction/tests/test_text.py`, run with these classes substituted for scikit-learn's, on 1 and 4 threads |
| `tests/test_differential.py` | Property-based (Hypothesis) comparison on random corpora, Unicode and random parameter combinations, including raised errors and warnings, at random thread counts. `HYPOTHESIS_PROFILE=thorough` runs 3,000 examples per test |
| `tests/test_estimator_behaviour.py` | clone, params, pickle and deepcopy, Pipeline and GridSearchCV (also with worker processes), input containers, empty and degenerate corpora, refits, default warnings, `check_estimator`, thread-count determinism, concurrent use from Python threads, memory across repeated fits, for all three classes and the char analyzers |
| `tests/native/check_threads.cpp` | The C++ core alone under ThreadSanitizer: multi-threaded fit (word, char, char_wb), fixed-vocabulary counting and hashing equal their single-threaded results |

To run any suite on the multi-threaded path with small inputs, set
`VECTORIZERKIT_PARALLEL_MIN_BYTES=0` and `VECTORIZERKIT_NUM_THREADS=4`.

Sanitizer build (AddressSanitizer and UndefinedBehaviorSanitizer):

```bash
pip install --no-build-isolation --no-deps --target /tmp/vk-asan \
  -Ccmake.build-type=Debug \
  -Ccmake.define.CMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer -O1 -g" \
  -Ccmake.define.CMAKE_SHARED_LINKER_FLAGS="-fsanitize=address,undefined" .
LD_PRELOAD="$(gcc -print-file-name=libasan.so):$(gcc -print-file-name=libubsan.so)" \
  ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=/tmp/vk-asan python -m pytest -q
```

## Build, test, benchmark

```bash
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core nanobind scikit-learn pytest hypothesis
pip install --no-build-isolation -Cbuild-dir=/tmp/nvbuild .
python -m pytest -q
python bench/bench_fit_transform.py --docs 20000 --tokens 150 --json bench/results/run.json
python bench/bench_small_inputs.py --pairs 31 --json bench/results/small.json
```

## Layout

```
src/core.cpp        nanobind module: count_vocab(), hash_transform(), tokenize(), StopWords
src/analyze.hpp     word, char and char_wb feature generation
src/fit.hpp         chunked parallel fit: counting, merge, pruning, sorting, rows
src/hashing.hpp     MurmurHash3 and HashingVectorizer rows
src/ngram.hpp       feature index keyed by token-id sequences
src/counter.hpp     counting against a fixed vocabulary (transform)
src/parallel.hpp    fork-join helpers and parallel sorts
src/tokenize.hpp    \b\w\w+\b tokenizer over UTF-8
src/vocab.hpp       open-addressing string table
python/vectorizerkit/   drop-in classes, fallback logic, thread settings
tests/              parity, differential, estimator-behaviour and scikit-learn suites
bench/              large-corpus and small-batch benchmarks, recorded results
```
