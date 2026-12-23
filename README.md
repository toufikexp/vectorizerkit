# vectorizerkit

Fast C++ drop-in replacements for scikit-learn's CountVectorizer, TfidfVectorizer and HashingVectorizer, with identical output and the same API.

Built in C++17 with nanobind. Output is checked bit-for-bit against scikit-learn.

```python
from vectorizerkit import CountVectorizer, TfidfVectorizer, HashingVectorizer
```

## Design

Each class subclasses scikit-learn's own class, so constructor signatures,
parameter validation, `get_params`/`set_params`, `clone`, pickling,
`max_features`, `binary`, `dtype`, sparse-interface config and the TF-IDF
weighting are scikit-learn's code. Three private methods are replaced:

- `_count_vocab` (the per-token loop plus the `re.findall` tokenizer, about
  70% of scikit-learn's time) runs in `src/` when the configuration is
  natively supported. Preprocessing still calls the same Python callables
  (`str.lower`, sklearn's `build_preprocessor()`, `decode`), so lowercasing,
  `strip_accents`, custom preprocessors, `input="file"/"filename"` and byte
  decoding behave identically. Tokenization reproduces Python `re` semantics
  for `\b\w\w+\b`; the `\w` table is filled from the running interpreter's
  Unicode database at import, and a test checks every code point.
- When fitting, the core also applies the `min_df`/`max_df` bounds and sorts
  the vocabulary, producing exactly the state scikit-learn reaches after
  `_limit_features` and `_sort_features`: values are sorted ranks, the dict
  keeps first-seen insertion order, and each matrix row lists its features in
  first-seen order. `_sort_features` / `_limit_features` recognise that state
  and skip work that would change nothing; on scikit-learn's own counting
  (fallbacks) they keep scikit-learn's results, in-place dict mutation and
  value types, with the O(V) loops vectorized for large vocabularies.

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
| ... with any `lowercase`, `strip_accents`, `preprocessor`, `stop_words`, `ngram_range`, `min_df`/`max_df`/`max_features`, `vocabulary`, `binary`, `dtype`, `input`, `encoding` | native |
| `TfidfVectorizer` with the above (counting native, weighting is sklearn's sparse code) | native |
| `analyzer="char"`, `"char_wb"`, callable analyzer | fallback |
| custom `tokenizer` or non-default `token_pattern` | fallback |
| documents with lone surrogates, non-str after decoding/preprocessing | fallback |
| `HashingVectorizer` | scikit-learn's implementation (not native yet) |

The wrapper overrides private scikit-learn methods, so `pyproject.toml` pins
`scikit-learn>=1.10,<1.11`, the version the test suites have been run on.

## Performance

Synthetic corpus: 20,000 documents of 150 tokens (3M tokens, 23 MB),
Zipf-distributed over a 30,000-word vocabulary; transform on 5,000 unseen
documents. 4-vCPU Xeon @ 2.10 GHz, Python 3.13, scikit-learn 1.10, numpy 2.5,
4 threads. Best of 3 to 5 runs, all three measured in the same session;
every native result is checked equal to scikit-learn's. Run-to-run noise on
this shared machine is about 10%.

`fit_transform`:

| Configuration | scikit-learn | 0.1.0 (single-threaded) | current |
|---|---:|---:|---:|
| `CountVectorizer()` | 1.37 s | 0.28 s (4.9x) | 0.15 s (9.0x) |
| `ngram_range=(1, 2)` | 8.56 s | 4.64 s (1.8x) | 0.96 s (8.9x) |
| `stop_words="english", min_df=2` | 1.65 s | 0.32 s (5.1x) | 0.16 s (10.3x) |
| `TfidfVectorizer()` | 1.41 s | 0.33 s (4.3x) | 0.16 s (8.6x) |
| `ngram_range=(1, 2), min_df=2` | 5.80 s | 2.60 s (2.2x) | 0.48 s (12.1x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 10.85 s | 5.65 s (1.9x) | 0.99 s (11.0x) |

`transform` (fitted on the corpus above):

| Configuration | scikit-learn | 0.1.0 | current |
|---|---:|---:|---:|
| `CountVectorizer()` | 0.274 s | 0.045 s (6.1x) | 0.019 s (14.4x) |
| `ngram_range=(1, 2)` (1.5M features) | 0.716 s | 0.346 s (2.1x) | 0.248 s (2.9x) |
| `stop_words="english", min_df=2` | 0.320 s | 0.053 s (6.0x) | 0.021 s (15.2x) |
| `TfidfVectorizer()` | 0.251 s | 0.048 s (5.2x) | 0.019 s (13.2x) |
| `ngram_range=(1, 2), min_df=2` | 0.637 s | 0.216 s (2.9x) | 0.065 s (9.8x) |
| `TfidfVectorizer(ngram_range=(1, 3), min_df=2, sublinear_tf=True)` | 1.030 s | 0.571 s (1.8x) | 0.106 s (9.7x) |

With bigrams, about 0.5 s of the 0.96 s fit is building the 1.5M-entry
vocabulary dict, which has to hold the GIL; transform with that vocabulary
spends most of its time copying the dict into a native table.

Small inputs (median of 31 interleaved pairs, speed relative to
scikit-learn; 1.00 means equal):

| Documents | native configurations | fallback configurations |
|---:|---|---|
| 1 | 1.00x to 1.39x | 0.96x to 1.00x (a fixed ~1 µs dispatch check) |
| 10 | 1.01x to 3.5x | 0.99x to 1.07x |
| 100 | 1.6x to 6.9x | 0.98x to 1.22x |
| 1,000 | 2.3x to 7.3x | 1.00x to 1.23x |

A one-document `transform` against the 1.5M-feature bigram vocabulary takes
55 µs (scikit-learn: 127 µs; 0.1.0: 886 µs, which allocated a counter per
feature on every call).

Recorded runs of `bench/bench_fit_transform.py` are in `bench/results/`.

## Tests

| Suite | What it checks |
|---|---|
| `tests/test_parity.py` | Bit-for-bit output on fixed corpora (ASCII, mixed scripts, every code point, edge cases), vocabulary order and value types, fitted attributes, errors |
| `tests/test_sklearn_suite.py` | scikit-learn's own `feature_extraction/tests/test_text.py`, run with these classes substituted for scikit-learn's, on 1 and 4 threads |
| `tests/test_differential.py` | Property-based (Hypothesis) comparison on random corpora, Unicode and random parameter combinations, including raised errors and warnings, at random thread counts. `HYPOTHESIS_PROFILE=thorough` runs 3,000 examples per test |
| `tests/test_estimator_behaviour.py` | clone, params, pickle and deepcopy, Pipeline and GridSearchCV (also with worker processes), input containers, empty and degenerate corpora, refits, default warnings, `check_estimator`, thread-count determinism, concurrent use from Python threads, memory across repeated fits |
| `tests/native/check_threads.cpp` | The C++ core alone under ThreadSanitizer: multi-threaded results equal single-threaded ones |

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
```

## Layout

```
src/core.cpp        nanobind module: count_vocab(), tokenize(), StopWords
src/fit.hpp         chunked parallel fit: counting, merge, pruning, sorting, rows
src/ngram.hpp       feature index keyed by token-id sequences
src/counter.hpp     counting against a fixed vocabulary (transform)
src/parallel.hpp    fork-join helpers and parallel sorts
src/tokenize.hpp    \b\w\w+\b tokenizer over UTF-8
src/vocab.hpp       open-addressing string table
python/vectorizerkit/   drop-in classes, fallback logic, thread settings
tests/              parity, differential, estimator-behaviour and scikit-learn suites
bench/              fit_transform/transform benchmark and recorded results
```
