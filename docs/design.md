# Design

Each class subclasses scikit-learn's own class, so constructor signatures,
parameter validation, `get_params`/`set_params`, `clone`, pickling,
`max_features`, `binary`, `dtype`, sparse-interface config and the TF-IDF
weighting are scikit-learn's code. Three private methods are replaced:

- `_count_vocab` (the per-token loop plus the `re.findall` tokenizer or the
  character n-gram slicing, 70% to 95% of scikit-learn's time) runs in
  `src/` when the configuration is natively supported. Preprocessing still
  calls the same Python callables (`str.lower`, scikit-learn's
  `build_preprocessor()`, `decode`), so lowercasing, `strip_accents`, custom
  preprocessors, `input="file"/"filename"` and byte decoding behave identically. Tokenization reproduces Python `re` semantics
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

## Native fit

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

## Results on every system

Tokenization and whitespace rules come from the running interpreter's Unicode
database, integers have fixed widths, and features are hashed from their UTF-8
bytes, so the output does not depend on the operating system, compiler or CPU.
On free-threaded Python the core runs without the GIL; it keeps no mutable
global state, and the vocabulary dict is locked while it is read.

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
