# vectorizerkit

Fast C++ drop-in replacements for scikit-learn's CountVectorizer, TfidfVectorizer and HashingVectorizer, with identical output and the same API.

Built in C++17 with nanobind. Output is checked bit-for-bit against scikit-learn.

```python
from vectorizerkit import CountVectorizer, TfidfVectorizer, HashingVectorizer
```

## Design

Each class subclasses scikit-learn's own class, so constructor signatures,
parameter validation, `get_params`/`set_params`, `clone`, pickling,
`min_df`/`max_df`/`max_features`, `binary`, `dtype`, sparse-interface config
and the TF-IDF weighting are scikit-learn's code. Two private methods are
replaced:

- `_count_vocab` (the per-token loop, ~45% of sklearn's time, plus the
  `re.findall` tokenizer, ~25%) runs in `src/` when the configuration is
  natively supported. Preprocessing still calls the same Python callables
  (`str.lower`, sklearn's `build_preprocessor()`, `decode`), so lowercasing,
  `strip_accents`, custom preprocessors, `input="file"/"filename"` and byte
  decoding behave identically. Tokenization reproduces Python `re` semantics
  for `\b\w\w+\b`; the `\w` table is filled from the running interpreter's
  Unicode database at import, and a test checks every code point.
- `_sort_features` / `_limit_features` keep scikit-learn's results, in-place
  dict mutation, value types and insertion order, but run their O(V) loops in
  C builtins instead of Python bytecode.

Anything the native core cannot reproduce exactly runs scikit-learn's own
implementation and emits `NativeFallbackWarning` naming the reason.

| Configuration | Path |
|---|---|
| `analyzer="word"`, default `token_pattern`, no custom `tokenizer` | native |
| ... with any `lowercase`, `strip_accents`, `preprocessor`, `stop_words`, `ngram_range`, `min_df`/`max_df`/`max_features`, `vocabulary`, `binary`, `dtype`, `input`, `encoding` | native |
| `TfidfVectorizer` with the above (counting native, weighting is sklearn's sparse code) | native |
| `analyzer="char"`, `"char_wb"`, callable analyzer | fallback |
| custom `tokenizer` or non-default `token_pattern` | fallback |
| documents with lone surrogates, non-str after decoding/preprocessing | fallback |
| `HashingVectorizer` | fallback |

Fixed-vocabulary transforms look terms up in the fitted dict directly for
small batches and build a native table once the batch is large relative to
the vocabulary, so a one-document `transform` never pays O(V).

The wrapper overrides private scikit-learn methods, so `pyproject.toml` pins
`scikit-learn>=1.10,<1.11`, the version the parity suite has been run on.

## Build, test, benchmark

```bash
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core nanobind scikit-learn pytest
pip install --no-build-isolation -Cbuild-dir=/tmp/nvbuild .
python -m pytest -q
python bench/bench_fit_transform.py --docs 20000 --tokens 150 --json bench/results/run.json
```

## Layout

```
src/core.cpp        nanobind module: count_vocab(), tokenize()
src/counter.hpp     document-term counting, sklearn feature order and ids
src/tokenize.hpp    \b\w\w+\b tokenizer over UTF-8
src/vocab.hpp       open-addressing string table
python/vectorizerkit/   drop-in classes, fallback logic
tests/              parity suite against scikit-learn
bench/              fit_transform/transform benchmark and recorded results
```
