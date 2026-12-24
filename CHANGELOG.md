# Changelog

## Unreleased

- Benchmark on public datasets (`bench/bench_real_datasets.py`). The README's
  speed and memory figures now come from it.

## 0.1.0

First release.

- Native `CountVectorizer`, `TfidfVectorizer` and `HashingVectorizer` for the
  `word`, `char` and `char_wb` analyzers, with output identical to
  scikit-learn 1.10.
- Multi-threaded fitting, transforming and hashing for large inputs;
  `set_num_threads()` and `VECTORIZERKIT_NUM_THREADS` control it.
- Configurations the native core cannot reproduce exactly run scikit-learn's
  own code; `set_fallback_warnings(True)` reports them.
- Wheels for Linux (x86_64, aarch64), macOS (Apple silicon, Intel) and Windows
  (x64, arm64), Python 3.12 to 3.15, including the free-threaded builds of 3.14
  and 3.15.
