# Tests

```bash
python -m venv .venv && . .venv/bin/activate
pip install ".[test]"
python -m pytest -q
```

Every push builds a wheel for each supported system and Python version and
runs all the suites below against it, installed in a fresh environment
(`.github/workflows/ci.yml`). The source distribution and the oldest supported
NumPy and SciPy are tested the same way.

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
