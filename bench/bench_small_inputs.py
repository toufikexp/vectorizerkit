"""Small batches: vectorizerkit against scikit-learn, call by call.

For 1, 10, 100 and 1,000 documents, each configuration's fit_transform (and
transform with a fitted vocabulary, where there is one) is timed in
interleaved pairs with scikit-learn's, and the median ratio of the pairs is
reported (above 1.00 means faster than scikit-learn). Interleaving cancels
most of the drift on a shared machine. Every result is checked equal.

    python bench/bench_small_inputs.py --pairs 31 --json bench/results/small.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings

import numpy as np
from sklearn.feature_extraction import text as sk

import vectorizerkit as nv

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from bench_fit_transform import make_corpus, same  # noqa: E402

CASES = [
    ("CountVectorizer", {}, True),
    ("CountVectorizer", {"ngram_range": (1, 2)}, True),
    ("TfidfVectorizer", {"stop_words": "english"}, True),
    ("CountVectorizer", {"analyzer": "char", "ngram_range": (1, 3)}, True),
    ("CountVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 5)}, True),
    ("TfidfVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 4)}, True),
    ("HashingVectorizer", {}, True),
    ("HashingVectorizer", {"ngram_range": (1, 2), "norm": None}, True),
    ("HashingVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 4)}, True),
    ("HashingVectorizer", {"analyzer": "char", "ngram_range": (1, 2), "n_features": 2**10}, True),
    # Fallbacks: the cost is the dispatch check.
    ("CountVectorizer", {"tokenizer": str.split, "token_pattern": None}, False),
    ("HashingVectorizer", {"analyzer": str.split}, False),
    ("HashingVectorizer", {"dtype": np.int16, "norm": None}, False),
]


def ratio(fn_sk, fn_nv, pairs):
    """Median of t_sklearn / t_native over interleaved pairs."""
    for _ in range(3):  # warm up
        fn_sk()
        fn_nv()
    rs = []
    for i in range(pairs):
        if i % 2:
            t0 = time.perf_counter(); a = fn_nv(); t1 = time.perf_counter()
            b = fn_sk(); t2 = time.perf_counter()
            rs.append((t2 - t1) / (t1 - t0))
        else:
            t0 = time.perf_counter(); b = fn_sk(); t1 = time.perf_counter()
            a = fn_nv(); t2 = time.perf_counter()
            rs.append((t1 - t0) / (t2 - t1))
    return statistics.median(rs), a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=31)
    ap.add_argument("--sizes", default="1,10,100,1000")
    ap.add_argument("--json")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    pool = make_corpus(max(sizes) * 2, 60, 5000, 7)
    warnings.simplefilter("ignore")
    rows = []
    for cls_name, params, native in CASES:
        sk_cls, nv_cls = getattr(sk, cls_name), getattr(nv, cls_name)
        label = ", ".join(f"{k}={getattr(v, '__name__', v)}" for k, v in params.items()) or "defaults"
        for n in sizes:
            docs, unseen = pool[:n], pool[n:2 * n]
            r_fit, a, b = ratio(lambda: sk_cls(**params).fit_transform(docs),
                                lambda: nv_cls(**params).fit_transform(docs), args.pairs)
            ok = same(a, b)
            r_tr = None
            if cls_name != "HashingVectorizer":
                f_sk, f_nv = sk_cls(**params).fit(docs), nv_cls(**params).fit(docs)
                r_tr, a, b = ratio(lambda: f_sk.transform(unseen), lambda: f_nv.transform(unseen),
                                   args.pairs)
                ok = ok and same(a, b)
            rows.append({"estimator": cls_name, "params": label, "native": native, "docs": n,
                         "fit_transform_speedup": r_fit, "transform_speedup": r_tr,
                         "identical_output": ok})
            tr = f"{r_tr:5.2f}x" if r_tr is not None else "   - "
            print(f"{cls_name:17s} {label:45s} {n:5d} docs  fit_transform {r_fit:5.2f}x  "
                  f"transform {tr}  identical={ok}", flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"pairs": args.pairs, "results": rows}, f, indent=2)


if __name__ == "__main__":
    main()
