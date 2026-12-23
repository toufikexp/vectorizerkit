"""Time fit_transform/transform of vectorizerkit against scikit-learn.

Corpus: synthetic documents of a fixed token count drawn from a Zipf(1)
distribution over a random lowercase vocabulary, joined by spaces with light
punctuation and capitalization, so every token passes through lowercasing and
the default token pattern. Every timed native result is also checked for
exact equality with scikit-learn's.

    python bench/bench_fit_transform.py --docs 20000 --tokens 150 --repeat 5

The char and char_wb cases run on the first --char-docs documents (scikit-learn
needs about 3 s per 1,000 documents for them).

The native core uses vectorizerkit.get_num_threads() threads for large
inputs (VECTORIZERKIT_NUM_THREADS overrides it).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import re
import string
import sys
import time
import warnings

import numpy as np
import sklearn
from sklearn.feature_extraction import text as sk

import vectorizerkit as nv


def make_corpus(n_docs, n_tokens, vocab_size, seed):
    rng = random.Random(seed)
    words = set()
    while len(words) < vocab_size:
        words.add("".join(rng.choices(string.ascii_lowercase, k=rng.randint(3, 10))))
    words = sorted(words)
    weights = [1.0 / (r + 1) for r in range(vocab_size)]
    docs = []
    for _ in range(n_docs):
        toks = rng.choices(words, weights, k=n_tokens)
        out = []
        for i, t in enumerate(toks):
            if i % 17 == 0:
                t = t.capitalize()
            out.append(t)
            out.append(", " if i % 11 == 10 else " ")
        docs.append("".join(out))
    return docs


def best_time(fn, repeat):
    times = []
    out = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
    return min(times), out


def same_fitted(a, b):
    if not hasattr(b, "vocabulary_"):  # HashingVectorizer is stateless
        return True
    return list(a.vocabulary_.items()) == list(b.vocabulary_.items())


def same(a, b):
    return (
        type(a) is type(b)
        and a.shape == b.shape
        and a.dtype == b.dtype
        and np.array_equal(a.indptr, b.indptr)
        and np.array_equal(a.indices, b.indices)
        and a.data.tobytes() == b.data.tobytes()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--tokens", type=int, default=150)
    ap.add_argument("--vocab", type=int, default=30000)
    ap.add_argument("--repeat", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--char-docs", type=int, default=5000)
    ap.add_argument("--only", help="run only cases whose name contains this")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="time configurations that fall back (e.g. on older builds)")
    ap.add_argument("--json", help="write results to this file")
    args = ap.parse_args()

    docs = make_corpus(args.docs, args.tokens, args.vocab, args.seed)
    pat = re.compile(r"(?u)\b\w\w+\b")
    n_tok = sum(len(pat.findall(d)) for d in docs)
    unseen = make_corpus(args.docs // 4, args.tokens, args.vocab, args.seed + 1)

    cases = [
        ("CountVectorizer", {}),
        ("CountVectorizer", {"ngram_range": (1, 2)}),
        ("CountVectorizer", {"stop_words": "english", "min_df": 2}),
        ("TfidfVectorizer", {}),
        ("CountVectorizer", {"ngram_range": (1, 2), "min_df": 2}),
        ("TfidfVectorizer", {"ngram_range": (1, 3), "min_df": 2, "sublinear_tf": True}),
        ("HashingVectorizer", {}),
        ("HashingVectorizer", {"ngram_range": (1, 2)}),
        ("HashingVectorizer", {"alternate_sign": False, "norm": None, "n_features": 2**18}),
        ("CountVectorizer", {"analyzer": "char", "ngram_range": (1, 3)}),
        ("CountVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 5)}),
        ("TfidfVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 4), "min_df": 2}),
        ("CountVectorizer", {"analyzer": "char", "ngram_range": (2, 5), "min_df": 2}),
        ("HashingVectorizer", {"analyzer": "char_wb", "ngram_range": (2, 4)}),
        ("HashingVectorizer", {"analyzer": "char", "ngram_range": (1, 3), "n_features": 2**18}),
    ]
    char_docs, char_unseen = docs[: args.char_docs], unseen[: args.char_docs // 4]
    rows = []
    nv.set_fallback_warnings(True)
    if not args.allow_fallback:
        warnings.simplefilter("error", nv.NativeFallbackWarning)
    for cls_name, params in cases:
        p = ", ".join(f"{k}={v}" for k, v in params.items()) or "defaults"
        if args.only and args.only not in f"{cls_name} {p}":
            continue
        sk_cls, nv_cls = getattr(sk, cls_name), getattr(nv, cls_name)
        is_char = params.get("analyzer") in ("char", "char_wb")
        docs_c, unseen_c = (char_docs, char_unseen) if is_char else (docs, unseen)
        sk_rep = max(1, min(3, args.repeat))
        t_sk, X_sk = best_time(lambda: sk_cls(**params).fit_transform(docs_c), sk_rep)
        t_nv, X_nv = best_time(lambda: nv_cls(**params).fit_transform(docs_c), args.repeat)
        fitted_sk = sk_cls(**params).fit(docs_c)
        fitted_nv = nv_cls(**params).fit(docs_c)
        tt_sk, T_sk = best_time(lambda: fitted_sk.transform(unseen_c), sk_rep)
        tt_nv, T_nv = best_time(lambda: fitted_nv.transform(unseen_c), args.repeat)
        ok = same(X_sk, X_nv) and same(T_sk, T_nv) and same_fitted(fitted_nv, fitted_sk)
        n_tok_c = n_tok if not is_char else sum(len(pat.findall(d)) for d in docs_c)
        rows.append(
            {
                "estimator": cls_name,
                "params": {k: str(v) for k, v in params.items()},
                "fit_transform_s": {"sklearn": t_sk, "vectorizerkit": t_nv},
                "docs": len(docs_c),
                "fit_transform_ns_per_token": {
                    "sklearn": t_sk / n_tok_c * 1e9,
                    "vectorizerkit": t_nv / n_tok_c * 1e9,
                },
                "fit_transform_speedup": t_sk / t_nv,
                "transform_s": {"sklearn": tt_sk, "vectorizerkit": tt_nv},
                "transform_speedup": tt_sk / tt_nv,
                "identical_output": bool(ok),
                "n_features": int(X_sk.shape[1]),
            }
        )
        print(
            f"{cls_name:17s} {p:50s} fit_transform sklearn {t_sk:7.3f}s "
            f"native {t_nv:7.3f}s  x{t_sk / t_nv:5.1f} | "
            f"transform {tt_sk:6.3f}s / {tt_nv:6.3f}s x{tt_sk / tt_nv:5.1f} | identical={ok}",
            flush=True,
        )

    meta = {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "numpy": np.__version__,
        "vectorizerkit": nv.__version__,
        "threads": nv.get_num_threads(),
        "machine": platform.machine(),
        "cpu": _cpu_name(),
        "cpus": os.cpu_count(),
        "corpus": {
            "docs": args.docs,
            "tokens_per_doc": args.tokens,
            "vocab": args.vocab,
            "analyzer_tokens": n_tok,
            "chars": sum(map(len, docs)),
            "unseen_docs_for_transform": len(unseen),
            "char_analyzer_docs": len(char_docs),
            "char_analyzer_unseen_docs": len(char_unseen),
        },
        "repeat": args.repeat,
    }
    print(json.dumps(meta))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"meta": meta, "results": rows}, f, indent=2)


def _cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


if __name__ == "__main__":
    main()
