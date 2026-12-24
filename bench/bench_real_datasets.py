"""Compare vectorizerkit with scikit-learn on public text datasets.

    python bench/bench_real_datasets.py --json real.json
    python bench/bench_real_datasets.py --datasets ag_news --repeat 3
    python bench/bench_real_datasets.py --list

The datasets are downloaded once to --cache (default ~/.cache/vectorizerkit-bench),
checked against a SHA-256 and read straight from the archives. Nothing is
extracted. Each has its own terms, shown by --list: AG News is for
non-commercial use.

Every measurement runs in a new Python process: load the documents, then time
fit_transform on the training documents and transform on the held-out ones.
The three variants (scikit-learn, vectorizerkit on one thread, vectorizerkit on
its default number of threads) take turns, starting with a different one in each
round, so that a slow moment on the machine does not favour one of them.
Memory is the peak resident size during fit_transform minus the size just
before it (Linux only).

Each process also returns a SHA-256 over the exact bytes of both matrices, the
vocabulary in order and the IDF weights. The script stops with an error if any
of them differs from scikit-learn's.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import platform
import statistics
import subprocess
import sys
import tarfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path

FAST_AI = "https://s3.amazonaws.com/fast-ai-nlp/"
DATASETS = {
    "movie_reviews": {
        "title": "Movie reviews (Pang and Lee, polarity 2.0)",
        "url": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip",
        "sha256": "a41211ae685019137410268134db6a1a14428c89b671eb83056151a878539008",
        "terms": "CC BY 4.0, distributed by NLTK",
        "split": "folds 1 to 9 for fit, fold 10 held out",
    },
    "ag_news": {
        "title": "AG News",
        "url": FAST_AI + "ag_news_csv.tgz",
        "sha256": "9a8c300eabb45750237fcc669f61cb8a3448f3ef6f6098e1ce340e444f6872be",
        "terms": "research and other non-commercial use, distributed by fast.ai",
        "split": "the dataset's own train and test sets",
    },
    "dbpedia": {
        "title": "DBpedia ontology",
        "url": FAST_AI + "dbpedia_csv.tgz",
        "sha256": "42db5221ddedddb673a4cabcc5f3a7d869714c878bcfe4ba94b29d14aa38e417",
        "terms": "CC BY-SA and GFDL, distributed by fast.ai",
        "split": "the dataset's own train and test sets",
    },
    "wikitext103": {
        "title": "WikiText-103",
        "url": FAST_AI + "wikitext-103.tgz",
        "sha256": "27b89e94d98a9f9db74588a2e75b04378ee21569ce55d329d3e73e27d0952551",
        "terms": "CC BY-SA, distributed by fast.ai",
        "split": "every tenth training article held out",
    },
}

# name -> (class, parameters)
CONFIGS = {
    "count": ("CountVectorizer", {}),
    "count-bigram": ("CountVectorizer", {"ngram_range": (1, 2)}),
    "tfidf": ("TfidfVectorizer", {}),
    "tfidf-bigram": (
        "TfidfVectorizer",
        {"ngram_range": (1, 2), "min_df": 2, "sublinear_tf": True},
    ),
    "hashing": ("HashingVectorizer", {}),
    "tfidf-char": (
        "TfidfVectorizer",
        {"analyzer": "char_wb", "ngram_range": (3, 5), "min_df": 2},
    ),
    # Not covered by the C++ core: runs scikit-learn's own code.
    "tfidf-custom-pattern": ("TfidfVectorizer", {"token_pattern": r"\w{1,}"}),
}

# Runs that use only the first documents, because scikit-learn would need
# many minutes or more memory than a 16 GB machine has. (fit, held out)
CAPS = {
    ("dbpedia", "tfidf-char"): (100_000, 20_000),
    ("wikitext103", "count-bigram"): (5_000, 1_000),
    ("wikitext103", "tfidf-bigram"): (5_000, 1_000),
    ("wikitext103", "tfidf-char"): (2_000, 500),
}
ONLY = {"tfidf-custom-pattern": ("ag_news",)}
VARIANTS = ("sklearn", "vectorizerkit-1", "vectorizerkit")


def fetch(name, cache):
    spec = DATASETS[name]
    path = Path(cache) / spec["url"].rsplit("/", 1)[1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {spec['url']}", file=sys.stderr, flush=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(spec["url"]) as r, open(part, "wb") as f:
            while block := r.read(1 << 20):
                f.write(block)
        part.replace(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    if h.hexdigest() != spec["sha256"]:
        raise SystemExit(f"{path}: unexpected SHA-256 {h.hexdigest()}")
    return path


def _csv_rows(path, member):
    csv.field_size_limit(2**31 - 1)
    with tarfile.open(path) as tar:
        f = io.TextIOWrapper(tar.extractfile(member), encoding="utf-8", newline="")
        yield from csv.reader(f)


def load(name, cache):
    """Return train documents, train labels, held-out documents, their labels."""
    path = Path(cache) / DATASETS[name]["url"].rsplit("/", 1)[1]
    train, y_train, test, y_test = [], [], [], []
    if name == "movie_reviews":
        with zipfile.ZipFile(path) as z:
            for member in sorted(z.namelist()):
                if member.endswith(".txt"):
                    label, file = member.split("/")[1:]
                    held_out = file.startswith("cv9")
                    (test if held_out else train).append(z.read(member).decode("utf-8"))
                    (y_test if held_out else y_train).append(label)
    elif name == "wikitext103":
        for i, (text,) in enumerate(_csv_rows(path, "wikitext-103/train.csv")):
            (test if i % 10 == 9 else train).append(text)
    else:
        folder = {"ag_news": "ag_news_csv", "dbpedia": "dbpedia_csv"}[name]
        for docs, labels, part in ((train, y_train, "train"), (test, y_test, "test")):
            for label, title, body in _csv_rows(path, f"{folder}/{part}.csv"):
                # AG News marks line breaks with a backslash.
                docs.append(f"{title} {body}".replace("\\", " "))
                labels.append(int(label))
    return train, y_train, test, y_test


def _rss_kb(field):
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(field):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _reset_peak():
    try:
        with open("/proc/self/clear_refs", "w") as f:
            f.write("5")
        return True
    except OSError:
        return False


def _hash_matrix(h, X):
    h.update(f"{type(X).__name__} {X.shape} {X.dtype} {X.indices.dtype} {X.indptr.dtype}".encode())
    for a in (X.indptr, X.indices, X.data):
        h.update(a.tobytes())


def fingerprint(vectorizer, *matrices):
    h = hashlib.sha256()
    for X in matrices:
        _hash_matrix(h, X)
    vocabulary = getattr(vectorizer, "vocabulary_", None)
    if vocabulary is not None:
        h.update("\0".join(vocabulary).encode("utf-8", "surrogatepass"))
        h.update(",".join(map(str, vocabulary.values())).encode())
        h.update(repr(sorted({type(v).__name__ for v in vocabulary.values()})).encode())
    if hasattr(vectorizer, "idf_"):
        h.update(vectorizer.idf_.tobytes())
    return h.hexdigest()


def make_vectorizer(variant, config):
    cls_name, params = CONFIGS[config]
    if variant == "sklearn":
        from sklearn.feature_extraction import text as module
    else:
        import vectorizerkit as module

        if variant == "vectorizerkit-1":
            module.set_num_threads(1)
    return getattr(module, cls_name)(**params)


def measure(name, config, variant, cache):
    train, _, test, _ = load(name, cache)
    n_train, n_test = CAPS.get((name, config), (None, None))
    train, test = train[:n_train], test[:n_test]
    vectorizer = make_vectorizer(variant, config)
    native = None
    if variant != "sklearn":
        import vectorizerkit

        vectorizerkit.set_fallback_warnings(True)
    gc.collect()
    has_peak = _reset_peak()
    before = _rss_kb("VmRSS")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        X = vectorizer.fit_transform(train)
        fit_s = time.perf_counter() - t0
    peak = _rss_kb("VmHWM")
    if variant != "sklearn":
        native = not any(w.category is vectorizerkit.NativeFallbackWarning for w in caught)
        vectorizerkit.set_fallback_warnings(False)
    gc.collect()
    t0 = time.perf_counter()
    T = vectorizer.transform(test)
    transform_s = time.perf_counter() - t0
    return {
        "fit_transform_s": fit_s,
        "transform_s": transform_s,
        "peak_mb": (peak - before) / 1024 if has_peak and peak and before else None,
        "fingerprint": fingerprint(vectorizer, X, T),
        "native": native,
        "docs": len(train),
        "held_out_docs": len(test),
        "chars": sum(map(len, train)),
        "features": int(X.shape[1]),
        "stored_values": int(X.nnz),
    }


def make_classifier(name):
    if name == "LinearSVC":
        from sklearn.svm import LinearSVC

        return LinearSVC(random_state=0)
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(max_iter=1000)


def measure_pipeline(name, config, classifier, variant, cache):
    """Train and score a text classifier, timing each step."""
    train, y_train, test, y_test = load(name, cache)
    vectorizer = make_vectorizer(variant, config)
    clf = make_classifier(classifier)
    gc.collect()
    t = [time.perf_counter()]
    X = vectorizer.fit_transform(train)
    t.append(time.perf_counter())
    clf.fit(X, y_train)
    t.append(time.perf_counter())
    T = vectorizer.transform(test)
    t.append(time.perf_counter())
    predicted = clf.predict(T)
    t.append(time.perf_counter())
    steps = ("vectorize_train_s", "train_classifier_s", "vectorize_test_s", "predict_s")
    out = {k: b - a for k, a, b in zip(steps, t, t[1:])}
    out["total_s"] = t[-1] - t[0]
    out["accuracy"] = sum(int(p == y) for p, y in zip(predicted, y_test)) / len(y_test)
    h = hashlib.sha256(fingerprint(vectorizer, X, T).encode())
    h.update(clf.coef_.tobytes() + predicted.tobytes())
    out["fingerprint"] = h.hexdigest()
    return out


def run_worker(job):
    isolated = ["-I"] if sys.flags.isolated else []
    cmd = [sys.executable, *isolated, os.path.abspath(__file__), "--worker", json.dumps(job)]
    done = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if done.returncode:
        raise SystemExit(f"worker failed with exit code {done.returncode}: {job}")
    return json.loads(done.stdout.splitlines()[-1])


def run_case(job, repeat, timed):
    """Run each variant `repeat` times in turn. `timed` names the figures to keep."""
    runs = {v: [] for v in VARIANTS}
    for i in range(repeat):
        k = i % len(VARIANTS)
        for v in VARIANTS[k:] + VARIANTS[:k]:
            runs[v].append(run_worker({**job, "variant": v}))
    prints = {r["fingerprint"] for rs in runs.values() for r in rs}
    if len(prints) != 1:
        raise SystemExit(f"OUTPUT DIFFERS from scikit-learn: {job}")
    figures = {}
    for v, rs in runs.items():
        figures[v] = {}
        for k in timed:
            values = [r[k] for r in rs]
            if None not in values:
                figures[v][k] = {"median": statistics.median(values), "runs": values}
    return figures, runs[VARIANTS[-1]][0]


def cpu_name():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def describe():
    import numpy
    import scipy
    import sklearn

    import vectorizerkit

    return {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "vectorizerkit": vectorizerkit.__version__,
        "default_threads": vectorizerkit.get_num_threads(),
        "cpu": cpu_name(),
        "cpus": os.cpu_count(),
        "system": f"{platform.system()} {platform.machine()}",
        "date": time.strftime("%Y-%m-%d"),
    }


def main():
    ap = argparse.ArgumentParser(description="vectorizerkit against scikit-learn on public datasets")
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--configs", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/vectorizerkit-bench"))
    ap.add_argument("--no-vectorizers", action="store_true", help="only run the classifier example")
    ap.add_argument("--no-classifier", action="store_true", help="skip the classifier example")
    ap.add_argument("--json", help="write every single run to this file")
    ap.add_argument("--list", action="store_true", help="show the datasets and their terms")
    ap.add_argument("--worker", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.worker:
        job = json.loads(args.worker)
        fn = measure_pipeline if "classifier" in job else measure
        print(json.dumps(fn(**job)))
        return
    if args.list:
        for name, d in DATASETS.items():
            print(f"{name}: {d['title']}\n  {d['url']}\n  terms: {d['terms']}\n  split: {d['split']}")
        return

    result = {"meta": describe(), "vectorizers": [], "classifier": []}
    result["meta"]["repeat"] = args.repeat

    def save():
        if args.json:
            with open(args.json, "w") as f:
                json.dump(result, f, indent=1)

    for name in args.datasets:
        fetch(name, args.cache)
        for config in args.configs if not args.no_vectorizers else ():
            if name not in ONLY.get(config, (name,)):
                continue
            job = {"name": name, "config": config, "cache": args.cache}
            figures, info = run_case(job, args.repeat, ("fit_transform_s", "transform_s", "peak_mb"))
            cls_name, params = CONFIGS[config]
            row = {"dataset": name, "config": config, "estimator": cls_name,
                   "params": {k: str(v) for k, v in params.items()},
                   "identical_output": True, "figures": figures}
            row.update({k: info[k] for k in
                        ("native", "docs", "held_out_docs", "chars", "features", "stored_values")})
            result["vectorizers"].append(row)
            save()

            def med(v, k):
                return figures[v][k]["median"] if k in figures[v] else float("nan")

            print(f"{name:13s} {config:20s} {row['docs']:7d} docs | fit "
                  + " / ".join(f"{med(v, 'fit_transform_s'):8.3f}" for v in VARIANTS)
                  + f" s  x{med('sklearn', 'fit_transform_s') / med('vectorizerkit-1', 'fit_transform_s'):.1f}"
                  + f" x{med('sklearn', 'fit_transform_s') / med('vectorizerkit', 'fit_transform_s'):.1f} | transform "
                  + " / ".join(f"{med(v, 'transform_s'):7.3f}" for v in VARIANTS)
                  + f" s  x{med('sklearn', 'transform_s') / med('vectorizerkit-1', 'transform_s'):.1f}"
                  + f" x{med('sklearn', 'transform_s') / med('vectorizerkit', 'transform_s'):.1f} | peak "
                  + " / ".join(f"{med(v, 'peak_mb'):5.0f}" for v in VARIANTS)
                  + " MB | identical", flush=True)

    if not args.no_classifier:
        fetch("ag_news", args.cache)
        for classifier in ("LinearSVC", "LogisticRegression"):
            job = {"name": "ag_news", "config": "tfidf-bigram", "classifier": classifier,
                   "cache": args.cache}
            steps = ("vectorize_train_s", "train_classifier_s", "vectorize_test_s", "predict_s", "total_s")
            figures, info = run_case(job, args.repeat, steps)
            result["classifier"].append({"dataset": "ag_news", "config": "tfidf-bigram",
                                         "classifier": classifier, "accuracy": info["accuracy"],
                                         "identical_model_and_predictions": True, "figures": figures})
            save()
            for v in VARIANTS:
                print(f"ag_news tfidf-bigram + {classifier:18s} {v:16s} "
                      + "  ".join(f"{k[:-2]} {figures[v][k]['median']:.2f}" for k in steps)
                      + f"  accuracy {info['accuracy']:.4f}", flush=True)
    save()
    print(json.dumps(result["meta"]))


if __name__ == "__main__":
    main()
