"""Deterministic test corpora for the parity suite."""

from __future__ import annotations

import importlib
import inspect
import random
import string

# Characters chosen because \w classification, lowercasing or UTF-8 width is
# easy to get wrong: combining marks, non-ASCII digits and numerics, titlecase
# letters, final sigma, Turkish dotted I, sharp s, CJK, RTL scripts, emoji with
# ZWJ, joiners, NBSP and other separators, underscore.
TRICKY = (
    "é e\u0301 ñ ü Å ß ẞ İ ı Σ σ ς ǅ ǆ ﬁ ﬀ "
    "² ³ ½ Ⅻ ⅻ ٣ ४ ௭ ① ⑩ 𝟙 "
    "中文 日本語 한국어 العربية עברית हिन्दी ไทย Ελληνικά Кириллица "
    "😀 👩‍💻 🇩🇿 \u200d \u200c \u00a0 \u2009 \u3000 \t \n \r \x0b \x0c "
    "_ __ a_b _x x_ 1_2 caf\u00e9 CAF\u00c9 na\u00efve \u212a \u2126 "
)

_SCRIPT_RANGES = [
    (0x0020, 0x007E),  # ASCII
    (0x00A0, 0x024F),  # Latin-1 + extended
    (0x0300, 0x036F),  # combining diacritics
    (0x0370, 0x03FF),  # Greek
    (0x0400, 0x04FF),  # Cyrillic
    (0x0590, 0x06FF),  # Hebrew, Arabic
    (0x0900, 0x097F),  # Devanagari
    (0x2000, 0x206F),  # general punctuation
    (0x2150, 0x218F),  # number forms
    (0x2460, 0x24FF),  # enclosed alphanumerics
    (0x3000, 0x30FF),  # CJK punctuation, kana
    (0x4E00, 0x4E80),  # CJK ideographs
    (0xFB00, 0xFB4F),  # ligatures
    (0x1D400, 0x1D7FF),  # math alphanumerics
    (0x1F300, 0x1F6FF),  # emoji
]


def _word_list(rng: random.Random, n: int) -> list[str]:
    words = set()
    while len(words) < n:
        k = rng.randint(1, 9)
        words.add("".join(rng.choice(string.ascii_lowercase) for _ in range(k)))
    return sorted(words)


def synthetic(n_docs=400, doc_len=60, vocab=3000, seed=0) -> list[str]:
    """Zipf-distributed ASCII words with some capitals and punctuation."""
    rng = random.Random(seed)
    words = _word_list(rng, vocab)
    weights = [1.0 / (r + 1) for r in range(len(words))]
    punct = [" ", " ", " ", " ", ", ", ". ", "! ", "-", "'", " (", ") "]
    docs = []
    for _ in range(n_docs):
        toks = rng.choices(words, weights, k=rng.randint(0, doc_len))
        out = []
        for t in toks:
            r = rng.random()
            if r < 0.1:
                t = t.capitalize()
            elif r < 0.12:
                t = t.upper()
            out.append(t)
            out.append(rng.choice(punct))
        docs.append("".join(out))
    return docs


def unicode_docs(n_docs=300, seed=1) -> list[str]:
    """Mixed-script documents, including random code points from many blocks."""
    rng = random.Random(seed)
    tricky = TRICKY.split(" ")
    docs = [TRICKY, TRICKY.upper(), TRICKY.lower()]
    for _ in range(n_docs):
        parts = []
        for _ in range(rng.randint(0, 25)):
            r = rng.random()
            if r < 0.4:
                parts.append(rng.choice(tricky))
            elif r < 0.8:
                lo, hi = rng.choice(_SCRIPT_RANGES)
                parts.append("".join(chr(rng.randint(lo, hi)) for _ in range(rng.randint(1, 6))))
            else:
                parts.append(rng.choice(["the", "and", "of", "x", "zz", "über", "Straße"]))
            parts.append(rng.choice([" ", "", "  ", "\t", "-", "\u00a0", "."]))
        docs.append("".join(parts))
    return docs


def edge_docs() -> list[str]:
    return [
        "",
        " ",
        "\n\t  ",
        "a",
        "a b c d",
        "!!! ??? ...",
        "ab",
        "ab ab ab ab",
        "AB Ab aB ab",
        "x" * 1000,
        " ".join(["word"] * 500),
        "__",
        "_",
        "12 345 6",
    ]


def realish(max_docs=1500) -> list[str]:
    """Docstrings of standard-library objects: real English with code mixed in."""
    mods = [
        "collections", "itertools", "functools", "os", "re", "json", "pathlib",
        "argparse", "logging", "datetime", "decimal", "fractions", "statistics",
        "string", "textwrap", "unittest", "typing", "asyncio", "email", "http.client",
        "urllib.parse", "csv", "sqlite3", "random", "heapq", "bisect", "inspect",
    ]
    seen = set()
    docs = []
    for name in mods:
        mod = importlib.import_module(name)
        for _, obj in sorted(vars(mod).items()):
            doc = inspect.getdoc(obj)
            if doc and doc not in seen:
                seen.add(doc)
                docs.append(doc)
    return docs[:max_docs]


def fuzz_codepoints(n_docs=200, seed=2) -> list[str]:
    """Random code points from the whole range (no surrogates), plus spaces."""
    rng = random.Random(seed)
    docs = []
    for _ in range(n_docs):
        chars = []
        for _ in range(rng.randint(0, 80)):
            if rng.random() < 0.25:
                chars.append(" ")
                continue
            while True:
                cp = rng.randint(0, 0x10FFFF)
                if not 0xD800 <= cp <= 0xDFFF:
                    break
            chars.append(chr(cp))
        docs.append("".join(chars))
    return docs


CORPORA = {
    "synthetic": synthetic,
    "unicode": unicode_docs,
    "realish": realish,
    "fuzz": fuzz_codepoints,
    "edge": lambda: edge_docs() + synthetic(50, seed=9),
}
