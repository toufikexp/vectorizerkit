"""scikit-learn's own vectorizer test suite, run against vectorizerkit.

sklearn/feature_extraction/tests/test_text.py ships with scikit-learn; it is
run in a subprocess with vectorizerkit's classes substituted for
scikit-learn's (see sklearn_suite_plugin.py), single-threaded and with the
parallel path forced on. Every test must pass.
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest
import sklearn

HERE = pathlib.Path(__file__).parent
SUITE = pathlib.Path(sklearn.__file__).parent / "feature_extraction" / "tests" / "test_text.py"


@pytest.mark.skipif(not SUITE.exists(), reason="scikit-learn installed without its tests")
@pytest.mark.parametrize("threads", ["1", "4"])
def test_sklearn_text_suite(threads, tmp_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(HERE), env.get("PYTHONPATH", "")])
    env["VECTORIZERKIT_NUM_THREADS"] = threads
    env["VECTORIZERKIT_PARALLEL_MIN_BYTES"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "sklearn_suite_plugin",
         "-p", "no:cacheprovider", "--rootdir", str(tmp_path), str(SUITE)],
        cwd=tmp_path, env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    tail = "\n".join(proc.stdout.splitlines()[-30:])
    assert proc.returncode == 0, tail
    assert " passed" in tail and "failed" not in tail, tail
