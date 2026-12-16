"""Test harness: translate a do-file snippet and exec the result in tmp_path."""

from __future__ import annotations

import contextlib
import io
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from doport import translate_text  # noqa: E402


def exec_do(tmp_path, src, dataframes=None, csvs=None, env=None):
    """Write data files, translate `src`, exec it with cwd=tmp_path.

    Returns (namespace, stdout, TranslationResult).
    """
    for name, frame in (dataframes or {}).items():
        frame.to_stata(tmp_path / name, write_index=False)
    for name, frame in (csvs or {}).items():
        frame.to_csv(tmp_path / name, index=False)
    result = translate_text(src, source_name="test.do", source_dir=str(tmp_path))
    namespace: dict = {}
    old_cwd = os.getcwd()
    old_env = {k: os.environ.get(k) for k in (env or {})}
    # default: force the LSDV fallback so SE assertions are deterministic
    # whether or not pyfixest happens to be installed
    os.environ.setdefault("DOPORT_NO_PYFIXEST", "1")
    for k, v in (env or {}).items():
        os.environ[k] = v
    out = io.StringIO()
    try:
        os.chdir(tmp_path)
        with contextlib.redirect_stdout(out):
            exec(compile(result.code, "translated.py", "exec"), namespace)
    finally:
        os.chdir(old_cwd)
        os.environ.pop("DOPORT_NO_PYFIXEST", None)
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return namespace, out.getvalue(), result


@pytest.fixture
def run(tmp_path):
    def _run(src, dataframes=None, csvs=None, env=None):
        return exec_do(tmp_path, src, dataframes=dataframes, csvs=csvs, env=env)

    return _run


def sample_df():
    import numpy as np

    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8],
            "g": [1, 1, 1, 2, 2, 2, 1, 2],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan, 8.0],
            "y": [3.1, 4.9, 7.2, 8.8, 11.1, 12.9, 14.0, 16.2],
            "s": ["aa", "bb", "aa", "cc", "bb", "aa", "cc", "bb"],
        }
    )
