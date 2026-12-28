"""Verified-corpus tests: expected numbers come from published Stata output.

Each tests/verified/*.yaml fixture cites its source (see tests/verified/SOURCES.md),
downloads its dataset on demand, translates the Stata snippet, and checks that every
expected coefficient/SE/statistic is reproduced within the fixture tolerance.

Fixtures with `status: pending` (commands not yet translated) are strict xfails: they
pass CI today (as expected failures) and will fail loudly when the command is
implemented, forcing the fixture status + README checklist to be updated in that PR.
"""

import contextlib
import io
import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml

from doport.check import NumberHit, extract_numbers, match_numbers
from doport.translator import translate_text

VERIFIED_DIR = Path(__file__).parent / "verified"
USER_AGENT = {"User-Agent": "doport-verified-tests/0.1"}


def _load_fixtures():
    fixtures = []
    for path in sorted(VERIFIED_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as fh:
            fixtures.append(yaml.safe_load(fh))
    return fixtures


def _download(url: str, dest: Path) -> Path:
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers=USER_AGENT)
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310 - fixed cited URLs
                dest.write_bytes(resp.read())
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            pytest.skip(f"verified fixture dataset unavailable (download failed for {url}): {exc}")
    return dest


@pytest.fixture(scope="session")
def download_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("verified-data")


def _prepare_data(fixture, download_dir: Path, workdir: Path) -> None:
    import pandas as pd

    spec = fixture["data"]
    src = _download(spec["url"], download_dir / spec["filename"])
    if spec.get("convert_tab_to_dta"):
        # Mirror scripts/download_fixtures.py NJABRM conversion exactly.
        df = pd.read_csv(src, sep="\t", na_values=["."])
        for col in df.columns:
            converted = pd.to_numeric(df[col], errors="coerce")
            if converted.notna().sum() >= df[col].notna().sum() * 0.99:
                df[col] = converted
        out_name = Path(spec["filename"]).with_suffix(".dta").name
        df.to_stata(workdir / out_name, write_index=False)
    else:
        (workdir / spec["filename"]).write_bytes(src.read_bytes())
    for extra in fixture.get("extra_data") or []:
        esrc = _download(extra["url"], download_dir / extra["filename"])
        (workdir / extra["filename"]).write_bytes(esrc.read_bytes())


def _run_fixture(fixture, download_dir: Path, tmp_path: Path):
    if fixture.get("requires") == "pyfixest":
        pytest.importorskip("pyfixest")
    _prepare_data(fixture, download_dir, tmp_path)
    result = translate_text(fixture["stata"], source_name="verified.do", source_dir=str(tmp_path))
    namespace: dict = {}
    old_cwd = os.getcwd()
    old_no_pf = os.environ.pop("DOPORT_NO_PYFIXEST", None)
    out = io.StringIO()
    try:
        os.chdir(tmp_path)
        with contextlib.redirect_stdout(out):
            exec(compile(result.code, "verified.py", "exec"), namespace)
    finally:
        os.chdir(old_cwd)
        if old_no_pf is not None:
            os.environ["DOPORT_NO_PYFIXEST"] = old_no_pf
    return out.getvalue(), result


def _assert_expected(fixture, stdout: str) -> None:
    tol = fixture.get("tol") or {}
    abs_tol = float(tol.get("abs", 1e-4))
    rel_tol = float(tol.get("rel", 1e-3))
    hits = [
        NumberHit(value=h.value, line_no=h.line_no, line=h.line)
        for h in extract_numbers(stdout, from_log=False)
    ]
    expected = fixture["expected"]
    log_hits = [
        NumberHit(value=float(e["value"]), line_no=0, line=str(e["label"])) for e in expected
    ]
    matched, unmatched = match_numbers(log_hits, [h.value for h in hits], abs_tol, rel_tol)
    assert not unmatched, (
        f"{fixture['name']}: {len(unmatched)}/{len(expected)} expected numbers not reproduced "
        f"within abs={abs_tol} rel={rel_tol}: "
        + ", ".join(f"{u.line}={u.value}" for u in unmatched[:10])
    )


@pytest.mark.parametrize(
    "fixture",
    _load_fixtures(),
    ids=[f["name"] for f in _load_fixtures()],
)
def test_verified_fixture(fixture, download_dir, tmp_path):
    if fixture.get("status") == "pending":
        pytest.xfail(
            reason=f"{fixture['name']}: command not yet translated; ground truth recorded "
            "in SOURCES.md — flip status to active when implemented"
        )
    stdout, result = _run_fixture(fixture, download_dir, tmp_path)
    assert result.unverified_count == 0, (
        f"{fixture['name']}: {result.unverified_count} unverified statement(s)"
    )
    _assert_expected(fixture, stdout)


def test_download_unavailable_skips(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise urllib.error.HTTPError("https://example.invalid/data", 403, "Forbidden", None, None)

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(pytest.skip.Exception) as exc:
        _download("https://example.invalid/data", tmp_path / "data.bin")
    assert "https://example.invalid/data" in str(exc.value)
    assert "403" in str(exc.value)
