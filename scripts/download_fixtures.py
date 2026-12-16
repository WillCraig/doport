#!/usr/bin/env python3
"""Download the two Dataverse replication packages, prepare them to run,
translate + execute them with doport, and score the numbers.

Packages (see README "Validation"):
  * doi:10.7910/DVN/OEGXOW -- ships .tex tables (no .log): score = numbers
    in doport-generated .tex files vs the shipped .tex files.
  * doi:10.7910/DVN/NJABRM -- ships codebook.log (a `summ *`/`codebook`
    log, not a log of the replication do-files): report (a) the aggregate
    `doport check` score against codebook.log, and (b) a summarize-block
    score: doport's `use` + bare `summarize` output vs the `summ *` table
    at the top of codebook.log.

Nothing is committed: everything lands in --workdir (default
/tmp/doport-fixtures). Requires network. Run: python scripts/download_fixtures.py
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from doport.check import check_package, extract_numbers, match_numbers  # noqa: E402
from doport.translator import translate_file  # noqa: E402

DOI_OEGXOW = "doi:10.7910/DVN/OEGXOW"
DOI_NJABRM = "doi:10.7910/DVN/NJABRM"


def api_files(doi: str):
    url = (
        "https://dataverse.harvard.edu/api/datasets/:persistentId/?persistentId="
        + urllib.parse.quote(doi, safe="")
    )
    req = urllib.request.Request(url, headers={"User-Agent": "doport-fixtures/0.1"})
    with urllib.request.urlopen(req, timeout=60) as fh:
        data = json.load(fh)
    return data["data"]["latestVersion"]["files"]


def download(file_id: int, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://dataverse.harvard.edu/api/access/datafile/{file_id}"
    req = urllib.request.Request(url, headers={"User-Agent": "doport-fixtures/0.1"})
    with urllib.request.urlopen(req, timeout=300) as fh, open(dest, "wb") as out:
        shutil.copyfileobj(fh, out)
    return dest


def find_file(files, suffix: str):
    for f in files:
        if f["dataFile"]["filename"].lower().endswith(suffix):
            return f
    raise LookupError(suffix)


def run_translated(do_path: Path, cwd: Path, timeout: int = 900):
    result = translate_file(do_path)
    script = cwd / (do_path.stem.replace(" ", "_") + ".doport.py")
    script.write_text(result.code, encoding="utf-8")
    env = dict(os.environ)
    try:
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        return result, proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return result, out, f"timeout after {timeout}s", None


def _tex_numbers(text: str):
    """Statistical numbers only: drop the tabular preamble and LaTeX
    formatting counts (\\multicolumn{4}, \\cmidrule{2-5}, \\tabnotes{13},
    and the (1)..(12) column-number header row)."""
    import re

    start = text.find(r"\begin{tabular}")
    if start >= 0:
        text = text[start:]
    text = re.sub(r"\\multicolumn\{\d+\}", r"\\multicolumn{}", text)
    text = re.sub(r"\\cmidrule(?:\([^)]*\))?\{[^}]*\}", r"\\cmidrule{}", text)
    text = re.sub(r"\\tabnotes\{\d+\}", r"\\tabnotes{}", text)
    text = re.sub(r"\{\(\d+\)\}", "{}", text)
    return [h.value for h in extract_numbers(text, from_log=False)]


def score_tex_dirs(shipped_dir: Path, generated_dir: Path):
    per_file = {}
    total_m = total_t = 0
    for shipped in sorted(shipped_dir.glob("*.tex")):
        gen = generated_dir / shipped.name
        shipped_vals = _tex_numbers(shipped.read_text(encoding="utf-8", errors="replace"))

        class _H:
            pass

        hits = []
        for v in shipped_vals:
            h = _H()
            h.value = v
            h.line_no = 0
            h.line = ""
            hits.append(h)
        if gen.is_file():
            py_vals = _tex_numbers(gen.read_text(encoding="utf-8", errors="replace"))
            m, unmatched = match_numbers(hits, py_vals)
            per_file[shipped.name] = {
                "matched": m,
                "total": len(hits),
                "unmatched_values": [h.value for h in unmatched][:20],
            }
        else:
            per_file[shipped.name] = {"matched": 0, "total": len(hits), "missing_generated": True}
        total_m += per_file[shipped.name]["matched"]
        total_t += per_file[shipped.name]["total"]
    return {"matched": total_m, "total": total_t, "per_file": per_file}


def prepare_njabrm(work: Path):
    import pandas as pd

    files = api_files(DOI_NJABRM)
    prep = work / "njabrm"
    prep.mkdir(parents=True, exist_ok=True)
    (prep / "_summarize_check.do").unlink(missing_ok=True)
    legacy_raw = prep / "raw"
    if legacy_raw.is_dir():
        shutil.rmtree(legacy_raw)
    # data: Dataverse .tab -> .dta (the do-files expect the .dta)
    tab_file = find_file(files, ".tab")
    tab_path = download(tab_file["dataFile"]["id"], work / "njabrm-raw" / tab_file["dataFile"]["filename"])
    dta_path = prep / "breaks_paper_replication_data.dta"
    if not dta_path.exists():
        df = pd.read_csv(tab_path, sep="\t", na_values=["."])
        for c in df.columns:
            converted = pd.to_numeric(df[c], errors="coerce")
            if converted.notna().sum() >= df[c].notna().sum() * 0.99:
                df[c] = converted
        df.to_stata(dta_path, write_index=False)
    # codebook.log + xlsx
    log_file = find_file(files, ".log")
    log_path = download(log_file["dataFile"]["id"], prep / "codebook.log")
    for f in files:
        if f["dataFile"]["filename"].lower().endswith(".xlsx"):
            download(f["dataFile"]["id"], prep / f["dataFile"]["filename"])
    # do-files with the filepath global pointed at the prep dir
    for f in files:
        name = f["dataFile"]["filename"]
        if name.lower().endswith(".do"):
            src = download(f["dataFile"]["id"], work / "njabrm-raw" / name)
            text = src.read_text(encoding="utf-8", errors="replace")
            text = text.replace('global filepath ""', f'global filepath "{prep}"')
            (prep / name).write_text(text, encoding="utf-8")
    return prep, log_path


def prepare_oegxow(work: Path):
    files = api_files(DOI_OEGXOW)
    zip_file = files[0]
    zip_path = download(zip_file["dataFile"]["id"], work / "oegxow" / "replication_package.zip")
    root = work / "oegxow"
    pkg = root / "replication_package"
    if not pkg.exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(root)
    shipped_backup = root / "shipped_tex"
    shipped_dir = pkg / "results" / "individual_exhibits"
    shipped_backup.mkdir(parents=True, exist_ok=True)
    # Back up shipped tables, then REMOVE them from the working copy so a
    # crashed run can never masquerade as generated output.
    for tex in list(shipped_dir.glob("*.tex")):
        dest = shipped_backup / tex.name
        if not dest.exists():
            shutil.copy(tex, dest)
    for tex in shipped_dir.glob("*.tex"):
        tex.unlink()
    # point the master do-file at this copy
    run_all = pkg / "code" / "run_all_exhibits.do"
    text = run_all.read_text(encoding="utf-8", errors="replace")
    if '"UPDATE"' in text:
        text = text.replace('global system_prefix "UPDATE"', f'global system_prefix "{root}"')
        run_all.write_text(text, encoding="utf-8")
    return root, pkg, shipped_backup


def njabrm_summarize_score(prep: Path, log_path: Path):
    # numbers from the first `summ *` table in codebook.log: lines of the
    # form `var | obs mean sd min max` after the `. summ *` prompt.
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    block = []
    in_block = False
    for ln in lines:
        if ln.lstrip().startswith(". summ"):
            in_block = True
            continue
        if in_block:
            if ln.lstrip().startswith("."):
                break
            block.append(ln)
            if "closed on" in ln:
                break
    hits = extract_numbers("\n".join(block), from_log=False)
    do_src = prep / "_summarize_check.do"
    do_src.write_text('use "breaks_paper_replication_data.dta", clear\nsummarize\n', encoding="utf-8")
    try:
        _, stdout, stderr, rc = run_translated(do_src, prep, timeout=300)
    finally:
        do_src.unlink(missing_ok=True)
    py_vals = [h.value for h in extract_numbers(stdout, from_log=False)]
    m, unmatched = match_numbers(hits, py_vals)
    return {
        "matched": m,
        "total": len(hits),
        "unmatched_values": [h.value for h in unmatched][:30],
        "returncode": rc,
        "stderr_tail": stderr.strip().splitlines()[-3:] if rc else [],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default="/tmp/doport-fixtures")
    args = ap.parse_args()
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)
    summary = {}

    # ---- NJABRM ----------------------------------------------------------
    prep, log_path = prepare_njabrm(work)
    nj = {}
    for do_name in sorted(p.name for p in prep.glob("*.do")):
        result, stdout, stderr, rc = run_translated(prep / do_name, prep)
        nj[do_name] = {
            "supported": result.supported,
            "unverified": result.unverified_count,
            "unverified_lines": [ln for ln, _ in result.unverified],
            "returncode": rc,
            "stderr_tail": stderr.strip().splitlines()[-5:] if rc else [],
        }
        print(f"NJABRM {do_name}: supported={result.supported} unverified={result.unverified_count} rc={rc}")
    agg = check_package(prep, aggregate=True)
    nj["aggregate_check_vs_codebook_log"] = {
        "matched": agg.matched,
        "total": agg.total,
        "unverified": agg.unverified,
        "notes": agg.notes,
    }
    print(f"NJABRM aggregate vs codebook.log: matched {agg.matched}/{agg.total}, unverified {agg.unverified}")
    nj["summarize_block"] = njabrm_summarize_score(prep, log_path)
    sb = nj["summarize_block"]
    print(f"NJABRM summarize block: matched {sb['matched']}/{sb['total']}")
    summary["NJABRM"] = nj

    # ---- OEGXOW ----------------------------------------------------------
    root, pkg, shipped_backup = prepare_oegxow(work)
    run_all = pkg / "code" / "run_all_exhibits.do"
    result, stdout, stderr, rc = run_translated(run_all, root)
    oe = {
        "supported": result.supported,
        "unverified": result.unverified_count,
        "unverified_lines": [ln for ln, _ in result.unverified],
        "returncode": rc,
        "stderr_tail": stderr.strip().splitlines()[-5:] if rc else [],
    }
    print(f"OEGXOW run_all: supported={result.supported} unverified={result.unverified_count} rc={rc}")
    oe["tex_score"] = score_tex_dirs(shipped_backup, pkg / "results" / "individual_exhibits")
    ts = oe["tex_score"]
    print(f"OEGXOW tex tables: matched {ts['matched']}/{ts['total']}")
    for name, pf in ts["per_file"].items():
        print(f"  {name}: {pf['matched']}/{pf['total']}" + (" (no generated file)" if pf.get("missing_generated") else ""))
    summary["OEGXOW"] = oe

    out = work / "summary.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
