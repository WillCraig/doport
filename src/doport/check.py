"""`doport check`: run translations and diff numbers against Stata logs.

Scoring method (also documented in README):

* Numbers are extracted from log *output* lines only (lines that do not
  start with the Stata ``.`` prompt or ``>`` continuation), after stripping
  SMCL tags. Header/footer lines (``opened on:``, ``closed on:``, ...) and
  ``r(nnn);`` return codes are skipped. Numbers with thousands separators
  (``1,234``) are parsed as one number.
* Numbers are extracted from everything the translated script prints.
* A Stata number is *matched* if an unused Python number agrees with it
  at the precision both sides printed: the tolerance is half a unit in
  the last printed digit of each side (their rounding errors) plus one
  unit in the coarser side's last digit. A translation that differs
  only beyond the printed digits therefore matches, while one that is
  wrong inside the printed digits does not -- the flat tolerance cannot
  launder it. (Callers that pass bare floats with no printed form fall
  back to ``abs_tol + rel_tol * |stata|``, defaults abs 1.5e-3, rel
  1e-3.) Matching is greedy in log order, choosing the closest
  available Python number.
* Score = matched / total Stata numbers, with a breakdown of how the
  matches were made (exact / printed-precision / flat-tolerance).
  Unmatched Stata numbers are reported with their log line.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .translator import translate_file

_NUM_RE = re.compile(
    r"-?(?:\d{1,3}(?:,\d{3})+(?:\.\d*)?|\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?"
)
_SKIP_LINE_RE = re.compile(
    r"(opened on|closed on|opened by|name:|log:|type:|input:|output:)", re.IGNORECASE
)
_RC_RE = re.compile(r"r\(\d+\)")


@dataclass
class NumberHit:
    value: float
    line_no: int
    line: str
    raw: str = ""  # the number as printed, for printed-precision matching


def printed_ulp(raw: str) -> float | None:
    """Place value of the last printed digit of ``raw`` (``1.2340`` -> 1e-4).

    Returns ``None`` when no printed form is known. Scientific notation
    shifts the place value by its exponent (``1.23e+05`` -> 1000).
    """
    if not raw:
        return None
    s = raw.replace(",", "").strip().lstrip("+-")
    exp = 0
    if "e" in s or "E" in s:
        s, _, e = s.replace("E", "e").partition("e")
        try:
            exp = int(e)
        except ValueError:
            return None
    if "." in s:
        decimals = len(s.split(".", 1)[1])
        return 10.0 ** (exp - decimals)
    if s.isdigit():
        return 10.0**exp
    return None


@dataclass
class PairResult:
    do_file: str
    log_file: str
    matched: int = 0
    total: int = 0
    unmatched: list[NumberHit] = field(default_factory=list)
    unverified: int = 0
    error: str | None = None
    returncode: int | None = None
    # How the matches were made (sums to ``matched`` when matching ran).
    exact: int = 0
    printed: int = 0
    tolerance: int = 0

    @property
    def score(self) -> float:
        return self.matched / self.total if self.total else 1.0


@dataclass
class CheckReport:
    pairs: list[PairResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def matched(self) -> int:
        return sum(p.matched for p in self.pairs)

    @property
    def total(self) -> int:
        return sum(p.total for p in self.pairs)

    @property
    def unverified(self) -> int:
        return sum(p.unverified for p in self.pairs)

    @property
    def exact(self) -> int:
        return sum(p.exact for p in self.pairs)

    @property
    def printed(self) -> int:
        return sum(p.printed for p in self.pairs)

    @property
    def tolerance(self) -> int:
        return sum(p.tolerance for p in self.pairs)

    @property
    def score(self) -> float:
        return self.matched / self.total if self.total else 1.0

    def summary_lines(self) -> list[str]:
        lines = []
        for p in self.pairs:
            lines.append(
                f"{p.do_file} vs {p.log_file}: matched {p.matched}/{p.total} "
                f"({p.score:.1%}), unverified {p.unverified}"
            )
            if p.error:
                lines.append(f"  run error: {p.error}")
            for hit in p.unmatched:
                lines.append(
                    f"  UNMATCHED log line {hit.line_no}: {hit.value:.6g}  | {hit.line.strip()[:100]}"
                )
        lines.append(
            f"TOTAL: matched {self.matched}/{self.total} ({self.score:.1%}), "
            f"unverified lines: {self.unverified}"
        )
        lines.append(
            f"  breakdown: exact {self.exact}, printed-precision {self.printed}, "
            f"tolerance {self.tolerance}, mismatched {self.total - self.matched}"
        )
        for note in self.notes:
            lines.append(f"note: {note}")
        return lines

    def to_dict(self) -> dict:
        return {
            "matched": self.matched,
            "total": self.total,
            "score": self.score,
            "unverified": self.unverified,
            "exact": self.exact,
            "printed": self.printed,
            "tolerance": self.tolerance,
            "pairs": [
                {
                    "do_file": p.do_file,
                    "log_file": p.log_file,
                    "matched": p.matched,
                    "total": p.total,
                    "exact": p.exact,
                    "printed": p.printed,
                    "tolerance": p.tolerance,
                    "unverified": p.unverified,
                    "error": p.error,
                    "returncode": p.returncode,
                    "unmatched": [
                        {"value": h.value, "line_no": h.line_no, "line": h.line.strip()}
                        for h in p.unmatched
                    ],
                }
                for p in self.pairs
            ],
            "notes": self.notes,
        }


def strip_smcl(text: str) -> str:
    # Remove {tag ...} and </tag> style SMCL markup, keep the text content.
    # {tag:content} forms keep only the content after the first colon.
    text = re.sub(r"\{[A-Za-z][^}:]*:([^}]*)\}", r"\1", text)
    text = re.sub(r"</?[A-Za-z][^>\n]*>", " ", text)
    text = re.sub(r"\{[A-Za-z][^}\n]*\}", " ", text)
    return text


def extract_numbers(text: str, *, from_log: bool = True) -> list[NumberHit]:
    """Extract numbers with line context.

    With ``from_log=True`` (Stata .log/.smcl), command-echo lines and log
    header/footer lines are skipped. With ``False`` (program stdout) every
    number counts.
    """
    hits: list[NumberHit] = []
    clean = strip_smcl(text)
    for lineno, line in enumerate(clean.splitlines(), 1):
        if from_log:
            stripped = line.lstrip()
            if stripped.startswith(".") or stripped.startswith(">"):
                continue
            if _SKIP_LINE_RE.search(line):
                continue
        for m in _NUM_RE.finditer(line):
            raw = m.group(0)
            if from_log and _RC_RE.search(line[max(0, m.start() - 2) : m.end() + 2]):
                continue
            try:
                value = float(raw.replace(",", ""))
            except ValueError:
                continue
            hits.append(NumberHit(value, lineno, line, raw))
    return hits


def _pair_tolerance(hit: NumberHit, cand, abs_tol: float, rel_tol: float):
    """Tolerance for one log/Python pair, and how a match would count.

    When both printed forms are known, the tolerance is the two sides'
    rounding errors (half a last-digit unit each) plus one coarser-side
    last-digit unit. Otherwise it is the flat ``abs/rel`` tolerance.
    """
    log_ulp = printed_ulp(hit.raw)
    py_ulp = printed_ulp(cand.raw) if isinstance(cand, NumberHit) else None
    if log_ulp is not None and py_ulp is not None:
        return 0.5 * log_ulp + 0.5 * py_ulp + max(log_ulp, py_ulp), "printed"
    return abs_tol + rel_tol * abs(hit.value), "tolerance"


def match_numbers_detailed(log_hits: list[NumberHit], py_values: list, abs_tol=1.5e-3, rel_tol=1e-3):
    """Greedy closest-match with a per-match classification.

    ``py_values`` may hold floats or :class:`NumberHit` objects (the
    latter carry their printed form, enabling printed-precision
    matching). Returns ``(matched, unmatched_hits, counts)`` where
    ``counts`` maps ``exact``/``printed``/``tolerance`` to how many
    matches were made each way.
    """
    available = list(py_values)
    unmatched: list[NumberHit] = []
    counts = {"exact": 0, "printed": 0, "tolerance": 0}
    matched = 0
    for hit in log_hits:
        best_i = None
        best_d = None
        best_kind = None
        for i, cand in enumerate(available):
            v = cand.value if isinstance(cand, NumberHit) else cand
            d = abs(v - hit.value)
            tol, kind = _pair_tolerance(hit, cand, abs_tol, rel_tol)
            if d <= tol and (best_d is None or d < best_d):
                best_i, best_d, best_kind = i, d, kind
        if best_i is None:
            unmatched.append(hit)
        else:
            matched += 1
            counts["exact" if best_d == 0 else best_kind] += 1
            available.pop(best_i)
    return matched, unmatched, counts


def match_numbers(log_hits: list[NumberHit], py_values: list, abs_tol=1.5e-3, rel_tol=1e-3):
    """Greedy closest-match. Returns (matched, unmatched_hits)."""
    matched, unmatched, _ = match_numbers_detailed(log_hits, py_values, abs_tol, rel_tol)
    return matched, unmatched


def _run_translation(do_path: Path, workdir: Path, timeout: int):
    result = translate_file(do_path)
    with tempfile.TemporaryDirectory(prefix="doport-") as td:
        script = Path(td) / (do_path.stem + ".py")
        script.write_text(result.code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script)],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return result, proc.stdout, proc.stderr, proc.returncode, None
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return result, out, "", None, f"timeout after {timeout}s"


def check_package(
    package_dir,
    *,
    abs_tol: float = 1.5e-3,
    rel_tol: float = 1e-3,
    timeout: int = 600,
    aggregate: bool = False,
) -> CheckReport:
    root = Path(package_dir)
    report = CheckReport()
    if root.is_file() and root.suffix.lower() == ".do":
        do_files = [root]
        root_dir = root.parent
    elif root.is_dir():
        do_files = sorted(root.rglob("*.do")) + sorted(root.rglob("*.DO"))
        root_dir = root
    else:
        raise FileNotFoundError(f"check: {package_dir} is not a .do file or directory")

    log_files = sorted(root_dir.rglob("*.log")) + sorted(root_dir.rglob("*.smcl"))
    log_by_key = {(p.parent, p.stem.lower()): p for p in log_files}

    pairs: list[tuple[Path, Path]] = []
    used_logs: set[Path] = set()
    if not aggregate:
        for do in do_files:
            log = log_by_key.get((do.parent, do.stem.lower()))
            if log is not None:
                pairs.append((do, log))
                used_logs.add(log)

    if pairs and not aggregate:
        for do, log in pairs:
            result, stdout, stderr, rc, err = _run_translation(do, do.parent, timeout)
            log_text = log.read_text(encoding="utf-8", errors="replace")
            hits = extract_numbers(log_text, from_log=True)
            py_hits = extract_numbers(stdout, from_log=False)
            matched, unmatched, counts = match_numbers_detailed(hits, py_hits, abs_tol, rel_tol)
            pr = PairResult(
                do_file=str(do),
                log_file=str(log),
                matched=matched,
                total=len(hits),
                unmatched=unmatched,
                unverified=result.unverified_count,
                returncode=rc,
                exact=counts["exact"],
                printed=counts["printed"],
                tolerance=counts["tolerance"],
            )
            if err:
                pr.error = err
            elif rc not in (0, None):
                tail = "\n".join((stderr or "").strip().splitlines()[-5:])
                pr.error = f"exit code {rc}: {tail}"
            report.pairs.append(pr)
        paired_dos = {d for d, _ in pairs}
        for do in do_files:
            if do not in paired_dos:
                report.notes.append(f"no same-stem log for {do}; skipped (use --aggregate to run all .do files)")
        return report

    # Aggregate mode: run every .do file, compare the union of printed
    # numbers against the union of all log numbers.
    report.notes.append("aggregate mode: all .do files run; numbers compared against all logs combined")
    all_hits: list[NumberHit] = []
    for log in log_files:
        all_hits.extend(extract_numbers(log.read_text(encoding="utf-8", errors="replace"), from_log=True))
    all_py: list[NumberHit] = []
    total_unverified = 0
    errors = []
    for do in do_files:
        result, stdout, stderr, rc, err = _run_translation(do, do.parent, timeout)
        total_unverified += result.unverified_count
        all_py.extend(extract_numbers(stdout, from_log=False))
        if err:
            errors.append(f"{do}: {err}")
        elif rc not in (0, None):
            errors.append(f"{do}: exit code {rc}")
    matched, unmatched, counts = match_numbers_detailed(all_hits, all_py, abs_tol, rel_tol)
    pr = PairResult(
        do_file="(aggregate: all .do files)",
        log_file="(aggregate: all logs)",
        matched=matched,
        total=len(all_hits),
        unmatched=unmatched,
        unverified=total_unverified,
        exact=counts["exact"],
        printed=counts["printed"],
        tolerance=counts["tolerance"],
    )
    if errors:
        pr.error = "; ".join(errors)
    report.pairs.append(pr)
    return report
