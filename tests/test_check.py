import shutil
from pathlib import Path

from doport.check import check_package, extract_numbers, match_numbers
from doport.cli import main

FIXTURE = Path(__file__).parent / "fixtures" / "example"


def test_extract_numbers_log_rules():
    log = (
        "opened on:  1 Jan 2026, 00:00:00\n"
        ". reg y x\n"
        "x 1.2340 0.1000\n"
        "        1,234\n"
        "r(111);\n"
        "closed on:  1 Jan 2026\n"
    )
    hits = extract_numbers(log, from_log=True)
    vals = [h.value for h in hits]
    assert vals == [1.234, 0.1, 1234.0]


def test_extract_numbers_smcl():
    smcl = "{txt}. reg y x\n{res}x {bf:1.5000} se 0.2500\n"
    vals = [h.value for h in extract_numbers(smcl, from_log=True)]
    assert vals == [1.5, 0.25]


def test_match_numbers_tolerance():
    from doport.check import NumberHit

    hits = [NumberHit(1.0, 1, "a"), NumberHit(100.0, 2, "b"), NumberHit(3.0, 3, "c")]
    matched, unmatched = match_numbers(hits, [1.0005, 100.05, 9.9])
    assert matched == 2
    assert [h.value for h in unmatched] == [3.0]


def test_check_fixture_end_to_end():
    report = check_package(FIXTURE)
    assert len(report.pairs) == 1
    pair = report.pairs[0]
    assert pair.unverified == 0
    assert pair.total > 20
    # the log was written from the same statsmodels numbers the translator
    # recomputes, so nearly everything must match; the only tolerated
    # misses are % -format columns in the tabulate table etc.
    assert pair.matched >= pair.total - 4, report.summary_lines()
    assert pair.error is None


def test_check_reports_unmatched_number(tmp_path):
    pkg = tmp_path / "pkg"
    shutil.copytree(FIXTURE, pkg)
    log = pkg / "example.log"
    log.write_text(log.read_text().replace("73.4813", "55.5555"))
    report = check_package(pkg)
    pair = report.pairs[0]
    assert pair.matched < pair.total
    assert any(abs(h.value - 55.5555) < 1e-9 for h in pair.unmatched)
    assert "55.5555" in "\n".join(report.summary_lines())


def test_cli_translate_and_check(tmp_path, capsys):
    pkg = tmp_path / "pkg"
    shutil.copytree(FIXTURE, pkg)
    rc = main(["translate", str(pkg / "example.do"), "-o", str(tmp_path / "example.py")])
    assert rc == 0
    assert (tmp_path / "example.py").is_file()
    rc = main(["check", str(pkg)])
    out = capsys.readouterr().out
    assert "matched" in out
    assert rc in (0, 1)  # 1 only if a couple of log numbers are unmatched


def test_cli_translate_strict(tmp_path):
    bad = tmp_path / "bad.do"
    bad.write_text("graph twoway scatter y x\n")
    rc = main(["translate", str(bad), "--strict"])
    assert rc == 1
    assert bad.with_suffix(".py").is_file()
