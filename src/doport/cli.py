"""doport CLI: `doport translate <file.do>` and `doport check <package_dir>`."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .check import check_package
from .translator import translate_file


def _load_llm_hook(spec: str):
    """Load a user-supplied `module:callable` translation hook.

    The hook is called with the original Stata text of each unsupported
    statement and must return Python code (str) or None. It is off unless
    --llm-hook / DOPORT_LLM_HOOK is given; doport ships no keys and makes
    no network calls itself.
    """
    if ":" not in spec:
        raise SystemExit(f"doport: --llm-hook must be module:callable, got {spec!r}")
    mod_name, func_name = spec.split(":", 1)
    module = importlib.import_module(mod_name)
    hook = getattr(module, func_name, None)
    if not callable(hook):
        raise SystemExit(f"doport: {spec!r} is not callable")
    return hook


def _cmd_translate(args) -> int:
    src = Path(args.file)
    if not src.is_file():
        print(f"doport: no such file: {src}", file=sys.stderr)
        return 2
    hook = _load_llm_hook(args.llm_hook) if args.llm_hook else None
    result = translate_file(src, llm_hook=hook)
    out = Path(args.output) if args.output else src.with_suffix(".py")
    out.write_text(result.code, encoding="utf-8")
    print(
        f"wrote {out}: {result.supported} supported statement(s), "
        f"{result.unverified_count} unverified",
        file=sys.stderr,
    )
    for lineno, text in result.unverified:
        first = text.strip().splitlines()[0] if text.strip() else ""
        print(f"  UNVERIFIED line {lineno}: {first}", file=sys.stderr)
    if args.strict and result.unverified_count:
        return 1
    return 0


def _cmd_check(args) -> int:
    report = check_package(
        args.package_dir,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
        timeout=args.timeout,
        aggregate=args.aggregate,
    )
    for line in report.summary_lines():
        print(line)
    if args.json:
        payload = report.to_dict()
        if args.json == "-":
            print(json.dumps(payload, indent=2))
        else:
            Path(args.json).write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"wrote {args.json}", file=sys.stderr)
    if report.total == 0:
        print("doport check: no log numbers found (nothing to score)", file=sys.stderr)
        return 2
    return 0 if (report.matched == report.total and report.unverified == 0) else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="doport",
        description=(
            "Translate Stata do-files to Python (pandas/statsmodels/pyfixest) "
            "and verify the results against Stata logs."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("translate", help="translate a .do file to a runnable .py script")
    t.add_argument("file", help="path to the .do file")
    t.add_argument("-o", "--output", default=None, help="output .py path (default: <file>.py next to the .do)")
    t.add_argument("--llm-hook", default=None, help="module:callable hook for unsupported statements (off by default)")
    t.add_argument("--strict", action="store_true", help="exit 1 if any statement is unverified")
    t.set_defaults(func=_cmd_translate)

    c = sub.add_parser("check", help="run translations in a package dir and diff numbers against .log/.smcl output")
    c.add_argument("package_dir", help="directory containing .do/.log files (or a single .do file)")
    c.add_argument("--abs-tol", type=float, default=1.5e-3, help="absolute match tolerance (default 1.5e-3)")
    c.add_argument("--rel-tol", type=float, default=1e-3, help="relative match tolerance (default 1e-3)")
    c.add_argument("--timeout", type=int, default=600, help="per-file run timeout in seconds (default 600)")
    c.add_argument("--aggregate", action="store_true", help="run every .do file and compare against all logs combined")
    c.add_argument("--json", default=None, help="write a JSON report to this path (or - for stdout)")
    c.set_defaults(func=_cmd_check)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
