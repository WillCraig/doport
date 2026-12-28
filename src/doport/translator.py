"""Translate parsed Stata statements into Python code.

Design notes (see README/CONTRIBUTING for the full picture):

* Macros are expanded sequentially while translating. Literal macros
  (``local x 5``) are substituted as text and re-parsed; dynamic values
  (``e(N)``, ``_b[x]``, loop variables that cannot be unrolled) become
  sentinel identifiers mapped to Python expressions at runtime.
* ``foreach``/``forvalues`` over literal lists are unrolled at translation
  time (each iteration sees concrete macro values, so ``i.`v'`` and
  ``gen `v'2`` work). Non-literal ``forvalues`` bounds fall back to a
  Python loop where the loop variable may only be used in expression
  position. ``while`` loops become Python loops: macros assigned in the
  body and read by the condition (or before first written) are demoted
  to runtime ``_M`` values so each iteration sees current values.
* Anything not handled raises :class:`Unsupported` and the whole statement
  is emitted as an ``# UNVERIFIED`` block -- never a partial translation.
"""

from __future__ import annotations

import ast
import fnmatch
import re
import unicodedata
from itertools import combinations
from pathlib import Path

import pandas as pd
from pandas.io.stata import StataReader

from lark import Token

from .parser import (
    Statement,
    Tok,
    lex_statement,
    parse_expr_tree,
    split_do_file,
    _skip_string,
)
from .runtime import PREAMBLE


class Unsupported(Exception):
    """Statement is outside the supported subset."""


VAR_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
NUM_TOKEN_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
FACTOR_COMP_RE = re.compile(
    r"^(?:(?P<kind>ib\d+|i\d*|bn\d*|b\d*|o|c)\.)?(?P<var>[A-Za-z_][A-Za-z0-9_]*)$"
)

_MAT_TOKEN_RE = re.compile(
    r'"(?:[^"\\]|\\.)*"|__S\d+__|e\([bV]\)|\.\.|[A-Za-z_][A-Za-z0-9_]*'
    r"|\d+\.\d+(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|\d+(?:[eE][-+]?\d+)?|[^\s]"
)

ALIASES = {
    "gen": "generate",
    "g": "generate",
    "sum": "summarize",
    "summ": "summarize",
    "tab": "tabulate",
    "reg": "regress",
    "dis": "display",
    "desc": "describe",
    "forv": "forvalues",
    "cap": "capture",
    "qui": "quietly",
    "glo": "global",
    "loc": "local",
    "mat": "matrix",
    "eret": "ereturn",
    "hist": "histogram",
}

_GRAPH_DISPLAY_OPTIONS = frozenset({
    "title", "subtitle", "xtitle", "ytitle", "note", "caption",
    "legend", "scheme", "xsize", "ysize", "graphregion", "plotregion",
    "xlabel", "ylabel",
})

_PUTEXCEL_NFORMATS = {
    "number": "0",
    "number_d2": "0.00",
    "number_sep": "#,##0",
    "number_sep_d2": "#,##0.00",
    "number_sep_negbra": "#,##0_);(#,##0)",
    "number_sep_negbrared": "#,##0_);[Red](#,##0)",
    "number_d2_sep_negbra": "#,##0.00_);(#,##0.00)",
    "number_d2_sep_negbrared": "#,##0.00_);[Red](#,##0.00)",
    "percent": "0%",
    "percent_d2": "0.00%",
    "scientific_d2": "0.00E+00",
    "fraction_onedig": "# ?/?",
    "fraction_twodig": "# ??/??",
    "date": "m/d/yyyy",
    "text": "@",
}

_PUTEXCEL_RESULTSET_RE = re.compile(r"^(e|r)(scalar|macro|matrix)(n(ame(s)?)?)?s?$|^(e|r)names$")

PREFIXES = ("bysort", "by", "quietly", "noisily", "capture", "capt", "cap", "surely", "qui", "svy", "jackknife")
BY_COMMANDS = {
    "generate",
    "replace",
    "egen",
    "summarize",
    "count",
    "tabulate",
    "sort",
}


def _lit_repr(obj) -> str:
    """repr() that renders float('nan') values as valid Python."""
    if isinstance(obj, float) and obj != obj:
        return "float('nan')"
    if isinstance(obj, dict):
        return "{" + ", ".join(f"{_lit_repr(k)}: {_lit_repr(v)}" for k, v in obj.items()) + "}"
    if isinstance(obj, (list, tuple)):
        inner = ", ".join(_lit_repr(v) for v in obj)
        return f"({inner},)" if isinstance(obj, tuple) and len(obj) == 1 else f"{type(obj).__name__}([{inner}])" if isinstance(obj, list) else f"({inner})"
    return repr(obj)


class TranslationResult:
    def __init__(self, code, unverified, supported, source_name=""):
        self.code = code
        self.unverified = unverified  # list[(lineno, original_text)]
        self.supported = supported
        self.source_name = source_name

    @property
    def unverified_count(self):
        return len(self.unverified)


class Translator:
    def __init__(self, llm_hook=None, source_dir=None):
        # llm_hook: optional callable(original_stata:str) -> python code str
        self.llm_hook = llm_hook
        self.source_dir = Path(source_dir) if source_dir else Path(".")
        self.locals: dict[str, tuple[str, str]] = {}
        self.globals: dict[str, tuple[str, str]] = {}
        self.sentinels: dict[str, str] = {}
        self._sentinel_n = 0
        self.unverified: list[tuple[int, str]] = []
        self.supported_linenos: set[int] = set()
        self.label_defs: dict[str, dict] = {}
        self.label_values: dict[str, str] = {}
        self.panel_var = None
        self.time_var = None
        self.temp_n = 0
        self.last_specs: list | None = None
        self.last_fe_vars: list = []
        self.stored_estimates: list[str] = []
        self._est_counter = 0
        self._known_columns: list[str] | None = None
        self.programs: dict[str, dict] = {}
        self._program_depth = 0
        self._svy_active = 0
        self._svy_subpop = None
        self._real_loop_depth = 0
        self._known_labels: dict[str, str] = {}
        self._last_family: str | None = None

    # -- entry points -----------------------------------------------------

    def translate(self, text: str, source_name: str = "<memory>") -> TranslationResult:
        stmts = split_do_file(text)
        lines, _ = self._stmts_raw(stmts)
        supported = len(self.supported_linenos)
        unverified = list(self.unverified)
        header = (
            f"# Translated by doport from {source_name}\n"
            f"# Supported statements: {supported}; "
            f"UNVERIFIED statements: {len(unverified)} "
            f"(see '# UNVERIFIED' blocks below)\n"
        )
        code = header + PREAMBLE + "\n" + "\n".join(lines) + "\n"
        return TranslationResult(code, unverified, supported, source_name)

    def _stmts_raw(self, stmts: list[Statement]):
        lines: list[str] = []
        before = len(self.unverified)
        idx = 0
        while idx < len(stmts):
            stmt = stmts[idx]
            # `program define NAME` (or bare `program NAME`) without braces:
            # body runs until `end`. The whole definition is one unverified
            # unit; its body must not be translated as top-level code.
            if (
                not stmt.is_block
                and stmt.text.strip()
                and re.match(
                    r"program\s+(?:define\b|(?!(?:drop|list|dir|exit)\b)[A-Za-z_])",
                    stmt.text.strip(),
                    re.IGNORECASE,
                )
            ):
                span = [stmt]
                j = idx + 1
                while j < len(stmts):
                    s2 = stmts[j]
                    span.append(s2)
                    j += 1
                    if (
                        not s2.is_block
                        and s2.text.strip()
                        and s2.text.strip().split()[0].lower() == "end"
                    ):
                        break
                fake = Statement("\n".join(s.original() for s in span), stmt.lineno)
                try:
                    name = self._register_program(stmt.text, span[1:-1] if len(span) > 1 else [])
                    lines.append(f"# program define {name} (doport inlines calls to it)")
                    self.supported_linenos.add(stmt.lineno)
                except Unsupported as exc:
                    lines.extend(self._unverified_lines(fake, str(exc)))
                idx = j
                continue
            try:
                out = self._stmt_raw(stmt)
                lines.extend(out)
                self.supported_linenos.add(stmt.lineno)
            except Unsupported as exc:
                lines.extend(self._unverified_lines(stmt, str(exc)))
            except Exception as exc:  # parser failures etc. -> unverified
                lines.extend(self._unverified_lines(stmt, f"{type(exc).__name__}: {exc}"))
            idx += 1
        return lines, len(self.unverified) - before

    # -- user programs (v1: positional/`args` names, inlined at call sites) --

    @staticmethod
    def _parse_syntax_spec(stmt_text: str):
        rest = stmt_text.strip()
        if rest.lower().startswith("syntax"):
            rest = rest[len("syntax"):].strip()
        optional = False
        if rest.startswith("["):
            if not rest.endswith("]"):
                raise Unsupported(f"syntax spec {rest!r} is not supported")
            optional = True
            rest = rest[1:-1].strip()
        if "," in rest:
            raise Unsupported("syntax with options (min=/max=/etc.) is not supported")
        parts = rest.split()
        if len(parts) != 1:
            raise Unsupported(f"syntax spec {stmt_text.strip()!r} is not supported (single namelist/varlist/anything/name only)")
        spec = parts[0].lower()
        if spec not in ("namelist", "varlist", "anything", "name"):
            raise Unsupported(f"syntax {parts[0]!r} is not supported")
        return {"name": spec, "optional": optional}

    def _register_program(self, header_text: str, body: list[Statement]) -> str:
        m = re.match(
            r"program\s+(?:define\s+)?([A-Za-z_][\w.]*)\s*(,.*)?$",
            header_text.strip(),
            re.IGNORECASE | re.DOTALL,
        )
        if not m:
            raise Unsupported("malformed program define header")
        eclass = False
        if m.group(2):
            opts = [o.strip() for o in m.group(2).lstrip(",").split(",") if o.strip()]
            bad = [o for o in opts if o.lower() != "eclass"]
            if bad:
                raise Unsupported(f"program define options ({m.group(2).strip()!r}) are not supported")
            eclass = True
        name = m.group(1).lower()
        argnames: list[str] = []
        body = list(body)
        syntax_spec = None
        filtered = []
        for s in body:
            fwords = (s.header or s.text).strip().split()
            if fwords and fwords[0].lower() == "syntax":
                if syntax_spec is not None:
                    raise Unsupported(f"program {name} has multiple syntax statements")
                syntax_spec = self._parse_syntax_spec(s.text)
                continue
            filtered.append(s)
        body = filtered
        for s in body:
            first = (s.header or s.text).strip().split()
            word = first[0].lower() if first else ""
            if word in ("exit", "return"):
                raise Unsupported(f"program {name} uses '{word}', which is not supported")
            if word == "program":
                raise Unsupported("nested program define is not supported")
            if word == "args":
                if argnames or s is not body[0]:
                    raise Unsupported("'args' is only supported as the first statement of a program")
                argnames = (s.text.strip().split()[1:]) if len(s.text.strip().split()) > 1 else []
                for a in argnames:
                    if not VAR_RE.match(a):
                        raise Unsupported(f"bad program argument name {a!r}")
                body = body[1:]
                continue
        self.programs[name] = {"argnames": argnames, "body": body, "syntax": syntax_spec, "eclass": eclass}
        return name

    @staticmethod
    def _split_call_args(rest: str) -> list[str]:
        args = re.findall(r'"[^"]*"|\S+', rest)
        out = []
        for a in args:
            if len(a) >= 2 and a[0] == '"' and a[-1] == '"':
                a = a[1:-1]
            out.append(a)
        return out

    def _call_program(self, name: str, rest: str, stmt: Statement) -> list[str]:
        if self._program_depth >= 20:
            raise Unsupported(f"program call nesting too deep at '{name}' (recursion?)")
        prog = self.programs[name]
        args = self._split_call_args(rest)
        saved_locals = dict(self.locals)
        globals_before = set(self.globals)
        # Stata programs have their own local-macro namespace: the callee
        # starts with a fresh frame holding only `0`, the positional args,
        # `args` names, and `syntax` names. Caller locals are invisible
        # while the body is translated, and callee locals must not leak
        # back out (literal or runtime `_M` values alike).
        frame: dict[str, tuple[str, str]] = {"0": ("str", rest.strip())}
        for i, a in enumerate(args):
            frame[str(i + 1)] = ("str", a)
        for i, nm in enumerate(prog["argnames"]):
            frame[nm] = ("str", args[i] if i < len(args) else "")
        syn = prog.get("syntax")
        if syn:
            if syn["name"] == "name":
                frame["name"] = ("str", args[0] if args else "")
            else:
                frame[syn["name"]] = ("str", " ".join(args))
        self.locals = frame
        self._program_depth += 1
        try:
            lines, _ = self._stmts_raw(prog["body"])
            callee_keys = set(self.locals)
        finally:
            self._program_depth -= 1
            self.locals = saved_locals
        out = [f"# program {name} {' '.join(args)} (inlined)".rstrip()]
        # Runtime frame: hide caller-local `_M` values for the duration of
        # the call and remove callee-local values afterwards. Names that
        # are globals (before or after the body) stay visible/persistent,
        # since globals modified inside a program persist in Stata.
        frame_keys = sorted((set(saved_locals) | callee_keys) - globals_before - set(self.globals))
        if not frame_keys:
            return out + lines
        self._sentinel_n += 1
        sv = f"_Msv{self._sentinel_n}"
        kv = f"_Mk{self._sentinel_n}"
        out.append(f"{sv} = {{k: _M[k] for k in {frame_keys!r} if k in _M}}")
        out.append(f"for {kv} in {frame_keys!r}: _M.pop({kv}, None)")
        out.append("try:")
        out.extend(self._indent(lines or ["pass"]))
        out.append("finally:")
        out.append(f"    for {kv} in {frame_keys!r}:")
        out.append(f"        if {kv} in {sv}: _M[{kv}] = {sv}[{kv}]")
        out.append(f"        else: _M.pop({kv}, None)")
        return out

    def _unverified_lines(self, stmt: Statement, reason: str) -> list[str]:
        original = stmt.original()
        self.unverified.append((stmt.lineno, original))
        first = original.strip().splitlines()[0] if original.strip() else ""
        lines = [f"# UNVERIFIED (line {stmt.lineno}): {reason}"]
        orig_lines = original.splitlines()
        for ln in orig_lines[:20]:
            lines.append(f"#   {ln}")
        if len(orig_lines) > 20:
            lines.append(f"#   ... ({len(orig_lines) - 20} more lines)")
        lines.append(f"#   >>> {first}")
        hook_code = None
        if self.llm_hook is not None:
            try:
                hook_code = self.llm_hook(original)
            except Exception:
                hook_code = None
        if hook_code:
            lines.append("#   -- translation supplied by LLM hook (unverified):")
            for ln in str(hook_code).splitlines():
                lines.append(f"#   {ln}" if False else ln)
        else:
            lines.append("pass  # TODO: translate the Stata above manually")
        return lines

    def _stmt_raw(self, stmt: Statement) -> list[str]:
        if stmt.is_block:
            return self._dispatch_block(stmt)
        expanded = self.expand_macros(stmt.text)
        prefixes, rest = self._split_prefixes(expanded)
        return self._with_prefixes(prefixes, rest, stmt, 0)

    def _translate_text(self, text: str, lineno: int = 0):
        """Translate a fragment (e.g. after `eststo name:`)."""
        stmt = Statement(text.strip(), lineno)
        before = len(self.unverified)
        try:
            lines = self._stmt_raw(stmt)
            had_bad = len(self.unverified) > before
            return lines, had_bad
        except Unsupported as exc:
            return self._unverified_lines(stmt, str(exc)), True

    # -- prefixes ----------------------------------------------------------

    def _split_prefixes(self, text: str):
        prefixes = []
        rest = text.strip()
        while True:
            m = re.match(r"(bysort|by|quietly|noisily|capture|capt|cap|surely|qui|svy|jackknife)\b([^:]*):", rest)
            if m:
                kind = m.group(1)
                kind = {"cap": "capture", "capt": "capture", "qui": "quietly"}.get(kind, kind)
                prefixes.append((kind, m.group(2).strip()))
                rest = rest[m.end() :].strip()
                if not rest:
                    break
                continue
            # colon-less form: `qui reg ...`, `cap confirm ...`
            m2 = re.match(
                r"(quietly|qui|capture|capt|cap|noisily|surely)\s+(?=[A-Za-z_][A-Za-z0-9_]*)", rest
            )
            if not m2:
                break
            kind = {"cap": "capture", "capt": "capture", "qui": "quietly"}.get(m2.group(1), m2.group(1))
            prefixes.append((kind, ""))
            rest = rest[m2.end() :].strip()
            if not rest:
                break
        return prefixes, rest

    def _with_prefixes(self, prefixes, rest, stmt, idx) -> list[str]:
        if idx >= len(prefixes):
            return self._dispatch_simple(rest, stmt, stmt.text)
        kind, args = prefixes[idx]
        if kind in ("noisily", "surely"):
            return self._with_prefixes(prefixes, rest, stmt, idx + 1)
        if kind == "svy":
            opt_text = args.strip()
            subpop_code = None
            if opt_text:
                if not opt_text.startswith(","):
                    raise Unsupported("svy options must be preceded by a comma (svy, option: command)")
                opt_text = opt_text[1:].strip()
            if opt_text:
                opts = {k.lower(): v for k, v in self._parse_options(opt_text).items()}
                self._check_options(opts, {"subpop"})
                raw = opts["subpop"]
                if raw is True:
                    raise Unsupported("subpop() needs [varname] [if exp]")
                subpop_code = self._svy_subpop_code(str(raw))
            cmd_word = rest.split()[0].lower() if rest.split() else ""
            cmd_word = ALIASES.get(cmd_word, cmd_word)
            if cmd_word not in ("reg", "regress", "logit", "logistic", "probit", "poisson", "mean"):
                raise Unsupported(f"svy: prefix is not supported for '{cmd_word}' in v1")
            prev_subpop = getattr(self, "_svy_subpop", None)
            self._svy_active = getattr(self, "_svy_active", 0) + 1
            self._svy_subpop = subpop_code
            try:
                return self._with_prefixes(prefixes, rest, stmt, idx + 1)
            finally:
                self._svy_active -= 1
                self._svy_subpop = prev_subpop
        if kind == "quietly":
            inner = self._with_prefixes(prefixes, rest, stmt, idx + 1)
            return ["with contextlib.redirect_stdout(io.StringIO()):"] + self._indent(inner)
        if kind == "capture":
            inner = self._with_prefixes(prefixes, rest, stmt, idx + 1) or ["pass"]
            return ["_rc = 0", "try:"] + self._indent(inner) + ["except Exception:", "    _rc = 1"]
        if kind == "jackknife":
            return self._jackknife_prefix(prefixes, rest, stmt, idx, args)
        if kind in ("by", "bysort"):
            byvars = self._var_tokens(args)
            for v in byvars:
                self._require_plain_var(v)
            cmd_word = rest.split()[0].lower() if rest.split() else ""
            cmd_word = ALIASES.get(cmd_word, cmd_word)
            if cmd_word not in BY_COMMANDS:
                raise Unsupported(f"{kind} prefix is only supported for gen/replace/egen/summarize/count/tabulate/sort")
            inner = self._with_prefixes(prefixes, rest, stmt, idx + 1)
            lines: list[str] = []
            if kind == "bysort" and cmd_word not in ("sort",):
                lines.append(
                    f"df = df.sort_values(by={byvars!r}, na_position='last', kind='mergesort').reset_index(drop=True)"
                )
            lines.append("_parts = []")
            lines.append(
                f"for _bk, _subdf in df.groupby({byvars!r}, dropna=False, sort={kind == 'bysort'}):"
            )
            lines.append("    df = _subdf.copy()")
            lines.extend(self._indent(inner))
            lines.append("    _parts.append(df.copy())")
            lines.append("df = pd.concat(_parts) if _parts else df")
            if kind == "by":
                lines.append("df = df.sort_index()")
            lines.append("df = df.reset_index(drop=True)")
            return lines
        raise Unsupported(f"unsupported prefix {kind}")

    @staticmethod
    def _indent(lines: list[str]) -> list[str]:
        return [("    " + ln if ln.strip() else ln) for ln in lines]

    def _jackknife_prefix(self, prefixes, rest, stmt, idx, args) -> list[str]:
        opt_text = args.strip()
        opts = {}
        if opt_text:
            if not opt_text.startswith(","):
                raise Unsupported("jackknife exp_list is not supported (default _b coefficients only)")
            opts = {k.lower(): v for k, v in self._parse_options(opt_text[1:].strip()).items()}
            self._check_options(opts, {"mse", "level"})
        if "mse" in opts and opts["mse"] is not True:
            raise Unsupported("jackknife mse takes no argument")
        mse = "mse" in opts
        level = 95.0
        if "level" in opts:
            try:
                level = float(str(opts["level"]).strip())
            except ValueError:
                raise Unsupported("jackknife level() must be a number") from None
            if not (0 < level < 100):
                raise Unsupported("jackknife level() must be between 0 and 100")
        if idx + 1 < len(prefixes):
            raise Unsupported("jackknife: nested prefixes inside the command are not supported")
        cmd_word = rest.split()[0].lower() if rest.split() else ""
        cmd_word = ALIASES.get(cmd_word, cmd_word)
        if cmd_word not in ("reg", "regress"):
            raise Unsupported("jackknife: only unweighted regress is supported in v1")
        inner = self._with_prefixes(prefixes, rest, stmt, idx + 1)
        fit_lines = [ln for ln in inner if "_fit_model(" in ln]
        if len(fit_lines) != 1 or not fit_lines[0].lstrip().startswith("_last = _fit_model("):
            raise Unsupported("jackknife: unsupported inner regress form")
        fit_line = fit_lines[0]
        for banned in (
            "sample_mask=", "weights=", "weight_type=", "cluster_var=", "cluster_vars=",
            "offset=", "svy=True", "panel_var=", "fe_vars=",
        ):
            if banned in fit_line:
                raise Unsupported(f"jackknife: inner regress feature {banned.rstrip('=')} is not supported")
        if "family='ols'" not in fit_line or "vce='unadjusted'" not in fit_line:
            raise Unsupported("jackknife: inner regress must use default OLS VCE")
        inner1 = self._indent(inner)
        inner2 = self._indent(self._indent(inner))
        lines = [
            "_jk_orig_df = df",
            "_jk_snap = _jk_snapshot()",
            "_jk_full_buf = io.StringIO()",
            "with contextlib.redirect_stdout(_jk_full_buf):",
            *inner1,
            "_jk_full = _last",
            "if list(_jk_full.get('sample_index', [])) != list(df.index):",
            "    raise RuntimeError("
            "\"jackknife: inner regress must use every observation; missing values are not supported in v1\")",
            "_jk_full_params = _jk_collect_params(_jk_full)",
            "_jk_n = len(df)",
            "_jk_reps = []",
            "for _jk_i in range(_jk_n):",
            "    df = _jk_orig_df.drop(index=_jk_orig_df.index[_jk_i]).reset_index(drop=True)",
            "    _jk_restore(_jk_snap)",
            "    with contextlib.redirect_stdout(io.StringIO()):",
            *inner2,
            "    _jk_reps.append(_jk_collect_params(_last))",
            "df = _jk_orig_df",
            "_jk_restore(_jk_snap)",
            f"_jk_finish_reg(_jk_full, _jk_full_params, _jk_reps, mse={mse!r}, level={level!r})",
            "_print_jackknife_reg(_last)",
        ]
        return lines

    # -- blocks ------------------------------------------------------------

    def _dispatch_block(self, stmt: Statement) -> list[str]:
        if stmt.suffix:
            raise Unsupported(f"unsupported block suffix {stmt.suffix!r} (e.g. else)")
        header = self.expand_macros(stmt.header)
        prefixes, header_rest = self._split_prefixes(header)
        if prefixes:
            raise Unsupported("prefixed blocks are not supported")
        header = header_rest
        words = header.split()
        if not words:
            raise Unsupported("empty block header")
        cmd = words[0].lower()
        cmd = ALIASES.get(cmd, cmd)
        if cmd == "foreach":
            return self._block_foreach(header, stmt)
        if cmd == "forvalues":
            return self._block_forvalues(header, stmt)
        if cmd == "if":
            return self._block_if(header, stmt)
        if cmd == "while":
            return self._block_while(stmt)
        if cmd == "program":
            name = self._register_program(header, stmt.body)
            return [f"# program define {name} (doport inlines calls to it)"]
        raise Unsupported(f"unsupported block command '{words[0]}'")

    def _block_foreach(self, header: str, stmt: Statement) -> list[str]:
        toks = lex_statement(header)
        # header: foreach VAR in ... | foreach VAR of ...
        if len(toks) < 4:
            raise Unsupported("malformed foreach")
        loopvar = header[toks[1].start : toks[1].end]
        if not VAR_RE.match(loopvar):
            raise Unsupported("foreach loop variable must be a plain name")
        kw_idx = None
        kw = None
        for i, t in enumerate(toks):
            if t.depth == 0 and t.type == "NAME" and t.value in ("in", "of") and i > 1:
                kw_idx, kw = i, t.value
                break
        if kw_idx is None:
            raise Unsupported("foreach without in/of")
        seg = header[toks[kw_idx].end :].strip()
        items: list[str]
        if kw == "of":
            seg_toks = lex_statement(seg)
            if seg_toks and seg_toks[0].value in ("varlist", "namelist", "numlist", "local", "varname", "token"):
                subtype = seg_toks[0].value
                rest = seg[seg_toks[0].end :].strip()
                if subtype == "local":
                    name_tok = rest.split()
                    entry = self.locals.get(name_tok[0]) if name_tok else None
                    if entry is None or entry[0] != "str":
                        raise Unsupported("foreach of local with non-literal local")
                    items = entry[1].split()
                elif subtype == "numlist":
                    items = self._numlist_values(rest)
                else:
                    items = self._var_tokens(rest)
            else:
                items = self._var_tokens(seg)
        else:
            seg_toks = lex_statement(seg)
            if seg_toks and seg_toks[0].value == "numlist":
                items = self._numlist_values(seg[seg_toks[0].end :].strip())
            elif len(seg_toks) == 1 and seg_toks[0].type == "STRING":
                items = self._decode_stata_string(seg_toks[0].value).split()
            else:
                # numeric list like 1 2 3 or range 1/5
                try:
                    items = self._numlist_values(seg)
                except Unsupported:
                    items = self._var_tokens(seg)
        if len(items) > 1000:
            raise Unsupported("foreach list too large to unroll")
        lines: list[str] = []
        for item in items:
            self.locals[loopvar] = ("str", item)
            body_lines, _ = self._stmts_raw(stmt.body)
            lines.extend(body_lines)
        return lines

    def _block_forvalues(self, header: str, stmt: Statement) -> list[str]:
        toks = lex_statement(header)
        if len(toks) < 4 or toks[2].value != "=":
            raise Unsupported("malformed forvalues (need `forvalues i = a/b`)")
        loopvar = header[toks[1].start : toks[1].end]
        spec = header[toks[2].end :].strip()
        m = re.fullmatch(
            r"(-?[\d.]+)\s*(?:\(\s*(-?[\d.]+)\s*\))?\s*/\s*(-?[\d.]+)", spec
        )
        if m:
            start = float(m.group(1))
            step = float(m.group(2)) if m.group(2) else 1.0
            end = float(m.group(3))
            vals = []
            v = start
            if step > 0:
                while v <= end + 1e-9 and len(vals) <= 1000:
                    vals.append(v)
                    v += step
            elif step < 0:
                while v >= end - 1e-9 and len(vals) <= 1000:
                    vals.append(v)
                    v += step
            else:
                raise Unsupported("forvalues step is zero")
            if len(vals) > 1000:
                raise Unsupported("forvalues range too large to unroll")
            lines: list[str] = []
            for v in vals:
                self.locals[loopvar] = ("str", self._fmt_num_literal(v))
                body_lines, _ = self._stmts_raw(stmt.body)
                lines.extend(body_lines)
            return lines
        # dynamic bounds: emit a Python loop (loop var in expr position only)
        if "/" not in spec:
            raise Unsupported("malformed forvalues range")
        left, right = spec.split("/", 1)
        left, right = left.strip(), right.strip()
        step_code = "1"
        start_code = left
        mm = re.fullmatch(r"(.+)\((.+)\)", left)
        if mm and "/" not in mm.group(1):
            start_code, step_code = mm.group(1).strip(), mm.group(2).strip()
        start_py = self._expr(start_code)
        end_py = self._expr(right)
        step_py = self._expr(step_code)
        lines = [
            f"_fv_start = int({start_py})",
            f"_fv_end = int({end_py})",
            f"_fv_step = int({step_py})",
            "for __loopvar in range(_fv_start, _fv_end + (1 if _fv_step > 0 else -1), _fv_step):",
        ]
        self.locals[loopvar] = ("py", "__loopvar")
        self._real_loop_depth += 1
        try:
            body_lines, _ = self._stmts_raw(stmt.body)
        finally:
            self._real_loop_depth -= 1
        lines.extend(self._indent(body_lines))
        return lines

    @staticmethod
    def _unwrap_cond_parens(cond: str) -> str:
        cond = cond.strip()
        if cond.startswith("(") and cond.endswith(")"):
            depth = 0
            wraps = True
            for i, ch in enumerate(cond):
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0 and i < len(cond) - 1:
                        wraps = False
                        break
            if wraps:
                cond = cond[1:-1].strip()
        return cond

    def _block_if(self, header: str, stmt: Statement) -> list[str]:
        cond = self._unwrap_cond_parens(header[2:].strip())  # after 'if'
        cond_py = self._expr(cond)
        body_lines, _ = self._stmts_raw(stmt.body)
        lines = [f"if bool({cond_py}):"] + self._indent(body_lines)
        if stmt.else_stmt is not None:
            els = stmt.else_stmt
            if (els.header or "").strip().lower() == "else":
                else_lines, _ = self._stmts_raw(els.body)
            else:
                else_lines = self._dispatch_block(els)
            lines += ["else:"] + self._indent(else_lines)
        return lines

    # -- while loops ---------------------------------------------------------

    _LOCAL_ASSIGN_RE = re.compile(r"^(local|loc|global|glo)\s+([A-Za-z_][A-Za-z0-9_]*)", re.IGNORECASE)

    @staticmethod
    def _macro_refs(text: str):
        loc = set(re.findall(r"`([A-Za-z_][A-Za-z0-9_]*)'", text))
        glo = set()
        for a, b in re.findall(r"\$(?:\{([A-Za-z_][A-Za-z0-9_]*)\}|([A-Za-z_][A-Za-z0-9_]*))", text):
            glo.add(a or b)
        return loc, glo

    def _macro_events(self, stmts):
        """Ordered (kind, env, name) ref/assign events over raw statements."""
        events = []

        def refs_of(text):
            loc, glo = self._macro_refs(text or "")
            for n in sorted(loc):
                events.append(("ref", "local", n))
            for n in sorted(glo):
                events.append(("ref", "global", n))

        def walk(stmt_list):
            for s in stmt_list:
                if s.is_block:
                    refs_of(s.header)
                    walk(s.body)
                    if s.else_stmt is not None:
                        refs_of(s.else_stmt.header)
                        walk(s.else_stmt.body)
                    continue
                text = s.text.strip()
                while True:
                    pm = re.match(r"(qui|quietly|cap|capture|capt|noisily|surely)\s*(?::\s*|\s+)", text, re.I)
                    if not pm:
                        break
                    text = text[pm.end() :].strip()
                refs_of(s.text)
                am = self._LOCAL_ASSIGN_RE.match(text)
                if am:
                    env = "global" if am.group(1).lower().startswith("glo") else "local"
                    events.append(("assign", env, am.group(2)))

        walk(stmts)
        return events

    def _loop_carried(self, body, cond_loc, cond_glo):
        """Macros assigned in the body whose value must survive iterations:
        referenced by the condition, or read before first written in the body
        (which includes read-modify-write like `local i = `i' + 1`)."""
        first_assign: dict = {}
        first_ref: dict = {}
        for idx, (kind, env, name) in enumerate(self._macro_events(body)):
            key = (env, name)
            if kind == "assign":
                first_assign.setdefault(key, idx)
            else:
                first_ref.setdefault(key, idx)
        carried = {"local": set(), "global": set()}
        for env, cond in (("local", cond_loc), ("global", cond_glo)):
            for (e, name), aidx in first_assign.items():
                if e != env:
                    continue
                ridx = first_ref.get((e, name))
                if name in cond or (ridx is not None and ridx < aidx):
                    carried[env].add(name)
        return carried["local"], carried["global"]

    def _block_while(self, stmt: Statement) -> list[str]:
        raw_header = (stmt.header or "").strip()
        m = re.match(r"while\b", raw_header, re.IGNORECASE)
        if not m:
            raise Unsupported("malformed while header")
        cond_raw = raw_header[m.end() :].strip()
        if not cond_raw:
            raise Unsupported("while needs a condition")
        cond_loc, cond_glo = self._macro_refs(cond_raw)
        carried_loc, carried_glo = self._loop_carried(stmt.body, cond_loc, cond_glo)
        lines: list[str] = []
        # Loop-carried macros become runtime values: the condition and body
        # are translated once, so every use must read _M, not a literal.
        for names, env in ((carried_loc, self.locals), (carried_glo, self.globals)):
            for name in sorted(names):
                entry = env.get(name)
                if entry and entry[0] == "str" and NUM_TOKEN_RE.fullmatch(entry[1].strip()):
                    lines.append(f"_M[{name!r}] = _macro_as_float({name!r})")
                env[name] = ("py", f"_M.get({name!r}, '')")
        cond = self._unwrap_cond_parens(self.expand_macros(cond_raw))
        cond_py = self._expr(cond)
        snap = ((self.locals, dict(self.locals)), (self.globals, dict(self.globals)))
        self._real_loop_depth += 1
        try:
            body_lines, _ = self._stmts_raw(stmt.body)
        finally:
            self._real_loop_depth -= 1
        if not body_lines:
            body_lines = ["pass"]
        lines.append(f"while bool({cond_py}):")
        lines.extend(self._indent(body_lines))
        # Anything the body assigns holds a runtime value after the loop
        # (including when the loop runs zero times), never a folded literal.
        for env, before in snap:
            for name, entry in list(env.items()):
                if before.get(name) == entry:
                    continue
                if entry[0] == "str" and entry[1].startswith("__temp"):
                    continue
                if entry[0] == "str" and NUM_TOKEN_RE.fullmatch(entry[1].strip()):
                    lines.append(f"_M[{name!r}] = _macro_as_float({name!r})")
                env[name] = ("py", f"_M.get({name!r}, '')")
        return lines

    def cmd_continue(self, text, toks, stmt):
        if self._real_loop_depth <= 0:
            raise Unsupported(
                "continue is only supported inside while loops and dynamic-bounds forvalues loops"
            )
        body, options = self._body_and_options(text, toks)
        if body.strip():
            raise Unsupported("continue takes no arguments")
        self._check_options(options, {"break"})
        return ["break" if "break" in options else "continue"]

    # -- macros ------------------------------------------------------------

    def _sentinel(self, pycode: str) -> str:
        self._sentinel_n += 1
        tok = f"__S{self._sentinel_n}__"
        self.sentinels[tok] = pycode
        return tok

    def _in_string_at(self, text: str, pos: int) -> bool:
        i = 0
        while i < len(text):
            if text[i] == '"' or text.startswith('`"', i):
                j = _skip_string(text, i)
                if i <= pos < j:
                    return True
                i = j
                continue
            i += 1
        return False

    def _resolve_macro(self, content: str):
        """Return ('str', text) or ('py', python_code) for a macro body."""
        c = content.strip()
        if not c:
            return ("str", "")
        m = re.fullmatch(r"r\((\w+)\)", c)
        if m:
            return ("py", f"_r.get({m.group(1).lower()!r}, np.nan)")
        m = re.fullmatch(r"e\((\w+)\)", c)
        if m:
            key = m.group(1)
            if key == "N":
                return ("py", "_e.get('N', _e.get('nobs', np.nan))")
            return ("py", f"_e.get({key!r}, _e.get({key.lower()!r}, np.nan))")
        m = re.fullmatch(r"(_b|_se)\[\s*([^\]]+?)\s*\]", c)
        if m:
            fn = "_b_val" if m.group(1) == "_b" else "_se_val"
            return ("py", f"{fn}({m.group(2).strip()!r})")
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c):
            for env in (self.locals, self.globals):
                if c in env:
                    return env[c]
            return ("py", f"_M.get({c!r}, '')")
        if re.fullmatch(r"\d+", c):
            # numbered program arguments (`0' = raw arg string, `1'... = args)
            for env in (self.locals, self.globals):
                if c in env:
                    return env[c]
            return ("str", "")
        raise Unsupported(f"extended macro syntax `{c}' is not supported")

    def expand_macros(self, text: str) -> str:
        backtick_re = re.compile(r"`([^'`]*)'")
        global_re = re.compile(r"\$(?:\{([^}]*)\}|([A-Za-z_][A-Za-z0-9_]*))")
        for _ in range(100):
            replaced = False
            for m in backtick_re.finditer(text):
                if m.group(1).startswith('"'):
                    continue  # compound string `"..."' -- not a macro
                kind, payload = self._resolve_macro(m.group(1))
                if kind == "str":
                    repl = payload
                else:
                    tok = self._sentinel(payload)
                    repl = "{" + tok + "}" if self._in_string_at(text, m.start()) else tok
                text = text[: m.start()] + repl + text[m.end() :]
                replaced = True
                break
            if replaced:
                continue
            m = global_re.search(text)
            if m:
                name = (m.group(1) or m.group(2) or "").strip()
                if name in self.globals:
                    kind, payload = self.globals[name]
                elif re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    kind, payload = ("py", f"_M.get({name!r}, '')")
                else:
                    raise Unsupported(f"extended global macro ${{{name}}} is not supported")
                if kind == "str":
                    repl = payload
                else:
                    tok = self._sentinel(payload)
                    repl = "{" + tok + "}" if self._in_string_at(text, m.start()) else tok
                text = text[: m.start()] + repl + text[m.end() :]
                continue
            return text
        raise Unsupported("macro expansion did not converge")

    # -- token / segment helpers -------------------------------------------

    def _require_plain_var(self, name: str) -> str:
        if name in self.sentinels:
            raise Unsupported(f"variable name {name!r} depends on a runtime macro value")
        if "__S" in name:
            raise Unsupported(f"variable name {name!r} uses a dynamic macro in the name")
        if not VAR_RE.match(name):
            raise Unsupported(f"expected a plain variable name, got {name!r}")
        return name

    def _static_path_str(self, segment: str):
        segment = segment.strip()
        if "__S" in segment:
            return None
        try:
            toks = lex_statement(segment)
        except Exception:
            return None
        if len(toks) == 1 and toks[0].type == "STRING":
            content = self._decode_stata_string(toks[0].value)
            return None if "__S" in content else content.replace("\\", "/")
        return segment.replace("\\", "/")

    def _track_columns_for_path(self, path_str, lowercase=True):
        if not path_str:
            self._known_columns = None
            self._known_labels = {}
            return
        candidates = [self.source_dir / path_str, Path(path_str)]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            self._known_columns = None
            self._known_labels = {}
            return
        try:
            if found.suffix.lower() == ".dta":
                reader = StataReader(str(found))
                labels = reader.variable_labels
                label_dict = labels() if callable(labels) else labels
                cols = list(label_dict)
                self._known_columns = cols
                self._known_labels = {str(k): str(v) for k, v in dict(label_dict).items() if v}
            elif found.suffix.lower() in (".csv", ".txt"):
                cols = list(pd.read_csv(found, nrows=0).columns)
                self._known_columns = self._sanitize_like_runtime(cols, lowercase)
                self._known_labels = {}
            else:
                self._known_columns = None
                self._known_labels = {}
        except Exception:
            self._known_columns = None
            self._known_labels = {}

    @staticmethod
    def _sanitize_like_runtime(names, lowercase=True):
        out = []
        seen = {}
        for i, raw in enumerate(names):
            s = "" if raw is None else str(raw)
            if lowercase:
                s = s.lower()
            s = re.sub(r"[^A-Za-z0-9_]", "_", s)
            if not s:
                s = f"v{i + 1}"
            if s[0].isdigit():
                s = "_" + s
            if s in seen:
                seen[s] += 1
                s = f"{s}_{seen[s]}"
            else:
                seen[s] = 1
            out.append(s)
        return out

    def _var_tokens(self, segment: str, expand_wildcards: bool = True) -> list[str]:
        toks = lex_statement(segment)
        items: list[str] = []
        cur_start = cur_end = None
        for t in toks:
            if t.depth != 0:
                continue
            if t.value in (",",):
                continue
            if cur_start is not None and t.start == cur_end:
                cur_end = t.end
                continue
            if cur_start is not None:
                items.append(segment[cur_start:cur_end])
            cur_start, cur_end = t.start, t.end
        if cur_start is not None:
            items.append(segment[cur_start:cur_end])
        items = [it.strip() for it in items if it.strip()]
        if expand_wildcards and self._known_columns:
            expanded: list[str] = []
            for it in items:
                if "*" in it or "?" in it:
                    hits = [c for c in self._known_columns if fnmatch.fnmatchcase(c, it)]
                    expanded.extend(hits if hits else [it])
                else:
                    expanded.append(it)
            items = expanded
        return items

    def _find_top(self, toks: list[Tok], value: str, start: int = 0, type_name=None):
        for i in range(start, len(toks)):
            t = toks[i]
            if t.depth != 0:
                continue
            if t.value == value and (type_name is None or t.type == type_name):
                return i
        return None

    def _body_and_options(self, text: str, toks: list[Tok]):
        """Split after-command text at first depth-0 comma."""
        cmd_end = toks[0].end
        comma = self._find_top(toks, ",", 1)
        if comma is None:
            return text[cmd_end:].strip(), {}
        body = text[cmd_end : toks[comma].start].strip()
        opt_text = text[toks[comma].end :].strip()
        return body, self._parse_options(opt_text)

    def _parse_options(self, opt_text: str) -> dict:
        """Parse space/comma separated Stata options: `gen(x) robust level(90)`."""
        if not opt_text.strip():
            return {}
        toks = lex_statement(opt_text)
        opts: dict[str, object] = {}
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.value == "," and t.depth == 0:
                i += 1
                continue
            if t.type != "NAME":
                raise Unsupported(f"cannot parse option near {opt_text[t.start : t.start + 20]!r}")
            name = t.value
            j = i + 1
            if j < len(toks) and toks[j].value == "(":
                depth = 1
                k = j + 1
                while k < len(toks) and depth:
                    if toks[k].value == "(":
                        depth += 1
                    elif toks[k].value == ")":
                        depth -= 1
                    k += 1
                if depth:
                    raise Unsupported(f"unbalanced parens in option {name}()")
                close = toks[k - 1]
                opts[name] = opt_text[toks[j].end : close.start].strip()
                i = k
            else:
                opts[name] = True
                i = j
        return opts

    def _split_qualifiers(self, segment: str, toks: list[Tok] | None = None):
        if toks is None:
            toks = lex_statement(segment)
        found: dict[str, int] = {}
        for key in ("if", "in"):
            idx = self._find_top(toks, key, 0, "NAME")
            if idx is not None:
                found[key] = idx
        bracket = self._find_top(toks, "[", 0)
        if bracket is not None:
            found["weight"] = bracket
        if not found:
            return {"main": segment.strip(), "if": None, "in": None, "weight": None}
        if "if" in found and sum(1 for t in toks if t.depth == 0 and t.type == "NAME" and t.value == "if") > 1:
            raise Unsupported("multiple if qualifiers")
        first = min(found.values(), key=lambda i: toks[i].start)
        main = segment[: toks[first].start].strip()
        out = {"main": main, "if": None, "in": None, "weight": None}
        starts = sorted((toks[i].start, k, i) for k, i in found.items())
        for pos, (st, key, idx) in enumerate(starts):
            end = starts[pos + 1][0] if pos + 1 < len(starts) else len(segment)
            piece = segment[toks[idx].end : end].strip()
            if key == "weight":
                # piece runs to end or next qualifier; bracket content is inside []
                close = piece.find("]")
                out["weight"] = piece[: close if close >= 0 else len(piece)].strip()
            else:
                out[key] = piece
        return out

    def _parse_in_specs(self, segment: str):
        items = [it for it in re.split(r"[\s,]+", segment.strip()) if it]
        if not items:
            raise Unsupported("empty in range")
        out = []
        for item in items:
            if "/" in item:
                lo_s, hi_s = item.split("/", 1)
            else:
                lo_s = hi_s = item

            def ep(s: str):
                s = s.strip()
                if s == "f":
                    return ("a", 1)
                if s == "l" or s == "":
                    return ("e", 0)
                if s.startswith("-"):
                    return ("e", int(s[1:]) - 1)
                return ("a", int(float(s)))

            try:
                out.append((ep(lo_s), ep(hi_s)))
            except (ValueError, IndexError):
                raise Unsupported(f"bad in-range {item!r}")
        return out

    def _mask_code(self, qual: dict):
        parts = []
        if qual.get("if"):
            parts.append(f"_mask(({self._expr(qual['if'])}))")
        if qual.get("in"):
            parts.append(f"_in_mask({self._parse_in_specs(qual['in'])!r})")
        if not parts:
            return None
        if len(parts) == 1:
            return parts[0]
        return "(" + " & ".join(f"({p})" for p in parts) + ")"

    def _svy_subpop_code(self, spec: str) -> str:
        text = spec.strip()
        if not text:
            raise Unsupported("subpop() needs [varname] [if exp]")
        var = None
        cond = None
        if re.match(r"^if\b", text):
            cond = text[2:].strip()
        else:
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\b(.*)$", text, re.S)
            if not m:
                raise Unsupported("subpop() needs [varname] [if exp]")
            var = self._require_plain_var(m.group(1))
            tail = m.group(2).strip()
            if tail:
                if not re.match(r"^if\b", tail):
                    raise Unsupported("subpop() needs [varname] [if exp]")
                cond = tail[2:].strip()
        args = []
        if var is not None:
            args.append(f"var={var!r}")
        if cond is not None:
            if not cond:
                raise Unsupported("subpop(if ...) needs a condition")
            args.append(f"cond=({self._expr(cond)})")
        if not args:
            raise Unsupported("subpop() needs [varname] [if exp]")
        return f"_subpop_masks({', '.join(args)})"

    def _weight_code(self, weight_text):
        if not weight_text:
            return None, None, []
        m = re.match(
            r"^\s*(aweight|fweight|pweight|iweight|aw|fw|pw|iw)\s*=\s*(.+)\s*$",
            weight_text,
            re.DOTALL,
        )
        if not m:
            raise Unsupported(f"cannot parse weight [{weight_text}]")
        wtype, expr = m.group(1), m.group(2)
        notes = []
        norm = {
            "aw": "aw",
            "aweight": "aw",
            "fw": "fw",
            "fweight": "fw",
            "pw": "pw",
            "pweight": "pw",
            "iw": "pw",
            "iweight": "pw",
        }.get(wtype, "aw")
        if wtype in ("pw", "pweight", "iw", "iweight"):
            notes.append(f"# note: [{wtype}=...] pweight (Stata default robust VCE in regression commands)")
        return norm, self._expr(expr), notes

    def _check_options(self, options: dict, allowed: set, ignore=()):
        for name in options:
            if name not in allowed and name not in ignore:
                raise Unsupported(f"unsupported option {name}()")

    @staticmethod
    def _fmt_num_literal(v: float) -> str:
        if float(v).is_integer():
            return str(int(v))
        return repr(float(v))

    def _numlist_values(self, segment: str) -> list[str]:
        items = [it for it in re.split(r"[\s,]+", segment.strip()) if it]
        if not items:
            raise Unsupported("empty numlist")
        vals: list[str] = []
        for item in items:
            m = re.fullmatch(r"(-?[\d.]+)(?:\((\s*-?[\d.]+\s*)\))?/?(-?[\d.]+)", item)
            if m:
                start = float(m.group(1))
                step = abs(float(m.group(2))) if m.group(2) else 1.0
                end = float(m.group(3))
                if end < start:
                    step = -step
                v = start
                guard = 0
                while (step > 0 and v <= end + 1e-9) or (step < 0 and v >= end - 1e-9):
                    vals.append(self._fmt_num_literal(v))
                    v += step
                    guard += 1
                    if guard > 10000:
                        raise Unsupported("numlist too large")
                continue
            m2 = re.fullmatch(r"-?[\d.]+", item)
            if not m2:
                raise Unsupported(f"not a numlist item: {item!r}")
            vals.append(self._fmt_num_literal(float(item)))
        return vals

    def _split_ws_top(self, text: str) -> list[str]:
        """Split on whitespace at paren depth 0, respecting strings."""
        parts: list[str] = []
        i = 0
        start = None
        depth = 0
        n = len(text)
        while i < n:
            c = text[i]
            if c == '"' or text.startswith('`"', i):
                j = _skip_string(text, i)
                if start is None:
                    start = i
                i = j
                continue
            if c in "([":
                depth += 1
                if start is None:
                    start = i
                i += 1
                continue
            if c in ")]":
                depth = max(depth - 1, 0)
                i += 1
                continue
            if c.isspace() and depth == 0:
                if start is not None:
                    parts.append(text[start:i])
                    start = None
                i += 1
                continue
            if start is None:
                start = i
            i += 1
        if start is not None:
            parts.append(text[start:])
        return parts

    def _comma_segments(self, text: str) -> list[str]:
        toks = lex_statement(text)
        segs: list[str] = []
        start = 0
        for t in toks:
            if t_depth_is(t, 0) and t.value == ",":
                segs.append(text[start : t.start].strip())
                start = t.end
        segs.append(text[start:].strip())
        return segs

    # -- strings / filenames ------------------------------------------------

    @staticmethod
    def _decode_stata_string(tok: str) -> str:
        if tok.startswith('`"') and tok.endswith("\"'"):
            return tok[2:-2]
        if tok.startswith('"') and tok.endswith('"') and len(tok) >= 2:
            return tok[1:-1].replace('\\"', '"')
        return tok

    def _string_py(self, tok: str) -> str:
        content = self._decode_stata_string(tok)
        marker_re = re.compile(r"\{(__S\d+__)\}")
        if not any(m.group(1) in self.sentinels for m in marker_re.finditer(content)):
            return repr(content)
        parts = marker_re.split(content)
        out = []
        for part in parts:
            if part in self.sentinels:
                code = self.sentinels[part]
                if code.startswith(('f"', "f'")):
                    out.append("{" + code + "}")
                else:
                    out.append("{_strval(" + code + ")}")
            else:
                esc = (
                    part.replace("\\", "\\\\")
                    .replace('"', '\\"')
                    .replace("{", "{{")
                    .replace("}", "}}")
                )
                out.append(esc)
        return 'f"' + "".join(out) + '"'

    def _path_py(self, segment: str) -> str:
        segment = segment.strip()
        if not segment:
            raise Unsupported("missing filename")
        toks = lex_statement(segment)
        if len(toks) == 1 and toks[0].type == "STRING":
            return self._string_py(toks[0].value)
        if "__S" in segment:
            # build an f-string over the raw segment
            marker_re = re.compile(r"(__S\d+__)")
            parts: list[str] = []
            for part in marker_re.split(segment):
                if part in self.sentinels:
                    parts.append("{" + self.sentinels[part] + "}")
                else:
                    parts.append(part.replace("{", "{{").replace("}", "}}"))
            return 'f"' + "".join(parts).replace('"', '\\"') + '"'
        return repr(segment)

    def _opt_string(self, arg) -> str:
        if arg is True:
            raise Unsupported("option needs an argument")
        text = str(arg).strip()
        toks = lex_statement(text)
        if len(toks) == 1 and toks[0].type == "STRING":
            return self._decode_stata_string(toks[0].value)
        return text

    # -- expression translation ---------------------------------------------

    def _replace_bare_scalars(self, text: str) -> str:
        """Replace bare e(N)/r(mean)/_b[x]/_se[x] scalars with sentinels."""
        out: list[str] = []
        i = 0
        while i < len(text):
            if text[i] == '"' or text.startswith('`"', i):
                j = _skip_string(text, i)
                out.append(text[i:j])
                i = j
                continue
            prev_ok = i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")
            m = re.match(r"_(b|se)\[\s*([^\]]+?)\s*\]", text[i:])
            if m and prev_ok:
                fn = "_b_val" if m.group(1) == "b" else "_se_val"
                out.append(self._sentinel(f"{fn}({m.group(2).strip()!r})"))
                i += m.end()
                continue
            m = re.match(r"e\(\s*(\w+)\s*\)", text[i:])
            if m and prev_ok:
                key = m.group(1)
                code = (
                    "_e.get('N', _e.get('nobs', np.nan))"
                    if key == "N"
                    else f"_e.get({key!r}, _e.get({key.lower()!r}, np.nan))"
                )
                out.append(self._sentinel(code))
                i += m.end()
                continue
            m = re.match(r"r\(\s*(\w+)\s*\)", text[i:])
            if m and prev_ok:
                out.append(self._sentinel(f"_r.get({m.group(1).lower()!r}, np.nan)"))
                i += m.end()
                continue
            out.append(text[i])
            i += 1
        return "".join(out)

    def _expr(self, text: str) -> str:
        text = self._replace_bare_scalars(text.strip())
        if not text:
            raise Unsupported("empty expression")
        try:
            tree = parse_expr_tree(text)
        except Unsupported:
            raise
        except Exception as exc:
            raise Unsupported(f"cannot parse expression {text!r}: {exc}")
        return self._walk_expr(tree)

    def _name_py(self, name: str) -> str:
        if name in self.sentinels:
            return f"({self.sentinels[name]})"
        if "__S" in name:
            raise Unsupported(f"dynamic macro concatenated into name {name!r}")
        if name == "_n":
            return "_nser()"
        if name == "_N":
            return "len(df)"
        if name == "_pi":
            return "np.pi"
        if name == "_rc":
            return "_rc"
        return f"df[{name!r}]"

    @staticmethod
    def _unwrap_expr_node(node):
        while not isinstance(node, Token):
            ch = getattr(node, "children", None)
            if ch is not None and len(ch) == 1:
                node = ch[0]
                continue
            inner = [c for c in ch if not (isinstance(c, Token) and c.value in ("(", ")"))] if ch else []
            if len(inner) == 1:
                node = inner[0]
                continue
            break
        return node

    def _matrix_name_py(self, node) -> str:
        node = self._unwrap_expr_node(node)
        if isinstance(node, Token) and node.type == "NAME":
            v = node.value
            if v in self.sentinels:
                return f"({self.sentinels[v]})"
            if "__S" in v:
                raise Unsupported(f"dynamic matrix name {v!r}")
            return repr(v)
        raise Unsupported("matrix name argument must be a plain name")

    def _token_py(self, tok: Token) -> str:
        v = tok.value
        if tok.type == "NUMBER":
            if re.fullmatch(r"\d+", v):
                return v
            return repr(float(v))
        if tok.type == "MISSING":
            return "np.nan"
        if tok.type == "STRING":
            return self._string_py(v)
        if tok.type == "NAME":
            return self._name_py(v)
        if tok.type == "MACRO":
            content = v[1:-1].strip()
            kind, payload = self._resolve_macro(content)
            if kind == "str":
                # a literal macro in expr position: re-parse as expression
                return f"({self._expr(payload)})" if payload.strip() else "''"
            return f"({payload})"
        if tok.type == "GLOBALM":
            name = v[1:].strip("{}")
            if name in self.globals and self.globals[name][0] == "str":
                return f"({self._expr(self.globals[name][1])})"
            return f"_M.get({name!r}, '')"
        raise Unsupported(f"unsupported token {v!r} in expression")

    _OPS = {"+", "-", "*", "/", "^", "**", "&", "|", "==", "!=", ">=", "<=", ">", "<", "!", "~", ",", "(", ")"}

    def _walk_expr(self, node) -> str:
        if isinstance(node, Token):
            return self._token_py(node)
        data = node.data
        children = node.children
        if data == "expr":
            return self._walk_expr(children[0])
        if data in ("or_expr", "and_expr", "cmp_expr", "add_expr", "mul_expr"):
            operands: list[str] = []
            ops: list[str] = []
            for ch in children:
                if isinstance(ch, Token) and ch.value in self._OPS:
                    ops.append(ch.value)
                else:
                    operands.append(self._walk_expr(ch))
            if data == "or_expr":
                out = operands[0]
                for o in operands[1:]:
                    out = f"_or({out}, {o})"
                return out
            if data == "and_expr":
                out = operands[0]
                for o in operands[1:]:
                    out = f"_and({out}, {o})"
                return out
            if data == "cmp_expr":
                fnmap = {"==": "_eq", "!=": "_ne", ">": "_gt", "<": "_lt", ">=": "_ge", "<=": "_le"}
                out = operands[0]
                for op, o in zip(ops, operands[1:]):
                    out = f"{fnmap[op]}({out}, {o})"
                return out
            if data == "add_expr":
                out = operands[0]
                for op, o in zip(ops, operands[1:]):
                    out = f"(({out}) {'+' if op == '+' else '-'} ({o}))"
                return out
            # mul_expr
            out = operands[0]
            for op, o in zip(ops, operands[1:]):
                out = f"_div({out}, {o})" if op == "/" else f"(({out}) * ({o}))"
            return out
        if data == "pow_expr":
            operands = [self._walk_expr(ch) for ch in children if not (isinstance(ch, Token) and ch.value in self._OPS)]
            if len(operands) == 1:
                return operands[0]
            return f"_pow({operands[0]}, {operands[1]})"
        if data == "unary":
            if isinstance(children[0], Token) and children[0].value in ("-", "!", "~", "+"):
                op = children[0].value
                operand = self._walk_expr(children[1])
                if op == "-":
                    return f"(-({operand}))"
                if op == "+":
                    return f"({operand})"
                return f"_not({operand})"
            return self._walk_expr(children[0])
        if data == "atom":
            inner = [
                ch
                for ch in children
                if not (isinstance(ch, Token) and ch.value in ("(", ")"))
            ]
            return self._walk_expr(inner[0])
        if data == "func_call":
            return self._walk_func(children)
        raise Unsupported(f"unsupported expression node {data}")

    def _walk_func(self, children) -> str:
        fname = children[0].value.lower()
        if fname in ("colnumb", "rownumb", "rowsof", "colsof", "e", "r"):
            raw = [
                ch
                for ch in children[1:]
                if not (isinstance(ch, Token) and ch.value in (",", "(", ")"))
            ]
            if fname in ("e", "r"):
                raw = [self._unwrap_expr_node(c) for c in raw]
                if len(raw) != 1 or not (isinstance(raw[0], Token) and raw[0].type in ("NAME", "NUMBER")):
                    raise Unsupported(f"{fname}() needs one plain name")
                key = raw[0].value
                if fname == "e" and key in ("b", "V"):
                    return f"_e_matrix({key!r})"
                return f"_{fname}.get({key!r})"
            if fname in ("rowsof", "colsof"):
                if len(raw) != 1:
                    raise Unsupported(f"{fname}() needs one matrix name")
                return f"_{fname}({self._matrix_name_py(raw[0])})"
            if len(raw) != 2:
                raise Unsupported(f"{fname}() needs a matrix name and a column/row name")
            return f"_{fname}({self._matrix_name_py(raw[0])}, {self._walk_expr(raw[1])})"
        args = [
            self._walk_expr(ch)
            for ch in children[1:]
            if not (isinstance(ch, Token) and ch.value in (",", "(", ")"))
        ]
        simple = {
            "abs": ("_abs", 1),
            "exp": ("np.exp", 1),
            "ln": ("np.log", 1),
            "log": ("np.log", 1),
            "log10": ("np.log10", 1),
            "sqrt": ("np.sqrt", 1),
            "floor": ("np.floor", 1),
            "ceil": ("np.ceil", 1),
            "int": ("np.trunc", 1),
            "sin": ("_sin", 1),
            "cos": ("_cos", 1),
            "tan": ("_tan", 1),
            "asin": ("_asin", 1),
            "acos": ("_acos", 1),
            "atan": ("_atan", 1),
            "sinh": ("_sinh", 1),
            "cosh": ("_cosh", 1),
            "tanh": ("_tanh", 1),
            "sign": ("_sign", 1),
            "length": ("_strlen", 1),
            "ustrlen": ("_strlen", 1),
            "upper": ("_str_upper", 1),
            "lower": ("_str_lower", 1),
            "trim": ("_trim_stata", 1),
            "real": ("_real", 1),
        }
        if fname in simple:
            fn, n = simple[fname]
            if len(args) != n:
                raise Unsupported(f"{fname}() takes {n} argument(s) here")
            return f"{fn}({args[0]})"
        if fname == "round":
            if len(args) == 1:
                return f"_round_stata({args[0]})"
            if len(args) == 2:
                return f"_round_stata({args[0]}, {args[1]})"
            raise Unsupported("round() takes 1-2 arguments")
        if fname == "mod":
            if len(args) != 2:
                raise Unsupported("mod() takes 2 arguments")
            return f"_mod({args[0]}, {args[1]})"
        if fname == "cond":
            if len(args) != 3:
                raise Unsupported("cond() takes 3 arguments")
            return f"_cond({args[0]}, {args[1]}, {args[2]})"
        if fname in ("min", "max"):
            fn = "_rowmin" if fname == "min" else "_rowmax"
            return f"{fn}([{', '.join(args)}])"
        if fname == "missing":
            out = f"_is_missing_fn({args[0]})"
            for a in args[1:]:
                out = f"_or({out}, _is_missing_fn({a}))"
            return out
        if fname == "inrange":
            if len(args) != 3:
                raise Unsupported("inrange() takes 3 arguments")
            return f"_inrange({args[0]}, {args[1]}, {args[2]})"
        if fname == "inlist":
            if len(args) < 2:
                raise Unsupported("inlist() needs at least 2 arguments")
            return f"_inlist({args[0]}, [{', '.join(args[1:])}])"
        if fname == "substr":
            if len(args) == 2:
                return f"_substr({args[0]}, {args[1]})"
            if len(args) == 3:
                return f"_substr({args[0]}, {args[1]}, {args[2]})"
            raise Unsupported("substr() takes 2-3 arguments")
        if fname == "strpos":
            if len(args) != 2:
                raise Unsupported("strpos() takes 2 arguments")
            return f"_strpos({args[0]}, {args[1]})"
        if fname == "string":
            if len(args) != 1:
                raise Unsupported("string(x, fmt) with a format is not supported")
            return f"_stringify({args[0]})"
        if fname == "clip":
            if len(args) != 3:
                raise Unsupported("clip() takes 3 arguments")
            return f"_clip({args[0]}, {args[1]}, {args[2]})"
        raise Unsupported(f"unsupported function {fname}()")

    # -- dispatch ------------------------------------------------------------

    def _dispatch_simple(self, text: str, stmt: Statement, original: str = "") -> list[str]:
        text = text.strip()
        if not text:
            return []
        try:
            toks = lex_statement(text)
        except Exception as exc:
            raise Unsupported(f"cannot tokenize: {exc}")
        if not toks:
            return []
        cmd_raw = toks[0].value.lower()
        canonical = ALIASES.get(cmd_raw, cmd_raw)
        if not re.fullmatch(r"[a-z_][a-z0-9_]*", canonical):
            raise Unsupported(f"not a command: {cmd_raw!r}")
        method = getattr(self, f"cmd_{canonical}", None)
        if method is None and cmd_raw in self.programs:
            rest = text[toks[0].end :].strip()
            return self._call_program(cmd_raw, rest, stmt)
        if method is None:
            raise Unsupported(f"unsupported command '{cmd_raw}'")
        lines = method(text, toks, stmt)
        if canonical in (
            "merge", "append", "collapse", "reshape", "contract", "fillin", "joinby",
            "drop", "keep", "rename", "clear",
        ):
            self._known_columns = None
            self._known_labels = {}
        return lines

    # -- simple data commands -------------------------------------------------

    def cmd_clear(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        args = self._var_tokens(body)
        lines = ["df = pd.DataFrame()", "_last = None", "_e = {}"]
        if args and args[0] == "all":
            self.locals.clear()
            self.globals.clear()
            lines += ["_estimates.clear()", "_M.clear()", "_r.clear()", "_matrices.clear()", "_rc = 0"]
        elif args:
            raise Unsupported("clear with arguments other than 'all' is not supported")
        return lines

    def cmd_use(self, text, toks, stmt):
        body, options = self._check_opts(text, toks, {"clear"})
        # body: [varlist] [using] filename
        using_idx = None
        body_toks = lex_statement(body)
        for i, t in enumerate(body_toks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                using_idx = i
                break
        varlist: list[str] = []
        if using_idx is not None:
            varpart = body[: body_toks[using_idx].start].strip()
            filepart = body[body_toks[using_idx].end :].strip()
            if varpart:
                varlist = self._var_tokens(varpart)
                for v in varlist:
                    self._require_plain_var(v)
        else:
            filepart = body
        path_py = self._path_py(filepart)
        self._track_columns_for_path(self._static_path_str(filepart))
        if varlist:
            self._known_columns = [c for c in varlist if not self._known_columns or c in self._known_columns]
        colsel = f"[[{varlist!r}]]" if varlist else ""
        return [
            f"df = pd.read_stata(_stata_path({path_py}), convert_categoricals=False){colsel}.reset_index(drop=True)"
        ]

    def cmd_save(self, text, toks, stmt):
        return self._save_impl(text, toks, version=None)

    def cmd_saveold(self, text, toks, stmt):
        return self._save_impl(text, toks, version=104)

    def _save_impl(self, text, toks, version):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"replace", "traditional", "oldformat", "dta", "version"})
        if "version" in options:
            raise Unsupported("save, version() is not supported")
        path_py = self._path_py(body)
        if version:
            return [f"df.to_stata(_stata_path({path_py}), version={version})"]
        return [f"df.to_stata(_stata_path({path_py}))"]

    def _check_opts(self, text, toks, allowed, ignore=()):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, allowed, ignore)
        return body, options

    def cmd_import(self, text, toks, stmt):
        words = self._var_tokens(text[toks[0].end : toks[1].end if len(toks) > 1 else len(text)])
        first = words[0].lower() if words else ""
        body, options = self._body_and_options(text, toks)
        if first == "excel":
            return self._import_excel(body, options)
        if first != "delimited":
            raise Unsupported(f"import {first} is not supported (delimited/excel only)")
        return self._import_delimited(body, options)

    def _import_delimited(self, body: str, options: dict):
        self._check_options(
            options,
            {"varnames", "stringcols", "numericcols", "delimiter", "case", "clear", "encoding", "allnumeric", "charset"},
        )
        if "allnumeric" in options:
            raise Unsupported("import delimited, allnumeric is not supported")
        if "charset" in options:
            raise Unsupported("import delimited, charset() is not supported")
        encoding = options.get("encoding")
        if encoding and str(encoding).lower() not in ("utf-8", "utf8"):
            raise Unsupported("import delimited with non-UTF-8 encoding is not supported")
        varnames = options.get("varnames", True)
        varnames_i = 1
        if varnames is not True:
            try:
                varnames_i = int(str(varnames).strip())
            except ValueError:
                raise Unsupported("import delimited varnames() must be a literal 0 or 1")
        stringcols: list[str] = []
        if "stringcols" in options:
            stringcols = self._var_tokens(str(options["stringcols"]))
        delimiter = None
        if "delimiter" in options:
            delimiter = self._opt_string(options["delimiter"])
            if delimiter == r"\t" or delimiter.lower() == "tab":
                delimiter = "\t"
        lowercase = True
        if "case" in options:
            case = str(options["case"]).strip().lower()
            if case == "preserve":
                lowercase = False
            elif case != "lower":
                raise Unsupported("import delimited case() must be preserve or lower")
        filepart = body.strip()
        # drop leading 'delimited'/'using'
        toks = lex_statement(filepart)
        while toks and toks[0].type == "NAME" and toks[0].value in ("delimited", "using"):
            filepart = filepart[toks[0].end :].strip()
            toks = lex_statement(filepart)
        path_py = self._path_py(filepart)
        self._track_columns_for_path(self._static_path_str(filepart), lowercase=lowercase)
        return [
            f"df = _import_delimited(_stata_path({path_py}), delimiter={delimiter!r}, "
            f"varnames={varnames_i}, stringcols={stringcols!r}, lowercase={lowercase})"
        ]

    def _import_excel(self, body: str, options: dict):
        self._check_options(options, {"sheet", "firstrow", "cellrange", "allstring", "clear", "case", "locale"})
        if "cellrange" in options:
            raise Unsupported("import excel cellrange() is not supported")
        filepart = body.strip()
        toks = lex_statement(filepart)
        while toks and toks[0].type == "NAME" and toks[0].value in ("excel", "using"):
            filepart = filepart[toks[0].end :].strip()
            toks = lex_statement(filepart)
        path_py = self._path_py(filepart)
        sheet = 0
        if "sheet" in options:
            raw = str(options["sheet"]).strip()
            stoks = lex_statement(raw)
            if len(stoks) == 1 and stoks[0].type == "STRING":
                sheet = self._decode_stata_string(stoks[0].value)
            else:
                try:
                    sheet = int(raw)
                except ValueError:
                    sheet = raw
        firstrow = "firstrow" in options
        lines = [
            f"df = pd.read_excel(_stata_path({path_py}), sheet_name={sheet!r}, header={0 if firstrow else None})"
        ]
        if firstrow:
            lines.append("df.columns = _sanitize_names(list(df.columns))")
        lines.append("df = df.reset_index(drop=True)")
        return lines

    def cmd_export(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        btoks = lex_statement(body)
        kind = btoks[0].value.lower() if btoks else ""
        if kind != "delimited":
            raise Unsupported("only export delimited is supported")
        rest = body[btoks[0].end :].strip()
        using_idx = None
        rtoks = lex_statement(rest)
        for i, t in enumerate(rtoks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                using_idx = i
                break
        varlist: list[str] = []
        if using_idx is not None:
            varpart = rest[: rtoks[using_idx].start].strip()
            filepart = rest[rtoks[using_idx].end :].strip()
            if varpart:
                varlist = self._var_tokens(varpart)
        else:
            filepart = rest
        self._check_options(options, {"replace", "delimiter", "quote"})
        delim = "\t" if str(options.get("delimiter", ",")).lower() in ("tab", r"\t") else str(options.get("delimiter", ","))
        if len(delim) != 1:
            delim = self._opt_string(options.get("delimiter")) if "delimiter" in options else ","
        path_py = self._path_py(filepart)
        expr = "df" + (f"[{varlist!r}]" if varlist else "")
        return [f"{expr}.to_csv(_stata_path({path_py}), sep={delim!r}, index=False)"]

    # -- graphs --------------------------------------------------------------

    def _graph_check_options(self, options, allowed):
        for name in options:
            if name in allowed or name in _GRAPH_DISPLAY_OPTIONS:
                continue
            raise Unsupported(f"graph option {name}() is not supported")

    def _graph_expr_option(self, options, name):
        val = options[name]
        if val is True or not str(val).strip():
            raise Unsupported(f"graph option {name}() needs a numeric argument")
        return self._expr(str(val))

    def _twoway_plot_impl(self, kind, rest, options):
        kind = kind.lower()
        if kind not in ("scatter", "line", "connected", "bar"):
            raise Unsupported(f"twoway {kind} is not supported")
        qual = self._split_qualifiers(rest)
        if qual["weight"]:
            raise Unsupported(f"twoway {kind} with weights is not supported")
        vars_ = self._var_tokens(qual["main"]) if qual["main"].strip() else []
        if len(vars_) != 2:
            raise Unsupported(f"twoway {kind} requires exactly one y variable and one x variable")
        for v in vars_:
            self._require_plain_var(v)
        allowed = set()
        if kind in ("line", "connected"):
            allowed = {"sort", "cmissing"}
        elif kind == "bar":
            allowed = {"vertical", "horizontal", "base", "barwidth", "baroffset"}
        self._graph_check_options(options, allowed)
        kwargs = []
        mask = self._mask_code(qual)
        if mask:
            kwargs.append(f"mask={mask}")
        if kind in ("line", "connected"):
            sort_flag = False
            if "sort" in options:
                if options["sort"] is not True:
                    raise Unsupported("twoway sort(varlist) is not supported")
                sort_flag = True
            cmissing_flag = True
            if "cmissing" in options:
                val = options["cmissing"]
                if not isinstance(val, str) or val.strip().lower() not in ("y", "n"):
                    raise Unsupported("twoway cmissing() must be y or n")
                cmissing_flag = val.strip().lower() == "y"
            kwargs += [f"sort={sort_flag!r}", f"cmissing={cmissing_flag!r}"]
        if kind == "bar":
            if "vertical" in options and options["vertical"] is not True:
                raise Unsupported("twoway bar vertical takes no argument")
            if "horizontal" in options and options["horizontal"] is not True:
                raise Unsupported("twoway bar horizontal takes no argument")
            if "vertical" in options and "horizontal" in options:
                raise Unsupported("twoway bar vertical and horizontal conflict")
            if "base" in options:
                kwargs.append(f"base=({self._graph_expr_option(options, 'base')})")
            if "barwidth" in options:
                kwargs.append(f"barwidth=({self._graph_expr_option(options, 'barwidth')})")
            if "baroffset" in options:
                kwargs.append(f"baroffset=({self._graph_expr_option(options, 'baroffset')})")
            kwargs.append(f"horizontal={'horizontal' in options!r}")
        tail = ", " + ", ".join(kwargs) if kwargs else ""
        return [f"_graph_twoway({kind!r}, {vars_[0]!r}, {vars_[1]!r}{tail})"]

    def cmd_twoway(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        btoks = lex_statement(body)
        if not btoks:
            raise Unsupported("twoway needs a plottype")
        kind = btoks[0].value.lower()
        rest = body[btoks[0].end:].strip()
        return self._twoway_plot_impl(kind, rest, options)

    def cmd_scatter(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        return self._twoway_plot_impl("scatter", body, options)

    def cmd_line(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        return self._twoway_plot_impl("line", body, options)

    def _graph_export_impl(self, rest, options):
        self._check_options(options, {"replace"})
        if not rest.strip():
            raise Unsupported("graph export needs a filename")
        path_py = self._path_py(rest)
        static = self._static_path_str(rest)
        if static is not None:
            ext = Path(static).suffix.lower()
            if ext not in (".png", ".pdf", ".svg"):
                raise Unsupported(
                    f"graph export {ext or 'filename without suffix'} is not supported (png/pdf/svg only)"
                )
        return [f"_graph_export({path_py}, replace={'replace' in options!r})"]

    def cmd_graph(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        btoks = lex_statement(body)
        if not btoks:
            raise Unsupported("graph needs a subcommand")
        sub = btoks[0].value.lower()
        rest = body[btoks[0].end:].strip()
        if sub == "twoway":
            tt = lex_statement(rest)
            if not tt:
                raise Unsupported("graph twoway needs a plottype")
            kind = tt[0].value.lower()
            return self._twoway_plot_impl(kind, rest[tt[0].end:].strip(), options)
        if sub == "export":
            return self._graph_export_impl(rest, options)
        raise Unsupported(f"graph {sub} is not supported")

    def cmd_coefplot(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._graph_check_options(options, set())
        names = self._var_tokens(body) if body.strip() else []
        if names:
            entries = []
            for nm in names:
                self._require_plain_var(nm)
                if nm not in self.stored_estimates:
                    raise Unsupported(f"coefplot: estimates {nm!r} are not stored")
                entries.append(f"({nm!r}, _estimates[{nm!r}])")
            return [f"_graph_coefplot([{', '.join(entries)}])"]
        return ["_graph_coefplot([('', _last)])"]

    def cmd_marginsplot(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if body.strip():
            raise Unsupported("marginsplot arguments are not supported")
        self._graph_check_options(options, set())
        return ["_graph_marginsplot()"]

    def cmd_histogram(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        qual = self._split_qualifiers(body)
        if qual["weight"]:
            raise Unsupported("histogram with weights is not supported")
        vars_ = self._var_tokens(qual["main"]) if qual["main"].strip() else []
        if len(vars_) != 1:
            raise Unsupported("histogram requires exactly one variable")
        v = vars_[0]
        self._require_plain_var(v)
        allowed = {"bins", "bin", "width", "start", "density", "fraction", "frequency", "freq", "percent"}
        self._graph_check_options(options, allowed)
        if ("bins" in options or "bin" in options) and "width" in options:
            raise Unsupported("histogram bins() and width() are alternatives")
        if "bins" in options and "bin" in options:
            raise Unsupported("histogram bins() specified twice")
        scales = [k for k in ("density", "fraction", "frequency", "freq", "percent") if k in options]
        if len(scales) > 1:
            raise Unsupported("histogram scale options conflict")
        scale = "density"
        if scales:
            sc = scales[0]
            if options[sc] is not True:
                raise Unsupported(f"histogram {sc} takes no argument")
            scale = "frequency" if sc in ("frequency", "freq") else sc
        kwargs = []
        mask = self._mask_code(qual)
        if mask:
            kwargs.append(f"mask={mask}")
        if "bins" in options:
            kwargs.append(f"bins=({self._graph_expr_option(options, 'bins')})")
        elif "bin" in options:
            kwargs.append(f"bins=({self._graph_expr_option(options, 'bin')})")
        if "width" in options:
            kwargs.append(f"width=({self._graph_expr_option(options, 'width')})")
        if "start" in options:
            kwargs.append(f"start=({self._graph_expr_option(options, 'start')})")
        kwargs.append(f"scale={scale!r}")
        return [f"_graph_histogram({v!r}, " + ", ".join(kwargs) + ")"]

    # -- putexcel -------------------------------------------------------------

    @staticmethod
    def _putexcel_col_num(letters: str) -> int:
        n = 0
        for ch in letters.upper():
            n = n * 26 + (ord(ch) - 64)
        return n

    def _putexcel_validate_cell(self, cell: str) -> str:
        m = re.fullmatch(r"([A-Za-z]{1,3})([0-9]+)", cell)
        if not m:
            raise Unsupported(f"putexcel cell {cell!r} is not supported (use A1 notation)")
        col = self._putexcel_col_num(m.group(1))
        row = int(m.group(2))
        if col < 1 or col > 16384 or row < 1 or row > 1048576:
            raise Unsupported(f"putexcel cell {cell!r} is outside Excel .xlsx bounds")
        return cell.upper()

    def _putexcel_cellref(self, toks, i):
        t = toks[i]
        if t.depth != 0 or t.type != "NAME" or not re.fullmatch(r"[A-Za-z]{1,3}[0-9]+", t.value):
            return None
        cell1 = self._putexcel_validate_cell(t.value)
        ref = cell1
        end_idx = i
        if (
            i + 2 < len(toks)
            and toks[i + 1].depth == 0
            and toks[i + 1].value == ":"
            and toks[i + 2].depth == 0
            and toks[i + 2].type == "NAME"
            and re.fullmatch(r"[A-Za-z]{1,3}[0-9]+", toks[i + 2].value)
        ):
            cell2 = self._putexcel_validate_cell(toks[i + 2].value)
            m1 = re.fullmatch(r"([A-Za-z]{1,3})([0-9]+)", cell1)
            m2 = re.fullmatch(r"([A-Za-z]{1,3})([0-9]+)", cell2)
            c1, r1 = self._putexcel_col_num(m1.group(1)), int(m1.group(2))
            c2, r2 = self._putexcel_col_num(m2.group(1)), int(m2.group(2))
            if c1 > c2 or r1 > r2:
                raise Unsupported(f"putexcel invalid cell range {cell1}:{cell2}")
            ref = f"{cell1}:{cell2}"
            end_idx = i + 2
        return ref, end_idx

    def _putexcel_value_py(self, expr_text: str) -> str:
        toks = lex_statement(expr_text)
        if not toks:
            raise Unsupported("putexcel: missing expression")
        first = toks[0]
        if first.type == "NAME":
            low = first.value.lower()
            special = {
                "matrix", "mat", "matr", "matri",
                "image", "picture", "pic", "pict", "pictu", "pictur",
                "formula", "form", "formu", "formul",
            }
            if low in special and len(toks) > 1 and toks[1].value == "(":
                raise Unsupported(f"putexcel {low}() output is not supported")
            if low == "etable":
                raise Unsupported("putexcel etable output is not supported")
            if low in ("e*", "r*") or _PUTEXCEL_RESULTSET_RE.match(low):
                raise Unsupported("putexcel returned-results export is not supported")
            if low in ("e", "r") and len(toks) > 1 and toks[1].value == "*" and toks[1].start == first.end:
                raise Unsupported("putexcel returned-results export is not supported")
        return self._expr(expr_text)

    def _putexcel_parse_specs(self, body: str):
        toks = lex_statement(body)
        for t in toks:
            if t.depth == 0 and t.type == "NAME" and t.value.lower() == "using":
                raise Unsupported("putexcel using syntax is not supported (use putexcel set)")
        headers = []
        i = 0
        while i < len(toks):
            t = toks[i]
            if t.depth == 0 and t.type == "NAME" and re.fullmatch(r"[A-Za-z]{1,3}[0-9]+", t.value):
                parsed = self._putexcel_cellref(toks, i)
                if parsed:
                    ref, end_idx = parsed
                    nxt = end_idx + 1
                    if nxt < len(toks) and toks[nxt].depth == 0 and toks[nxt].type == "EQUAL":
                        headers.append((t.start, ref, toks[nxt].end))
                        i = nxt + 1
                        continue
            i += 1
        if headers:
            if body[: headers[0][0]].strip():
                raise Unsupported("putexcel: unexpected text before first cell")
            specs = []
            for k, (_start, ref, expr_start) in enumerate(headers):
                expr_end = headers[k + 1][0] if k + 1 < len(headers) else len(body)
                expr_text = body[expr_start:expr_end].strip()
                if not expr_text:
                    raise Unsupported(f"putexcel {ref}: missing expression")
                specs.append((ref, self._putexcel_value_py(expr_text)))
            return specs, None
        if toks:
            parsed = self._putexcel_cellref(toks, 0)
            if parsed and parsed[1] == len(toks) - 1:
                return [], parsed[0]
        raise Unsupported("putexcel expects `set filename` or `A1 = expression`")

    def _putexcel_nformat(self, arg) -> str:
        if arg is True:
            raise Unsupported("putexcel nformat() needs an argument")
        raw = str(arg).strip()
        if not raw:
            raise Unsupported("putexcel nformat() needs an argument")
        if "__S" in raw:
            raise Unsupported("putexcel dynamic nformat() macro is not supported")
        toks = lex_statement(raw)
        if len(toks) == 1 and toks[0].type == "STRING":
            content = self._decode_stata_string(toks[0].value)
            if "__S" in content:
                raise Unsupported("putexcel dynamic nformat() macro is not supported")
            return content
        if " " in raw or any(t.type == "STRING" for t in toks):
            raise Unsupported(f"putexcel nformat({raw}) is not supported")
        key = raw.lower()
        if key in _PUTEXCEL_NFORMATS:
            return _PUTEXCEL_NFORMATS[key]
        if re.search(r"[0#?%.,;@]", raw) and re.fullmatch(r"[\w#?%.,;@\-\[\]$()\\]+", raw):
            return raw
        raise Unsupported(f"putexcel nformat({raw}) is not supported")

    def _putexcel_fmt(self, options: dict) -> dict:
        allowed = {
            "nformat", "bold", "nobold", "italic", "noitalic", "underline", "nounderline",
            "strikeout", "nostrikeout", "txtwrap", "notxtwrap", "left", "hcenter", "right",
            "top", "vcenter", "bottom", "merge",
        }
        self._check_options(options, allowed)
        flags = {
            "bold", "nobold", "italic", "noitalic", "underline", "nounderline",
            "strikeout", "nostrikeout", "txtwrap", "notxtwrap",
            "left", "hcenter", "right", "top", "vcenter", "bottom", "merge",
        }
        for name, val in options.items():
            if name in flags and val is not True:
                raise Unsupported(f"putexcel option {name} takes no argument")
        for a, b in (
            ("bold", "nobold"), ("italic", "noitalic"), ("underline", "nounderline"),
            ("strikeout", "nostrikeout"), ("txtwrap", "notxtwrap"),
        ):
            if a in options and b in options:
                raise Unsupported(f"putexcel options {a} and {b} conflict")
        if sum(k in options for k in ("left", "hcenter", "right")) > 1:
            raise Unsupported("putexcel horizontal alignment options conflict")
        if sum(k in options for k in ("top", "vcenter", "bottom")) > 1:
            raise Unsupported("putexcel vertical alignment options conflict")
        fmt: dict = {}
        if "nformat" in options:
            fmt["nformat"] = self._putexcel_nformat(options["nformat"])
        if "bold" in options:
            fmt["bold"] = True
        if "nobold" in options:
            fmt["bold"] = False
        if "italic" in options:
            fmt["italic"] = True
        if "noitalic" in options:
            fmt["italic"] = False
        if "underline" in options:
            fmt["underline"] = "single"
        if "nounderline" in options:
            fmt["underline"] = None
        if "strikeout" in options:
            fmt["strike"] = True
        if "nostrikeout" in options:
            fmt["strike"] = False
        if "txtwrap" in options:
            fmt["wrap_text"] = True
        if "notxtwrap" in options:
            fmt["wrap_text"] = False
        for opt, val in (("left", "left"), ("hcenter", "center"), ("right", "right")):
            if opt in options:
                fmt["horizontal"] = val
        for opt, val in (("top", "top"), ("vcenter", "center"), ("bottom", "bottom")):
            if opt in options:
                fmt["vertical"] = val
        if "merge" in options:
            fmt["merge"] = True
        return fmt

    def _putexcel_set(self, body: str, options: dict):
        self._check_options(options, {"sheet", "modify", "replace"})
        if "modify" in options and "replace" in options:
            raise Unsupported("putexcel set: modify and replace are mutually exclusive")
        btoks = lex_statement(body)
        if not btoks or btoks[0].value.lower() != "set":
            raise Unsupported("putexcel set expects a filename")
        filepart = body[btoks[0].end:].strip()
        if not filepart:
            raise Unsupported("putexcel set needs a filename")
        static_path = self._static_path_str(filepart)
        if static_path and static_path.lower().endswith(".xls"):
            raise Unsupported("putexcel .xls files are not supported (use .xlsx)")
        path_py = self._path_py(filepart)
        sheet_py = None
        sheet_replace = False
        if "sheet" in options:
            arg = options["sheet"]
            if arg is True:
                raise Unsupported("putexcel sheet() needs a sheet name")
            arg_s = str(arg)
            if "__S" in arg_s:
                raise Unsupported("putexcel dynamic sheet() macro is not supported")
            parts = [p for p in self._comma_segments(arg_s) if p]
            if not parts:
                raise Unsupported("putexcel sheet() needs a sheet name")
            name_raw = parts[0]
            name_toks = lex_statement(name_raw)
            if len(name_toks) == 1 and name_toks[0].type == "STRING":
                sheet_py = self._string_py(name_toks[0].value)
            elif len(name_toks) == 1 and name_toks[0].type == "NAME" and "__S" not in name_raw:
                sheet_py = repr(name_raw)
            else:
                raise Unsupported("putexcel sheet() requires a literal sheet name")
            for extra in parts[1:]:
                if extra.lower() == "replace":
                    sheet_replace = True
                else:
                    raise Unsupported(f"putexcel sheet() argument {extra!r} is not supported")
        return [
            f"_putexcel_set({path_py}, sheet={sheet_py}, modify={'modify' in options!r}, "
            f"replace={'replace' in options!r}, sheet_replace={sheet_replace!r})"
        ]

    def cmd_putexcel(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if not body.strip():
            raise Unsupported("putexcel requires a subcommand or cell specification")
        btoks = lex_statement(body)
        first = btoks[0].value.lower()
        if first == "set":
            return self._putexcel_set(body, options)
        if first in ("using", "save", "describe", "clear", "close"):
            raise Unsupported(f"putexcel {first} is not supported")
        fmt = self._putexcel_fmt(options)
        assignments, fmt_only = self._putexcel_parse_specs(body)
        if fmt_only is not None:
            if not fmt:
                raise Unsupported("putexcel format-only command needs a format option")
            if fmt.get("merge") and ":" not in fmt_only:
                raise Unsupported("putexcel merge requires a cell range")
            return [f"_putexcel_format({fmt_only!r}, fmt={fmt!r})"]
        if not assignments:
            raise Unsupported("putexcel expects `A1 = expression` or a format-only cell range")
        if fmt.get("merge"):
            for ref, _ in assignments:
                if ":" not in ref:
                    raise Unsupported("putexcel merge requires a cell range for every output cell")
        specs_src = ", ".join(f"({ref!r}, ({py}))" for ref, py in assignments)
        if fmt:
            return [f"_putexcel_write([{specs_src}], fmt={fmt!r})"]
        return [f"_putexcel_write([{specs_src}])"]

    # -- putdocx / putpdf ------------------------------------------------------

    def _put_run_fmt(self, cmd: str, options: dict) -> dict:
        self._check_options(options, {"bold", "italic", "underline"})
        fmt = {}
        for name, val in options.items():
            if val is not True:
                raise Unsupported(f"{cmd} option {name} takes no argument")
            fmt[name] = True
        return fmt

    def _put_paren_content(self, cmd: str, text: str) -> str:
        s = text.strip()
        toks = lex_statement(s)
        if (
            len(toks) < 3
            or toks[0].type != "LPAR"
            or toks[0].depth != 0
            or toks[-1].type != "RPAR"
            or toks[-1].depth != 0
            or toks[0].start != 0
            or toks[-1].end != len(s)
        ):
            raise Unsupported(f"{cmd} expects a single parenthesized (...) content")
        for t in toks[1:-1]:
            if t.depth == 0 and t.type in ("LPAR", "RPAR"):
                raise Unsupported(f"{cmd} expects a single parenthesized (...) content")
        inner = s[toks[0].end : toks[-1].start].strip()
        if not inner:
            raise Unsupported(f"{cmd}: empty (...) content")
        return inner

    def _put_table_cmd(self, cmd: str, rprefix: str, rest: str, options: dict) -> list[str]:
        if not rest:
            raise Unsupported(f"{cmd} table needs a table specification")
        toks = lex_statement(rest)
        eq_idx = self._find_top(toks, "=", 0)
        if eq_idx is None:
            raise Unsupported(f"{cmd} table expects `name = (rows, cols)` or `name(i,j) = (contents)`")
        lhs = rest[: toks[eq_idx].start].strip()
        rhs = rest[toks[eq_idx].end :].strip()
        mcell = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", lhs)
        if mcell:
            fmt = self._put_run_fmt(cmd, options)
            name = mcell.group(1)
            row, col = int(mcell.group(2)), int(mcell.group(3))
            if row < 1 or col < 1:
                raise Unsupported(f"{cmd} table cell indices start at 1")
            inner = self._put_paren_content(cmd, rhs)
            expr = self._expr(inner)
            return [f"{rprefix}_table_cell({name!r}, {row}, {col}, ({expr}), fmt={fmt!r})"]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", lhs):
            raise Unsupported(f"{cmd} table has an unsupported table name")
        if options:
            raise Unsupported(f"{cmd} table creation options are not supported")
        inner = self._put_paren_content(cmd, rhs)
        parts = self._comma_segments(inner)
        if len(parts) != 2:
            raise Unsupported(f"{cmd} table dimensions must be (rows, cols)")
        dims = []
        for part in parts:
            if not re.fullmatch(r"\d+", part.strip()) or int(part) < 1:
                raise Unsupported(f"{cmd} table dimensions must be positive integer literals")
            dims.append(int(part))
        return [f"{rprefix}_table({lhs!r}, {dims[0]}, {dims[1]})"]

    def _put_office_cmd(self, cmd: str, rprefix: str, ext: str, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if not body.strip():
            raise Unsupported(f"{cmd} requires a subcommand")
        btoks = lex_statement(body)
        if btoks[0].type != "NAME":
            raise Unsupported(f"{cmd} requires a subcommand")
        sub = btoks[0].value.lower()
        rest = body[btoks[0].end :].strip()
        if sub == "clear":
            if rest or options:
                raise Unsupported(f"{cmd} clear takes no arguments")
            return [f"{rprefix}_clear()"]
        if sub == "begin":
            if rest or options:
                raise Unsupported(f"{cmd} begin options are not supported")
            return [f"{rprefix}_begin()"]
        if sub == "paragraph":
            if rest or options:
                raise Unsupported(f"{cmd} paragraph options are not supported")
            return [f"{rprefix}_paragraph()"]
        if sub == "text":
            fmt = self._put_run_fmt(cmd, options)
            inner = self._put_paren_content(cmd, rest)
            return [f"{rprefix}_text(({self._expr(inner)}), fmt={fmt!r})"]
        if sub == "table":
            return self._put_table_cmd(cmd, rprefix, rest, options)
        if sub == "save":
            self._check_options(options, {"replace"})
            if "replace" in options and options["replace"] is not True:
                raise Unsupported(f"{cmd} save replace takes no argument")
            if not rest:
                raise Unsupported(f"{cmd} save needs a filename")
            static = self._static_path_str(rest)
            if static is not None:
                sext = Path(static).suffix.lower()
                if sext not in ("", ext):
                    raise Unsupported(f"{cmd} save {sext} is not supported ({ext} only)")
            path_py = self._path_py(rest)
            return [f"{rprefix}_save({path_py}, replace={'replace' in options!r})"]
        raise Unsupported(f"{cmd} {sub} is not supported")

    def cmd_putdocx(self, text, toks, stmt):
        return self._put_office_cmd("putdocx", "_putdocx", ".docx", text, toks, stmt)

    def cmd_putpdf(self, text, toks, stmt):
        return self._put_office_cmd("putpdf", "_putpdf", ".pdf", text, toks, stmt)

    def cmd_cd(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("cd with options is not supported")
        if not body:
            return ["_cd('')"]
        return [f"_cd({self._path_py(body)})"]

    def _gen_replace(self, text, toks, stmt, is_replace: bool):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("gen/replace with options is not supported")
        btoks = lex_statement(body)
        eq = self._find_top(btoks, "=", 0)
        if eq is None:
            raise Unsupported("gen/replace needs `var = expr`")
        target = body[: btoks[eq].start].strip()
        self._require_plain_var(target)
        rhs = body[btoks[eq].end :]
        qual = self._split_qualifiers(rhs)
        if qual["weight"]:
            raise Unsupported("gen/replace does not take weights")
        expr_py = self._expr(qual["main"])
        mask = self._mask_code(qual)
        if mask:
            return [f"_gen_assign({target!r}, ({expr_py}), {mask})"]
        return [f"_gen_assign({target!r}, ({expr_py}))"]

    def cmd_generate(self, text, toks, stmt):
        return self._gen_replace(text, toks, stmt, False)

    def cmd_replace(self, text, toks, stmt):
        return self._gen_replace(text, toks, stmt, True)

    def cmd_egen(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"by", "missing", "label", "meanonly"})
        if "label" in options or "meanonly" in options:
            raise Unsupported("egen label/meanonly options are not supported")
        btoks = lex_statement(body)
        eq = self._find_top(btoks, "=", 0)
        if eq is None:
            raise Unsupported("egen needs `newvar = func(...)`")
        target = body[: btoks[eq].start].strip()
        self._require_plain_var(target)
        rhs = body[btoks[eq].end :]
        qual = self._split_qualifiers(rhs)
        if qual["weight"]:
            raise Unsupported("egen with weights is not supported")
        main = qual["main"].strip()
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\((.*)\)\s*$", main, re.DOTALL)
        if not m:
            raise Unsupported("egen RHS must be a function call")
        func = m.group(1).lower()
        arg_text = m.group(2).strip()
        byvars: list[str] = []
        if "by" in options:
            byvars = self._var_tokens(str(options["by"]))
            for v in byvars:
                self._require_plain_var(v)
        mask = self._mask_code(qual)
        lines: list[str] = []
        row_funcs = {
            "rowmean": "mean(axis=1)",
            "rowsum": "sum(axis=1, min_count=len)",
            "rowtotal": "sum(axis=1)",
            "rowmin": "min(axis=1)",
            "rowmax": "max(axis=1)",
        }
        if func in row_funcs or func in ("rowmiss", "rowcount"):
            if byvars:
                raise Unsupported("row* egen functions do not take by()")
            vars_ = self._var_tokens(arg_text)
            for v in vars_:
                self._require_plain_var(v)
            if func == "rowmiss":
                code = f"df[{vars_!r}].isna().sum(axis=1)"
            elif func == "rowcount":
                code = f"df[{vars_!r}].notna().sum(axis=1)"
            elif func == "rowsum":
                code = f"df[{vars_!r}].sum(axis=1, min_count={len(vars_)})"
            else:
                code = f"df[{vars_!r}].{row_funcs[func]}"
            lines.append(f"_gen_assign({target!r}, ({code}), {mask})" if mask else f"_gen_assign({target!r}, ({code}))")
            return lines
        if func == "group":
            vars_ = self._var_tokens(arg_text)
            for v in vars_:
                self._require_plain_var(v)
            lines.append(
                f"_gen_assign({target!r}, _egen_group(df, {vars_!r}, {mask}))"
                if mask
                else f"_gen_assign({target!r}, _egen_group(df, {vars_!r}))"
            )
            return lines
        if func == "tag":
            vars_ = self._var_tokens(arg_text)
            if len(vars_) != 1:
                raise Unsupported("egen tag() takes one variable")
            self._require_plain_var(vars_[0])
            lines.append(
                f"_gen_assign({target!r}, _egen_tag(df, {vars_[0]!r}, {mask}))"
                if mask
                else f"_gen_assign({target!r}, _egen_tag(df, {vars_[0]!r}))"
            )
            return lines
        if func in ("mean", "sum", "total", "count", "min", "max", "median", "pctile", "rank"):
            expr_py = self._expr(arg_text) if func != "pctile" else None
            pct_p = None
            if func == "pctile":
                segs = self._comma_segments(arg_text)
                if len(segs) != 2:
                    raise Unsupported("pctile() needs (var, p)")
                expr_py = self._expr(segs[0])
                pct_p = self._expr(segs[1])
            lines.append(f"_v = ({expr_py})")
            if mask:
                lines.append(f"_v = _v.where({mask})")
            if byvars:
                gb = f"_v.groupby([df[{v!r}] for v in {byvars!r}], dropna=False)"
                if func == "mean":
                    code = f"{gb}.transform('mean')"
                elif func in ("sum", "total"):
                    code = f"{gb}.transform('sum')"
                elif func == "count":
                    code = f"{gb}.transform('count')"
                elif func == "min":
                    code = f"{gb}.transform('min')"
                elif func == "max":
                    code = f"{gb}.transform('max')"
                elif func == "median":
                    code = f"{gb}.transform('median')"
                elif func == "rank":
                    code = f"{gb}.rank()"
                else:  # pctile
                    code = f"{gb}.transform(lambda _s: _s.quantile(({pct_p})))"
                    # quantile expects 0-1; Stata pctile p is 0-100 -> handled below
                    code = f"{gb}.transform(lambda _s: _s.quantile(({pct_p}) / 100.0))"
            else:
                if func == "mean":
                    code = "_v.mean()"
                elif func in ("sum", "total"):
                    code = "_v.sum()"
                elif func == "count":
                    code = "_v.count()"
                elif func == "min":
                    code = "_v.min()"
                elif func == "max":
                    code = "_v.max()"
                elif func == "median":
                    code = "_v.median()"
                elif func == "rank":
                    code = "_v.rank()"
                else:
                    code = f"_v.quantile(({pct_p}) / 100.0)"
            lines.append(f"_gen_assign({target!r}, ({code}))")
            return lines
        raise Unsupported(f"unsupported egen function {func}()")

    def _subset_vars_or_rows(self, text, toks, cmd: str) -> list[str]:
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported(f"{cmd} with options is not supported")
        qual = self._split_qualifiers(body)
        vars_ = self._var_tokens(qual["main"]) if qual["main"] else []
        has_qual = bool(qual["if"] or qual["in"])
        if qual["weight"]:
            raise Unsupported(f"{cmd} with weights is not supported")
        if vars_ and has_qual:
            raise Unsupported(f"{cmd} varlist combined with if/in is not supported")
        mask = self._mask_code(qual)
        if cmd == "drop":
            if vars_ == ["_all"]:
                return ["df = pd.DataFrame(columns=[])"]
            if vars_:
                for v in vars_:
                    self._require_plain_var(v)
                return [f"df = df.drop(columns={vars_!r}, errors='ignore').reset_index(drop=True)"]
            if mask:
                return [f"df = df.loc[~np.asarray({mask})].reset_index(drop=True)"]
            raise Unsupported("drop with nothing to drop")
        # keep
        if vars_:
            for v in vars_:
                self._require_plain_var(v)
            cols = ", ".join(repr(v) for v in vars_)
            return [f"df = df[[{cols}]].reset_index(drop=True)"]
        if mask:
            return [f"df = df.loc[np.asarray({mask})].reset_index(drop=True)"]
        raise Unsupported("keep with nothing to keep")

    def cmd_drop(self, text, toks, stmt):
        return self._subset_vars_or_rows(text, toks, "drop")

    def cmd_keep(self, text, toks, stmt):
        return self._subset_vars_or_rows(text, toks, "keep")

    def cmd_rename(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"lower", "upper"})
        names = self._var_tokens(body)
        if len(names) != 2:
            raise Unsupported("rename needs exactly old and new names")
        old = self._require_plain_var(names[0])
        new = self._require_plain_var(names[1])
        if "lower" in options:
            new = new.lower()
        if "upper" in options:
            new = new.upper()
        return [f"df = df.rename(columns={{{old!r}: {new!r}}})"]

    def cmd_label(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        toks2 = lex_statement(body)
        if not toks2:
            return ["# label (no-op)"]
        sub = toks2[0].value.lower()
        rest = body[toks2[0].end :].strip()
        if sub == "var":
            return [f"# label var (no-op): {rest}"]
        if sub == "data":
            return ["# label data (no-op)"]
        if sub == "values":
            parts = self._var_tokens(rest)
            if len(parts) != 2:
                raise Unsupported("label values needs var and label name")
            self.label_values[parts[0]] = parts[1]
            return [f"_label_values[{parts[0]!r}] = {parts[1]!r}"]
        if sub == "define":
            parts = self._split_ws_top(rest)
            if len(parts) < 3:
                raise Unsupported("label define needs a name and code/label pairs")
            name = parts[0]
            defs: dict = {}
            i = 1
            while i + 1 < len(parts) + 1 and i < len(parts):
                if i + 1 >= len(parts):
                    raise Unsupported("label define has an odd number of code/label items")
                code_tok, lab_tok = parts[i], parts[i + 1]
                ctoks = lex_statement(code_tok)
                if len(ctoks) == 1 and ctoks[0].type == "STRING":
                    key = self._decode_stata_string(ctoks[0].value)
                elif len(ctoks) == 1 and ctoks[0].type == "NUMBER":
                    fv = float(ctoks[0].value)
                    key = int(fv) if fv.is_integer() else fv
                elif len(ctoks) == 1 and ctoks[0].type == "MISSING":
                    key = float("nan")
                else:
                    raise Unsupported(f"label define code {code_tok!r} not supported")
                ltoks = lex_statement(lab_tok)
                if len(ltoks) == 1 and ltoks[0].type == "STRING":
                    lab = self._decode_stata_string(ltoks[0].value)
                else:
                    lab = lab_tok
                defs[key] = lab
                i += 2
            self.label_defs[name] = defs
            lit_parts = []
            for _k, _v in defs.items():
                _krepr = "float('nan')" if isinstance(_k, float) and _k != _k else repr(_k)
                lit_parts.append(f"{_krepr}: {_v!r}")
            lit = "{" + ", ".join(lit_parts) + "}"
            if "add" in options:
                return [f"_label_defs.setdefault({name!r}, {{}}).update({lit})"]
            return [f"_label_defs[{name!r}] = {lit}"]
        if sub == "list":
            parts = self._var_tokens(rest)
            name = parts[0] if parts else ""
            return [f"print(_label_defs.get({name!r}, {{}}))"]
        raise Unsupported(f"label {sub} is not supported")

    def _scalar_literal(self, text: str):
        """Parse a number/string/missing literal to a Python value."""
        text = text.strip()
        toks = lex_statement(text)
        if len(toks) == 1 and toks[0].type == "STRING":
            return self._decode_stata_string(toks[0].value)
        if len(toks) == 1 and toks[0].type == "NUMBER":
            fv = float(toks[0].value)
            return int(fv) if fv.is_integer() else fv
        if len(toks) == 1 and toks[0].type == "MISSING":
            return float("nan")
        if len(toks) == 2 and toks[0].value == "-" and toks[1].type == "NUMBER":
            fv = -float(toks[1].value)
            return int(fv) if fv.is_integer() else fv
        raise Unsupported(f"unsupported literal {text!r}")

    def cmd_recode(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"gen", "generate", "auto", "name"})
        if "auto" in options or "name" in options:
            raise Unsupported("recode auto/name options are not supported")
        gen = options.get("gen") or options.get("generate")
        # split body at first '('
        pidx = body.find("(")
        if pidx < 0:
            raise Unsupported("recode needs (...) rules")
        vars_ = self._var_tokens(body[:pidx])
        for v in vars_:
            self._require_plain_var(v)
        if not vars_:
            raise Unsupported("recode needs a variable")
        rules_text = body[pidx:]
        # parse paren groups
        groups: list[str] = []
        depth = 0
        start = None
        i = 0
        while i < len(rules_text):
            if rules_text[i] == '"':
                i = _skip_string(rules_text, i)
                continue
            if rules_text[i] == "(":
                if depth == 0:
                    start = i + 1
                depth += 1
            elif rules_text[i] == ")":
                depth -= 1
                if depth == 0 and start is not None:
                    groups.append(rules_text[start:i])
                    start = None
            i += 1
        rules = []
        for g in groups:
            if "=" not in g:
                raise Unsupported(f"recode rule ({g}) needs =")
            lhs, rhs = g.split("=", 1)
            lhs, rhs = lhs.strip(), rhs.strip()
            if lhs == "else":
                raise Unsupported("recode else= rules are not supported")
            target = self._scalar_literal(rhs)
            if "/" in lhs and not (lhs.startswith('"')):
                lo_s, hi_s = lhs.split("/", 1)
                lo = self._scalar_literal(lo_s)
                hi = self._scalar_literal(hi_s)
                if isinstance(lo, float) and lo != lo or isinstance(hi, float) and hi != hi:
                    raise Unsupported("recode ranges with missing endpoints are not supported")
                rules.append(([("__range__", lo, hi)], target))
            else:
                rules.append(([self._scalar_literal(lhs)], target))
        rules_repr = _lit_repr(rules)
        lines = []
        if gen:
            new = self._require_plain_var(str(gen).strip().strip('"'))
            if len(vars_) != 1:
                raise Unsupported("recode gen() with multiple source vars is not supported")
            lines.append(f"_gen_assign({new!r}, _recode_series(df[{vars_[0]!r}], {rules_repr}))")
        else:
            for v in vars_:
                lines.append(f"_gen_assign({v!r}, _recode_series(df[{v!r}], {rules_repr}))")
        return lines

    def cmd_encode(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"gen", "generate", "label", "missing"})
        gen = options.get("gen") or options.get("generate")
        if not gen:
            raise Unsupported("encode needs gen()")
        var = self._require_plain_var(body.strip())
        new = self._require_plain_var(str(gen).strip().strip('"'))
        label_name = str(options["label"]).strip().strip('"') if "label" in options else None
        if label_name and label_name in self.label_defs:
            map_py = _lit_repr(self.label_defs[label_name])
            return [f"_gen_assign({new!r}, _encode_series(df[{var!r}], {map_py}))"]
        if label_name:
            return [f"_gen_assign({new!r}, _encode_series(df[{var!r}], _label_defs.get({label_name!r})))"]
        return [f"_gen_assign({new!r}, _encode_series(df[{var!r}]))"]

    def cmd_decode(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"gen", "generate", "label", "missing"})
        var = self._require_plain_var(body.strip())
        gen = options.get("gen") or options.get("generate")
        target = self._require_plain_var(str(gen).strip().strip('"')) if gen else var
        label_name = None
        if "label" in options:
            label_name = str(options["label"]).strip().strip('"')
        elif var in self.label_values:
            label_name = self.label_values[var]
        if label_name and label_name in self.label_defs:
            map_py = _lit_repr(self.label_defs[label_name])
            return [f"_gen_assign({target!r}, _decode_series(df[{var!r}], {map_py}))"]
        if label_name:
            return [f"_gen_assign({target!r}, _decode_series(df[{var!r}], _label_defs.get({label_name!r})))"]
        return [f"_gen_assign({target!r}, _decode_series(df[{var!r}]))"]

    def cmd_destring(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"gen", "generate", "replace", "ignore", "force", "dpcomma"})
        if "dpcomma" in options:
            raise Unsupported("destring dpcomma is not supported")
        gen = options.get("gen") or options.get("generate")
        replace = "replace" in options
        if not gen and not replace:
            raise Unsupported("destring needs gen() or replace")
        ignore = ""
        if "ignore" in options:
            ignore = self._opt_string(options["ignore"])
        vars_ = self._var_tokens(body)
        for v in vars_:
            self._require_plain_var(v)
        force = "force" in options
        lines = []
        for v in vars_:
            if gen:
                gname = str(gen).strip().strip('"')
                target = gname if len(vars_) == 1 else gname + v
            else:
                target = v
            self._require_plain_var(target)
            lines.append(
                f"_gen_assign({target!r}, _destring_series(df[{v!r}], ignore={ignore!r}, force={force}))"
            )
        return lines

    def cmd_tostring(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"gen", "generate", "replace", "force", "format", "u"})
        if "format" in options or "u" in options:
            raise Unsupported("tostring format()/u options are not supported")
        gen = options.get("gen") or options.get("generate")
        if not gen and "replace" not in options:
            raise Unsupported("tostring needs gen() or replace")
        vars_ = self._var_tokens(body)
        for v in vars_:
            self._require_plain_var(v)
        lines = []
        for v in vars_:
            if gen:
                gname = str(gen).strip().strip('"')
                target = gname if len(vars_) == 1 else gname + v
            else:
                target = v
            self._require_plain_var(target)
            lines.append(f"_gen_assign({target!r}, _stringify(df[{v!r}]))")
        return lines

    def _parse_stata_number(self, text: str):
        s = text.strip()
        if not NUM_TOKEN_RE.fullmatch(s):
            raise Unsupported(f"expected a number, got {text!r}")
        fv = float(s)
        return int(fv) if fv.is_integer() else fv

    def _stata_numlist(self, text: str) -> list:
        raw = text.strip()
        if not raw:
            raise Unsupported("empty numlist")
        items = [it for it in re.split(r"[\s,]+", raw) if it]
        vals = []
        for item in items:
            if "/" in item:
                if item.count("/") != 1:
                    raise Unsupported(f"numlist element {item!r} is not supported")
                lo_s, hi_s = item.split("/", 1)
                lo = float(self._parse_stata_number(lo_s))
                hi = float(self._parse_stata_number(hi_s))
                if hi < lo:
                    raise Unsupported(f"numlist range {item!r} is descending")
                start = lo
                guard = 0
                while start <= hi + 1e-9:
                    sv = round(start, 10)
                    vals.append(int(sv) if sv == int(sv) else sv)
                    start += 1.0
                    guard += 1
                    if guard > 10000:
                        raise Unsupported("numlist range is too large")
            elif NUM_TOKEN_RE.fullmatch(item):
                vals.append(self._parse_stata_number(item))
            else:
                raise Unsupported(f"numlist element {item!r} is not supported")
        return vals

    def _parse_var_segment(self, segment, cmd, allow_all=False):
        items = self._var_tokens(segment)
        if not items:
            raise Unsupported(f"{cmd} needs a varlist")
        if allow_all and "_all" in items:
            if len(items) != 1:
                raise Unsupported(f"{cmd}: _all cannot be combined with other variables")
            return None
        for v in items:
            self._require_plain_var(v)
        return items

    def cmd_mvdecode(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        qual = self._split_qualifiers(body)
        if qual["weight"] is not None:
            raise Unsupported("mvdecode does not allow weights")
        self._check_options(options, {"mv"})
        if "mv" not in options or options["mv"] is True:
            raise Unsupported("mvdecode needs mv()")
        values = []
        for part in str(options["mv"]).split("\\"):
            part = part.strip()
            if not part:
                raise Unsupported("empty mvdecode rule")
            if "=" in part:
                lhs, rhs = part.split("=", 1)
                mvc = rhs.strip()
                if mvc == ".":
                    pass
                elif re.fullmatch(r"\.[a-z]", mvc):
                    raise Unsupported("extended missing values .a-.z are not supported")
                else:
                    raise Unsupported(f"unsupported mvdecode missing code {mvc!r}")
            else:
                lhs = part
            values.extend(self._stata_numlist(lhs))
        vars_ = self._parse_var_segment(qual["main"], "mvdecode", allow_all=True)
        mask = self._mask_code(qual)
        return [f"df = _mvdecode_stata(df, {vars_!r}, {values!r}, mask={mask})"]

    def cmd_mvencode(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        qual = self._split_qualifiers(body)
        if qual["weight"] is not None:
            raise Unsupported("mvencode does not allow weights")
        self._check_options(options, {"mv", "override"})
        if "mv" not in options or options["mv"] is True:
            raise Unsupported("mvencode needs mv()")
        if "override" in options and options["override"] is not True:
            raise Unsupported("mvencode override takes no argument")
        parts = [p.strip() for p in str(options["mv"]).split("\\")]
        if any(not p for p in parts):
            raise Unsupported("empty mvencode rule")
        if len(parts) > 1:
            raise Unsupported("mvencode supports a single mv(#) or mv(.=#) rule")
        part = parts[0]
        if "=" in part:
            lhs, rhs = part.split("=", 1)
            lhs = lhs.strip()
            if lhs == "else":
                raise Unsupported("mvencode else= is not supported")
            if re.fullmatch(r"\.[a-z]", lhs):
                raise Unsupported("extended missing values .a-.z are not supported")
            if lhs != ".":
                raise Unsupported(f"unsupported mvencode missing code {lhs!r}")
            target = self._parse_stata_number(rhs)
        else:
            target = self._parse_stata_number(part)
        vars_ = self._parse_var_segment(qual["main"], "mvencode", allow_all=True)
        mask = self._mask_code(qual)
        override = "override" in options
        return [f"df = _mvencode_stata(df, {vars_!r}, {target!r}, override={override!r}, mask={mask})"]

    def cmd_contract(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        qual = self._split_qualifiers(body)
        if qual["weight"] is not None:
            raise Unsupported("contract weights are not supported")
        self._check_options(options, {"freq", "nomiss", "zero"})
        freq_name = "_freq"
        if "freq" in options:
            if options["freq"] is True:
                raise Unsupported("contract freq() needs a variable name")
            freq_name = self._require_plain_var(self._opt_string(options["freq"]))
        vars_ = self._parse_var_segment(qual["main"], "contract", allow_all=True)
        if vars_ is not None and freq_name in vars_:
            raise Unsupported("contract freq() conflicts with varlist")
        mask = self._mask_code(qual)
        return [
            f"df = _contract(df, {vars_!r}, {freq_name!r}, nomiss={'nomiss' in options!r}, "
            f"zero={'zero' in options!r}, mask={mask})"
        ]

    def cmd_fillin(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, set())
        qual = self._split_qualifiers(body)
        if qual["if"] is not None or qual["in"] is not None or qual["weight"] is not None:
            raise Unsupported("fillin does not support if/in qualifiers or weights")
        vars_ = self._parse_var_segment(qual["main"], "fillin")
        if "_fillin" in vars_:
            raise Unsupported("fillin cannot use _fillin in varlist")
        return [f"df = _fillin_stata(df, {vars_!r})"]

    def cmd_joinby(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            name = next(iter(options))
            raise Unsupported(f"joinby option {name}() is not supported")
        btoks = lex_statement(body)
        using_idx = None
        for i, t in enumerate(btoks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                using_idx = i
                break
        if using_idx is None:
            raise Unsupported("joinby needs using")
        for t in btoks[:using_idx]:
            if t.depth == 0 and t.type == "NAME" and t.value in ("if", "in"):
                raise Unsupported("joinby if/in qualifiers are not supported")
        varpart = body[: btoks[using_idx].start].strip()
        filepart = body[btoks[using_idx].end :].strip()
        if not filepart:
            raise Unsupported("joinby needs a filename")
        keys = None
        if varpart:
            keys = [self._require_plain_var(v) for v in self._var_tokens(varpart)]
            if not keys:
                raise Unsupported("joinby has an empty varlist")
        path_py = self._path_py(filepart)
        return [
            f"_right = pd.read_stata(_stata_path({path_py}), convert_categoricals=False)",
            f"df = _joinby_stata(df, _right, {keys!r})",
        ]

    def cmd_merge(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split(None, 1)
        if not words or not re.fullmatch(r"[1m]:[1m]", words[0].strip()):
            raise Unsupported("only merge 1:1 / 1:m / m:1 / m:m with explicit keys is supported")
        mtype = words[0].strip()
        rest = words[1] if len(words) > 1 else ""
        rtoks = lex_statement(rest)
        using_idx = None
        for i, t in enumerate(rtoks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                using_idx = i
                break
        if using_idx is None:
            raise Unsupported("merge needs using")
        keys = self._var_tokens(rest[: rtoks[using_idx].start])
        for k in keys:
            self._require_plain_var(k)
        filepart = rest[rtoks[using_idx].end :].strip()
        self._check_options(options, {"keepusing", "nogenerate", "generate", "keep", "update", "replace", "indicator", "nokeep"})
        if "replace" in options and "update" not in options:
            raise Unsupported("merge replace requires update")
        if "nokeep" in options:
            raise Unsupported("merge nokeep is not supported")
        path_py = self._path_py(filepart)
        lines = [f"_right = pd.read_stata(_stata_path({path_py}), convert_categoricals=False)"]
        if "keepusing" in options:
            ku = self._var_tokens(str(options["keepusing"]))
            for v in ku:
                self._require_plain_var(v)
            cols = list(dict.fromkeys(list(keys) + ku))
            lines.append(f"_right = _right[[c for c in {cols!r} if c in _right.columns]]")
        mkwargs = []
        if "update" in options:
            mkwargs.append("update=True")
        if "replace" in options:
            mkwargs.append("replace=True")
        mkw = (", " + ", ".join(mkwargs)) if mkwargs else ""
        lines.append(f"df = _merge_stata(df, _right, {keys!r}, {mtype!r}{mkw})")
        if "keep" in options:
            keep_raw = str(options["keep"]).strip().lower()
            mapping = {"master": 1, "using": 2, "match": 3}
            vals = []
            for w in re.split(r"[\s,]+", keep_raw):
                if w in mapping:
                    vals.append(mapping[w])
                elif w.isdigit() and 1 <= int(w) <= 5:
                    if int(w) > 3 and "update" not in options and "replace" not in options:
                        raise Unsupported(f"merge keep({w}) requires update")
                    vals.append(int(w))
                elif w:
                    raise Unsupported(f"merge keep({w}) is not supported")
            lines.append(f"df = df[df['_merge'].isin({vals!r})].reset_index(drop=True)")
        if "nogenerate" in options:
            lines.append("df = df.drop(columns=['_merge'], errors='ignore')")
        elif "generate" in options:
            gen = self._require_plain_var(str(options["generate"]).strip().strip('"'))
            lines.append(f"df = df.rename(columns={{'_merge': {gen!r}}})")
        elif "indicator" in options:
            ind = self._require_plain_var(str(options["indicator"]).strip().strip('"'))
            lines.append(f"df = df.rename(columns={{'_merge': {ind!r}}})")
        return lines

    def cmd_append(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"force", "nolabel", "endlabel", "clear"})
        files = []
        btoks = lex_statement(body)
        for i, t in enumerate(btoks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                # filename runs to next 'using' or end
                nxt = len(body)
                for t2 in btoks[i + 1 :]:
                    if t2.depth == 0 and t2.type == "NAME" and t2.value == "using":
                        nxt = t2.start
                        break
                seg = body[t.end : nxt].strip()
                files.append(self._path_py(seg))
        if not files:
            raise Unsupported("append needs using")
        lines = []
        for f in files:
            lines.append(
                f"df = pd.concat([df, pd.read_stata(_stata_path({f}), convert_categoricals=False)], ignore_index=True, sort=False)"
            )
        return lines

    def cmd_collapse(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"by", "fast", "missing", "pw"})
        if "fast" in options or "missing" in options or "pw" in options:
            raise Unsupported("collapse fast/missing options are not supported")
        if "[" in body:
            raise Unsupported("weighted collapse is not supported")
        byvars: list[str] = []
        if "by" in options:
            byvars = self._var_tokens(str(options["by"]))
            for v in byvars:
                self._require_plain_var(v)
        # parse (func) varlist groups
        specs: list[tuple[str, str, str]] = []
        pos = 0
        allowed = {"mean", "sum", "count", "min", "max", "median", "sd", "first", "last"}
        while pos < len(body):
            seg = body[pos:].lstrip()
            off = len(body) - len(seg)
            if seg.startswith("("):
                close = seg.find(")")
                if close < 0:
                    raise Unsupported("collapse: unbalanced parens")
                func = seg[1:close].strip().lower()
                if func not in allowed:
                    raise Unsupported(f"collapse function {func} is not supported")
                pos = off + close + 1
                rest = body[pos:]
                nxt = rest.find("(")
                chunk = rest if nxt < 0 else rest[:nxt]
                for v in self._var_tokens(chunk):
                    self._require_plain_var(v)
                    specs.append((func, v, v))
                pos = pos + (len(chunk) if nxt < 0 else nxt)
            else:
                nxt = seg.find("(")
                chunk = seg if nxt < 0 else seg[:nxt]
                for v in self._var_tokens(chunk):
                    self._require_plain_var(v)
                    specs.append(("mean", v, v))
                pos = off + (len(seg) if nxt < 0 else nxt)
            # skip whitespace
            while pos < len(body) and body[pos].isspace():
                pos += 1
        if not specs:
            raise Unsupported("collapse needs variables")
        return [f"df = _collapse(df, {byvars!r}, {specs!r})"]

    def _reshape_j_spec(self, raw, string):
        parts = self._split_ws_top(str(raw))
        if not parts:
            raise Unsupported("reshape j() needs a variable name")
        varname = self._require_plain_var(parts[0].strip().strip('"'))
        values = []
        for p in parts[1:]:
            p = p.strip()
            if string:
                values.append(p.strip('"'))
                continue
            m = re.fullmatch(r"(-?\d+(?:\.\d+)?)(?:-(-?\d+(?:\.\d+)?))?", p)
            if not m:
                raise Unsupported(f"reshape j() value {p!r} is not supported")
            lo = float(m.group(1))
            if m.group(2) is None:
                values.append(int(lo) if lo == int(lo) else lo)
            else:
                hi = float(m.group(2))
                if hi - lo > 100000:
                    raise Unsupported("reshape j() value range is too wide")
                k = lo
                while k <= hi + 1e-9:
                    values.append(int(k) if k == int(k) else k)
                    k += 1
        return varname, (values if values else None)

    def _reshape_stubs(self, rest):
        ivars = None
        gm = re.search(r"(?<![A-Za-z0-9_])i\s*\(([^)]*)\)", rest)
        tail = rest
        if gm:
            ivars = [self._require_plain_var(v) for v in self._var_tokens(gm.group(1))]
            tail = rest[: gm.start()] + " " + rest[gm.end() :]
        stubs = []
        for tok in tail.split():
            if tok in ("if", "in"):
                raise Unsupported("reshape if/in qualifiers are not supported")
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_@]*", tok) or tok.count("@") > 1:
                raise Unsupported(f"reshape stub {tok!r} is not supported")
            stubs.append(tok)
        if not stubs:
            raise Unsupported("reshape needs a stub")
        return stubs, ivars

    def cmd_reshape(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split(None, 1)
        if not words:
            raise Unsupported("reshape needs long/wide")
        kind = words[0].lower()
        rest = words[1] if len(words) > 1 else ""
        if kind in ("long", "wide", "short"):
            if not rest.strip():
                if options:
                    raise Unsupported("bare reshape long/wide takes no options")
                if kind == "short":
                    raise Unsupported("reshape short without arguments is not supported")
                return [f"df = _reshape_revert({kind!r})"]
            stubs, tail_ivars = self._reshape_stubs(rest)
            if "favor" in options:
                raise Unsupported("reshape favor() is not supported")
            string_flag = "string" in options
            if kind == "long":
                self._check_options(options, {"i", "j", "string", "underscore", "favor"})
                ivars = tail_ivars
                if "i" in options:
                    ivars = [self._require_plain_var(v) for v in self._var_tokens(str(options["i"]))]
                if not ivars:
                    raise Unsupported("reshape long needs i()")
                if "j" in options:
                    jvar, jvalues = self._reshape_j_spec(options["j"], string_flag)
                else:
                    jvar, jvalues = "j", None
                return [
                    f"df = _reshape_long(df, {stubs!r}, {ivars!r}, {jvar!r}, "
                    f"jvalues={jvalues!r}, string={string_flag!r}, underscore={'underscore' in options!r})"
                ]
            self._check_options(options, {"i", "j", "string", "favor"})
            if "i" not in options or "j" not in options:
                raise Unsupported("reshape wide/short needs i() and j()")
            ivars = [self._require_plain_var(v) for v in self._var_tokens(str(options["i"]))]
            jvar, jvalues = self._reshape_j_spec(options["j"], string_flag)
            return [
                f"df = _reshape_wide(df, {stubs!r}, {ivars!r}, {jvar!r}, "
                f"jvalues={jvalues!r}, string={string_flag!r})"
            ]
        raise Unsupported(f"reshape {kind} is not supported")

    def cmd_sort(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"stable"})
        items = self._var_tokens(body)
        if not items:
            raise Unsupported("sort needs variables")
        vars_, asc = [], []
        for it in items:
            if it.startswith("-"):
                vars_.append(self._require_plain_var(it[1:]))
                asc.append(False)
            else:
                vars_.append(self._require_plain_var(it.lstrip("+")))
                asc.append(True)
        kind = "mergesort" if "stable" in options else "quicksort"
        return [
            f"df = df.sort_values(by={vars_!r}, ascending={asc!r}, na_position='last', kind={kind!r}).reset_index(drop=True)"
        ]

    def cmd_gsort(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("gsort with options is not supported")
        items = self._var_tokens(body)
        if not items:
            raise Unsupported("gsort needs variables")
        vars_, asc = [], []
        for it in items:
            if it.startswith("-"):
                vars_.append(self._require_plain_var(it[1:]))
                asc.append(False)
            else:
                vars_.append(self._require_plain_var(it.lstrip("+")))
                asc.append(True)
        return [
            f"df = df.sort_values(by={vars_!r}, ascending={asc!r}, na_position='last').reset_index(drop=True)"
        ]

    def cmd_duplicates(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split(None, 1)
        if not words:
            raise Unsupported("duplicates needs a subcommand")
        sub = words[0].lower()
        rest = words[1] if len(words) > 1 else ""
        if sub == "drop":
            self._check_options(options, {"force"})
            vars_ = self._var_tokens(rest) if rest.strip() else []
            for v in vars_:
                self._require_plain_var(v)
            subset = f"subset={vars_!r}" if vars_ else ""
            sep = ", " if vars_ else ""
            return [f"df = df.drop_duplicates({subset}{sep}keep='first').reset_index(drop=True)"]
        if sub == "tag":
            self._check_options(options, {"gen", "generate"})
            gen = options.get("gen") or options.get("generate")
            parts = self._var_tokens(rest)
            if gen and not parts:
                raise Unsupported("duplicates tag, gen() needs variables")
            if gen:
                target = self._require_plain_var(str(gen).strip().strip('"'))
                vars_ = parts
            else:
                if not parts:
                    raise Unsupported("duplicates tag needs a new variable name")
                target = self._require_plain_var(parts[0])
                vars_ = parts[1:]
            if len(vars_) != 1:
                raise Unsupported("duplicates tag with multiple variables is not supported (use egen group)")
            self._require_plain_var(vars_[0])
            return [f"_gen_assign({target!r}, _egen_tag(df, {vars_[0]!r}))"]
        if sub == "list":
            vars_ = self._var_tokens(rest) if rest.strip() else []
            return [f"print(df[df.duplicated(subset={vars_!r} or None, keep=False)])"]
        if sub == "report":
            vars_ = self._var_tokens(rest) if rest.strip() else []
            for v in vars_:
                self._require_plain_var(v)
            return [
                f"_display(int(df.duplicated(subset={vars_!r} or None, keep=False).sum()), "
                f"int(df.duplicated(subset={vars_!r} or None, keep='first').sum()))"
            ]
        raise Unsupported(f"duplicates {sub} is not supported")

    def cmd_preserve(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if body.strip() or options:
            raise Unsupported("preserve with arguments is not supported")
        return ["_preserve_stack.append(df.copy())"]

    def cmd_restore(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if body.strip() or options:
            raise Unsupported("restore with arguments is not supported")
        return ["df = _preserve_stack.pop()"]

    # -- exploration / display -------------------------------------------------

    def cmd_summarize(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"meanonly", "detail", "format", "level", "sepby", "addlabel"})
        if "detail" in options:
            raise Unsupported("summarize, detail is not supported")
        if "sepby" in options or "level" in options or "addlabel" in options:
            raise Unsupported("summarize sepby/level/addlabel options are not supported")
        qual = self._split_qualifiers(body)
        vars_ = self._var_tokens(qual["main"]) if qual["main"] else []
        for v in vars_:
            self._require_plain_var(v)
        wtype, wpy, notes = self._weight_code(qual["weight"]) if qual["weight"] else (None, None, [])
        mask = self._mask_code(qual)
        vars_py = repr(vars_) if vars_ else "[c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]"
        meanonly = "meanonly" in options
        call = f"_summarize({vars_py}, mask={mask}, weights={wpy}, wtype={wtype!r}, meanonly={meanonly})"
        return notes + [call]

    def cmd_tabulate(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(
            options,
            {"gen", "generate", "nolab", "missing", "cell", "row", "col", "freq", "nofreq", "matcell", "matrow", "matcol", "summarize", "exact", "alllevels", "saving"},
        )
        for bad in ("cell", "row", "col", "nofreq", "matcell", "matrow", "matcol", "summarize", "saving"):
            if bad in options:
                raise Unsupported(f"tabulate {bad}() is not supported")
        qual = self._split_qualifiers(body)
        if qual["weight"]:
            raise Unsupported("tabulate with weights is not supported")
        vars_ = self._var_tokens(qual["main"]) if qual["main"] else []
        if not (1 <= len(vars_) <= 2):
            raise Unsupported("tabulate takes one or two variables")
        for v in vars_:
            self._require_plain_var(v)
        gen = options.get("gen") or options.get("generate")
        gen_prefix = str(gen).strip().strip('"') if gen else None
        if gen_prefix and len(vars_) != 1:
            raise Unsupported("tabulate gen() with two variables is not supported")
        mask = self._mask_code(qual)
        include_missing = "missing" in options
        return [
            f"_tabulate({vars_!r}, mask={mask}, gen_prefix={gen_prefix!r}, include_missing={include_missing})"
        ]

    def cmd_count(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("count with options is not supported")
        qual = self._split_qualifiers(body)
        if qual["main"].strip():
            raise Unsupported("count with a varlist is not supported")
        mask = self._mask_code(qual)
        return [f"_count({mask})"]

    def cmd_display(self, text, toks, stmt):
        rest = text[toks[0].end :].strip()
        if rest.startswith("in "):
            raise Unsupported("display in smcl is not supported")
        parts = self._split_ws_top(rest)
        codes: list[str] = []
        i = 0
        while i < len(parts):
            p = parts[i]
            if p == "as" and i + 1 < len(parts):
                i += 2
                continue
            if p == "_n":
                codes.append("''")
            elif p.startswith('"') or p.startswith('`"'):
                codes.append(self._string_py(p))
            else:
                codes.append(f"({self._expr(p)})")
            i += 1
        if not codes:
            return ["print()"]
        return [f"_display({', '.join(codes)})"]

    def cmd_describe(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("describe with options is not supported")
        if body.strip():
            # `describe` with a varlist describes a subset; bare form only
            # (a filename argument would be a different command use).
            raise Unsupported("describe with a varlist is not supported (bare describe only)")
        return ["_describe()"]

    def cmd_list(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"sepby", "noheader", "header", "abbreviate", "nolabel"})
        qual = self._split_qualifiers(body)
        vars_ = self._var_tokens(qual["main"]) if qual["main"] else []
        for v in vars_:
            self._require_plain_var(v)
        sepby_py = "None"
        if "sepby" in options:
            sv = self._var_tokens(str(options["sepby"]))
            if len(sv) != 1:
                raise Unsupported("list sepby() needs one variable")
            sepby_py = repr(self._require_plain_var(sv[0]))
        mask = self._mask_code(qual)
        header_py = "False" if "noheader" in options else "True"
        return [f"_print_list({vars_!r}, mask={mask}, sepby={sepby_py}, header={header_py})"]

    _SET_IGNORE = {
        "more", "graphics", "scheme", "matsize", "flavor", "type", "msg", "rmsg",
        "trace", "maxvar", "varabbrev", "linesize", "delimiter", "dos", "unicodebom",
        "total", "varcompact", "showmissings", "reproducible", "seed", "rng",
    }

    def cmd_set(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        parts = self._var_tokens(body)
        if not parts:
            raise Unsupported("set without arguments is not supported")
        kind = parts[0].lower()
        if kind == "seed":
            if options:
                raise Unsupported("set seed with options is not supported")
            arg_text = body[body.find(parts[0]) + len(parts[0]) :].strip()
            return [f"_set_seed(int(({self._expr(arg_text)})))"]
        if kind == "obs":
            raise Unsupported("set obs is not supported")
        if kind in self._SET_IGNORE:
            return [f"# set {kind} (no-op in Python): {body}"]
        raise Unsupported(f"set {kind} is not supported")

    # -- macros / locals ---------------------------------------------------------

    def _local_global(self, text, toks, stmt, is_global: bool):
        name_kind = "global" if is_global else "local"
        rest = text[toks[0].end :].strip()
        rtoks = lex_statement(rest) if rest else []
        if not rtoks:
            raise Unsupported(f"{name_kind} needs a macro name")
        name = rest[rtoks[0].start : rtoks[0].end]
        if not VAR_RE.match(name):
            raise Unsupported(f"{name_kind} name must be a plain name")
        after = rest[rtoks[0].end :].strip()
        env = self.globals if is_global else self.locals
        if not after:
            env.pop(name, None)
            return [f"_M.pop({name!r}, None)"]
        if after.startswith("="):
            expr_text = after[1:].strip()
            py = self._expr(expr_text)
            folded = self._try_fold_number(py)
            if folded is not None:
                env[name] = ("str", folded)
                return [f"_M[{name!r}] = {folded!r}"]
            env[name] = ("py", f"_M.get({name!r}, '')")
            return [f"_M[{name!r}] = ({py})"]
        if after.startswith(":"):
            return self._extended_macro(name, after[1:].strip(), env)
        # quoted string (single string token consuming the rest)
        atoks = lex_statement(after)
        if len(atoks) == 1 and atoks[0].type == "STRING":
            content = self._decode_stata_string(atoks[0].value)
            if "{__S" in content or "__S" in content:
                py = self._string_py(atoks[0].value)
                env[name] = ("py", f"_M.get({name!r}, '')")
                return [f"_M[{name!r}] = {py}"]
            env[name] = ("str", content)
            return [f"_M[{name!r}] = {content!r}"]
        # bare text/list
        env[name] = ("str", after)
        return [f"_M[{name!r}] = {after!r}"]

    # -- extended macro functions ------------------------------------------

    def _ext_resolve_text(self, text: str) -> str:
        """Expand static macros in an extended-function argument.

        Dynamic macro values stay UNVERIFIED: they are only known at runtime.
        """
        expanded = self.expand_macros(text.strip())
        if "__S" in expanded:
            raise Unsupported("extended macro function argument is dynamic")
        return expanded

    @staticmethod
    def _list_tokens(text: str) -> list[tuple[str, str]]:
        """(raw, value) pairs: space separated elements, quoted spans grouped.

        An element keeps its adornment in `raw`; `value` is unadorned. Lists are
        space separated with quoted elements for values containing spaces.
        """
        toks: list[tuple[str, str]] = []
        i, n = 0, len(text)
        while i < n:
            if text[i].isspace():
                i += 1
                continue
            if text.startswith('`"', i):
                j = text.find('"\'', i + 2)
                if j == -1:
                    toks.append((text[i:], text[i + 2 :]))
                    break
                toks.append((text[i : j + 2], text[i + 2 : j]))
                i = j + 2
                continue
            if text[i] == '"':
                j = text.find('"', i + 1)
                if j == -1:
                    toks.append((text[i:], text[i + 1 :]))
                    break
                toks.append((text[i : j + 1], text[i + 1 : j]))
                i = j + 1
                continue
            j = i
            while j < n and not text[j].isspace():
                j += 1
            toks.append((text[i:j], text[i:j]))
            i = j
        return toks

    @classmethod
    def _macro_words(cls, text: str) -> list[str]:
        """Stata tokenization: space separated words, quoted spans grouped.

        Matching quotes are stripped from the token, as `tokenize` does.
        """
        return [value for _raw, value in cls._list_tokens(text)]

    def _static_macro_value(self, env: dict, mname: str, what: str) -> str:
        entry = env.get(mname)
        if entry is None:
            return ""
        if entry[0] != "str":
            raise Unsupported(f"{what} macro {mname} is dynamic")
        return entry[1]

    def _macro_string_arg(self, raw: str) -> str:
        """One string argument of an extended function: "..." or a static macro."""
        toks = lex_statement(raw.strip())
        if len(toks) != 1:
            raise Unsupported(f"expected one string argument, got {raw!r}")
        tok = toks[0]
        if tok.type == "STRING":
            return self._decode_stata_string(tok.value)
        if tok.type in ("MACRO", "GLOBALM"):
            val = self._ext_resolve_text(tok.value).strip()
            if len(val) >= 2 and val[0] == '"' and val[-1] == '"':
                return val[1:-1]
            return val
        raise Unsupported(f"expected a quoted string, got {raw!r}")

    def _extended_macro(self, name: str, ext: str, env: dict) -> list[str]:
        m = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$", ext, re.DOTALL)
        if not m:
            raise Unsupported("malformed extended macro function")
        fname = m.group(1).lower()
        argstr = m.group(2).strip()

        meta_kinds = {
            "rownames", "colnames", "rowfullnames", "colfullnames",
            "roweq", "coleq", "rowsof", "colsof",
        }
        if fname in meta_kinds:
            return self._ext_matrix_meta(name, fname, argstr, env)

        if fname == "word":
            words = self._macro_words(self._ext_resolve_text(argstr))
            if not words:
                raise Unsupported("word needs an argument")
            if words[0].lower() == "count":
                result = str(len(words) - 1)
            else:
                try:
                    idx = int(words[0])
                except ValueError:
                    raise Unsupported("word index must be a number") from None
                rest = words[1:]
                if rest and rest[0].lower() == "of":
                    rest = rest[1:]
                result = rest[idx - 1] if 1 <= idx <= len(rest) else ""
            env[name] = ("str", result)
            return [f"_M[{name!r}] = {result!r}"]

        if fname in ("strlen", "ustrlen"):
            m2 = re.match(r"(local|global)\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", argstr, re.I)
            if not m2:
                raise Unsupported(f":{fname} needs 'local name' or 'global name'")
            src_env = self.globals if m2.group(1).lower() == "global" else self.locals
            value = self._static_macro_value(src_env, m2.group(2), fname)
            result = str(len(value.encode("utf-8")) if fname == "strlen" else len(value))
            env[name] = ("str", result)
            return [f"_M[{name!r}] = {result!r}"]

        if fname == "copy":
            m2 = re.match(r"(local|global)\s+([A-Za-z_][A-Za-z0-9_]*)\s*$", argstr, re.I)
            if not m2:
                raise Unsupported(":copy needs 'local name' or 'global name'")
            src_env = self.globals if m2.group(1).lower() == "global" else self.locals
            value = self._static_macro_value(src_env, m2.group(2), "copy")
            env[name] = ("str", value)
            return [f"_M[{name!r}] = {value!r}"]

        if fname == "subinstr":
            return self._ext_subinstr(name, argstr, env)

        if fname == "piece":
            return self._ext_piece(name, argstr, env)

        if fname == "list":
            return self._ext_list(name, argstr, env)

        raise Unsupported(f"extended macro function :{fname} is not supported")

    def _ext_matrix_meta(self, name: str, fname: str, argstr: str, env: dict) -> list[str]:
        text = self._ext_resolve_text(argstr)
        if "__S" in text:
            raise Unsupported(f":{fname} matrix argument is dynamic")
        src_part, quoted = text, False
        if "," in text:
            src_part, opt_part = text.split(",", 1)
            if opt_part.strip().lower() != "quoted":
                raise Unsupported(f":{fname} option not supported: {opt_part.strip()!r}")
            quoted = True
        src_part = src_part.strip()
        if not src_part:
            raise Unsupported(f":{fname} needs a matrix name")
        if VAR_RE.fullmatch(src_part):
            src = repr(src_part)
        else:
            me = re.fullmatch(r"e\(\s*([bV])\s*\)", src_part)
            mr = re.fullmatch(r"r\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", src_part)
            if me:
                src = f"_e_matrix({me.group(1)!r})"
            elif mr:
                src = f"_r.get({mr.group(1)!r})"
            else:
                raise Unsupported(f":{fname} needs a matrix name (or e(b)/e(V)/r())")
        if quoted and fname in ("rowsof", "colsof"):
            raise Unsupported(f":{fname} does not accept options")
        py = f"_mat_meta({src}, {fname!r}, quoted={quoted!r})"
        env[name] = ("py", f"_M.get({name!r}, '')")
        return [f"_M[{name!r}] = ({py})"]

    def _ext_subinstr(self, name: str, argstr: str, env: dict) -> list[str]:
        m = re.match(r"(local|global)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(.*)$", argstr, re.I | re.DOTALL)
        if not m:
            raise Unsupported("subinstr needs 'local name' or 'global name'")
        src_env = self.globals if m.group(1).lower() == "global" else self.locals
        src_name = m.group(2)
        rest = m.group(3).strip()
        # split options at the first depth-0 comma outside quotes
        body, opt_text = rest, ""
        in_str = False
        depth = 0
        for i, c in enumerate(rest):
            if in_str:
                if c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c in "([":
                depth += 1
            elif c in ")]":
                depth = max(depth - 1, 0)
            elif c == "," and depth == 0:
                body, opt_text = rest[:i].strip(), rest[i + 1 :].strip()
                break
        btoks = lex_statement(body) if body else []
        if len(btoks) != 2:
            raise Unsupported("subinstr needs from and to strings")
        frm = self._macro_string_arg(body[btoks[0].start : btoks[0].end])
        to = self._macro_string_arg(body[btoks[1].start : btoks[1].end])
        if not frm:
            raise Unsupported("subinstr with an empty from string is not supported")
        count_spec = None
        if opt_text:
            cm = re.search(r"count\(\s*(local|global)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\)", opt_text, re.I)
            if cm:
                count_spec = (cm.group(1).lower(), cm.group(2))
                opt_text = opt_text[: cm.start()] + " " + opt_text[cm.end() :]
            words = [w.lower() for w in opt_text.replace(",", " ").split()]
            unknown = [w for w in words if w not in ("all", "word")]
            if unknown:
                raise Unsupported(f"subinstr option not supported: {unknown[0]}")
        else:
            words = []
        value = self._static_macro_value(src_env, src_name, "subinstr")
        if "word" in words:
            pattern = re.compile(r"(?:(?<=\s)|^)" + re.escape(frm) + r"(?=\s|$)")
            new, n = pattern.subn(to, value, count=0 if "all" in words else 1)
        elif "all" in words:
            new, n = value.replace(frm, to), value.count(frm)
        else:
            new = value.replace(frm, to, 1)
            n = 1 if frm in value else 0
        src_env[src_name] = ("str", new)
        env[name] = ("str", new)
        lines = [f"_M[{src_name!r}] = {new!r}", f"_M[{name!r}] = {new!r}"]
        if count_spec:
            cenv = self.globals if count_spec[0] == "global" else self.locals
            cenv[count_spec[1]] = ("str", str(n))
            lines.append(f"_M[{count_spec[1]!r}] = {str(n)!r}")
        return lines

    @staticmethod
    def _display_columns(text: str) -> int:
        """Display columns per Stata: East Asian wide/fullwidth = 2, zero-width = 0."""
        width = 0
        for ch in text:
            if unicodedata.combining(ch) or unicodedata.category(ch) in ("Mn", "Me", "Cf"):
                continue
            width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
        return width

    @classmethod
    def _split_display_chunks(cls, word: str, width: int) -> list[str]:
        chunks: list[str] = []
        cur = ""
        cur_w = 0
        for ch in word:
            cw = cls._display_columns(ch)
            if cur and cur_w + cw > width:
                chunks.append(cur)
                cur, cur_w = "", 0
            cur += ch
            cur_w += cw
        if cur:
            chunks.append(cur)
        return chunks

    @classmethod
    def _wrap_pieces(cls, text: str, width: int, nobreak: bool) -> list[str]:
        """Greedy word-wrap of a static string into display-column pieces."""
        matches = list(re.finditer(r"\S+", text))
        if not matches:
            return [""]
        pieces: list[str] = []
        cur: str | None = None
        prev_end = 0
        for m in matches:
            word = m.group(0)
            sep = text[prev_end : m.start()] if prev_end else ""
            prev_end = m.end()
            ww = cls._display_columns(word)
            if cur is not None:
                cand = cur + (sep or " ") + word
                if cls._display_columns(cand) <= width:
                    cur = cand
                    continue
                pieces.append(cur)
                cur = None
            if ww <= width or nobreak:
                cur = word
            else:
                chunks = cls._split_display_chunks(word, width)
                pieces.extend(chunks[:-1])
                cur = chunks[-1] if chunks else ""
        if cur is not None:
            pieces.append(cur)
        return pieces

    def _ext_piece(self, name: str, argstr: str, env: dict) -> list[str]:
        expanded = self._ext_resolve_text(argstr)
        m = re.match(r"(\d+)\s+(\d+)\s+of\s+(.*)$", expanded, re.I | re.S)
        if not m:
            raise Unsupported("piece needs '# # of \"string\"'")
        idx, width = int(m.group(1)), int(m.group(2))
        if idx < 1 or width < 1:
            raise Unsupported("piece number and width must be positive")
        rest = m.group(3).strip()
        toks = lex_statement(rest)
        if not toks or toks[0].type != "STRING":
            raise Unsupported("piece needs a quoted string")
        tok = toks[0]
        tail = rest[tok.end :].strip()
        nobreak = False
        if tail:
            if not tail.startswith(","):
                raise Unsupported("unexpected text after piece string")
            opt = tail[1:].strip().lower()
            if opt != "nobreak":
                raise Unsupported(f"piece option not supported: {opt!r}")
            nobreak = True
        text = self._decode_stata_string(tok.value)
        pieces = self._wrap_pieces(text, width, nobreak)
        result = pieces[idx - 1] if idx <= len(pieces) else ""
        env[name] = ("str", result)
        return [f"_M[{name!r}] = {result!r}"]

    def _list_macname(self, raw: str):
        """Parse `name`, `local(name)` or `global(name)` plus the remaining text."""
        m = re.match(
            r"(?:(local|global)\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)|([A-Za-z_][A-Za-z0-9_]*))\s*(.*)$",
            raw,
            re.I | re.S,
        )
        if not m:
            raise Unsupported("list needs a macro name")
        if m.group(1):
            env = self.globals if m.group(1).lower() == "global" else self.locals
            mname = m.group(2)
        else:
            env = self.locals
            mname = m.group(3)
        return env, mname, m.group(4).strip()

    def _ext_list(self, name: str, argstr: str, env: dict) -> list[str]:
        directives = {"uniq", "dups", "sort", "rsort", "retokenize", "retok", "clean", "sizeof", "posof"}
        head = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", argstr)
        if head and head.group(1).lower() in directives:
            directive = head.group(1).lower()
            tail = argstr[head.end() :].strip()
            if directive == "posof":
                pm = re.match(r"(.*?)\s+in\s+(.+)$", tail, re.S)
                if not pm:
                    raise Unsupported("list posof needs '\"element\" in macname'")
                needle = self._macro_string_arg(pm.group(1).strip())
                oenv, oname, leftover = self._list_macname(pm.group(2))
                if leftover:
                    raise Unsupported("malformed list posof")
                hay = self._list_tokens(self._static_macro_value(oenv, oname, "list"))
                pos = next((i + 1 for i, (_raw, v) in enumerate(hay) if v == needle), 0)
                result = str(pos)
            else:
                oenv, oname, leftover = self._list_macname(tail)
                if leftover:
                    raise Unsupported(f"malformed list {directive}")
                target = self._list_tokens(self._static_macro_value(oenv, oname, "list"))
                if directive == "uniq":
                    seen: set = set()
                    kept = []
                    for raw, v in target:
                        if v not in seen:
                            seen.add(v)
                            kept.append((raw, v))
                    result = " ".join(raw for raw, _v in kept)
                elif directive == "dups":
                    seen = set()
                    kept = []
                    for raw, v in target:
                        if v in seen:
                            kept.append((raw, v))
                        else:
                            seen.add(v)
                    result = " ".join(raw for raw, _v in kept)
                elif directive == "sort":
                    result = " ".join(raw for raw, _v in sorted(target, key=lambda t: t[1]))
                elif directive == "rsort":
                    result = " ".join(raw for raw, _v in sorted(target, key=lambda t: t[1], reverse=True))
                elif directive in ("retokenize", "retok"):
                    result = " ".join(raw for raw, _v in target)
                elif directive == "clean":
                    parts = []
                    for _raw, v in target:
                        if not re.search(r"[\s\"]", v):
                            parts.append(v)
                        elif '"' not in v:
                            parts.append(f'"{v}"')
                        else:
                            parts.append('`"' + v + '"\'')
                    result = " ".join(parts)
                else:  # sizeof
                    result = str(len(target))
        else:
            src_env, src_name, rest = self._list_macname(argstr)
            elems = self._list_tokens(self._static_macro_value(src_env, src_name, "list"))
            om = re.match(r"(===|==|\||&|-|in)\s*(.+)$", rest, re.S)
            if not om:
                raise Unsupported("list needs a directive or a set operation")
            op = om.group(1)
            oenv, oname, leftover = self._list_macname(om.group(2))
            if leftover:
                raise Unsupported("malformed list set operation")
            other = self._list_tokens(self._static_macro_value(oenv, oname, "list"))
            a_vals = [v for _raw, v in elems]
            b_vals = [v for _raw, v in other]
            if op == "|":
                counts_a: dict = {}
                for v in a_vals:
                    counts_a[v] = counts_a.get(v, 0) + 1
                used: dict = {}
                extra = []
                for raw, v in other:
                    used[v] = used.get(v, 0) + 1
                    if used[v] > counts_a.get(v, 0):
                        extra.append(raw)
                result = " ".join([raw for raw, _v in elems] + extra)
            elif op == "&":
                counts_b: dict = {}
                for v in b_vals:
                    counts_b[v] = counts_b.get(v, 0) + 1
                used = {}
                kept = []
                for raw, v in elems:
                    if used.get(v, 0) < counts_b.get(v, 0):
                        used[v] = used.get(v, 0) + 1
                        kept.append(raw)
                result = " ".join(kept)
            elif op == "-":
                remaining = {v: b_vals.count(v) for v in set(b_vals)}
                kept = []
                for raw, v in elems:
                    if remaining.get(v, 0) > 0:
                        remaining[v] -= 1
                    else:
                        kept.append(raw)
                result = " ".join(kept)
            elif op == "==":
                result = "1" if a_vals == b_vals else "0"
            elif op == "===":
                result = "1" if sorted(a_vals) == sorted(b_vals) else "0"
            else:  # in: every element of the left list is found in the right
                counts_b = {}
                for v in b_vals:
                    counts_b[v] = counts_b.get(v, 0) + 1
                need: dict = {}
                for v in a_vals:
                    need[v] = need.get(v, 0) + 1
                result = "1" if all(k <= counts_b.get(v, 0) for v, k in need.items()) else "0"

        env[name] = ("str", result)
        return [f"_M[{name!r}] = {result!r}"]

    def _try_fold_number(self, py: str):
        try:
            tree = ast.parse(py, mode="eval")
        except SyntaxError:
            return None

        def ok(node):
            if isinstance(node, ast.Expression):
                return ok(node.body)
            if isinstance(node, ast.Constant):
                return isinstance(node.value, (int, float))
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                return ok(node.left) and ok(node.right)
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
                return ok(node.operand)
            return False

        if not ok(tree):
            return None
        try:
            val = eval(compile(tree, "<local>", "eval"), {"__builtins__": {}}, {})
        except Exception:
            return None
        return self._fmt_num_literal(float(val))

    def cmd_local(self, text, toks, stmt):
        return self._local_global(text, toks, stmt, False)

    def cmd_global(self, text, toks, stmt):
        return self._local_global(text, toks, stmt, True)

    def cmd_tempvar(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        names = self._var_tokens(body)
        lines = []
        for nm in names:
            self.temp_n += 1
            gen_name = f"__temp{self.temp_n}"
            self.locals[nm] = ("str", gen_name)
            lines.append(f"# tempvar {nm} -> {gen_name}")
        return lines

    def cmd_tempname(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        names = self._var_tokens(body)
        lines = []
        for nm in names:
            self.temp_n += 1
            gen_name = f"__temp{self.temp_n}"
            self.locals[nm] = ("str", gen_name)
            lines.append(f"# tempname {nm} -> {gen_name}")
        return lines

    def cmd_gettoken(self, text, toks, stmt):
        rest = text[toks[0].end :].strip()
        rtoks = lex_statement(rest)
        colon_idx = None
        for i, t in enumerate(rtoks):
            if t.depth == 0 and t.value == ":":
                colon_idx = i
                break
        if colon_idx is None:
            raise Unsupported("gettoken needs ':'")
        names = [t.value for t in rtoks[:colon_idx] if t.type == "NAME"]
        if not names or any(not VAR_RE.match(n) for n in names):
            raise Unsupported("gettoken needs plain macro names before ':'")
        src_toks = rtoks[colon_idx + 1 :]
        if len(src_toks) != 1 or src_toks[0].type != "NAME":
            raise Unsupported("gettoken source must be one macro name")
        src = src_toks[0].value
        if "__S" in src:
            raise Unsupported("gettoken source is dynamic")
        entry = self.locals.get(src)
        if entry is not None and entry[0] == "str":
            toks_list = entry[1].split()
            lines = []
            for i, nm in enumerate(names):
                if len(names) == 1:
                    val = toks_list[0] if toks_list else ""
                elif i < len(names) - 1:
                    val = toks_list[i] if i < len(toks_list) else ""
                else:
                    val = " ".join(toks_list[i:]) if i < len(toks_list) else ""
                self.locals[nm] = ("str", val)
                lines.append(f"_M[{nm!r}] = {val!r}")
            return lines
        lines = [f"_gettoken({names!r}, {src!r})"]
        for nm in names:
            self.locals[nm] = ("py", f"_M.get({nm!r}, '')")
        return lines

    def cmd_confirm(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("confirm with options is not supported")
        words = body.strip().split()
        if len(words) == 2 and words[0].lower() == "matrix" and VAR_RE.match(words[1]) and "__S" not in words[1]:
            return [f"_confirm_matrix({words[1]!r})"]
        raise Unsupported("only `confirm matrix name` is supported")

    # -- matrix expressions ---------------------------------------------------
    # RHS grammar: concatenation binds loosest (comma = horizontal,
    # backslash = vertical), then +/-, then subscripts M[spec,spec],
    # then primaries (names, e(b)/e(V), J(...), nullmat(...), numbers).

    def _mat_tokenize(self, text):
        toks = _MAT_TOKEN_RE.findall(text)
        joined = "".join(toks)
        if re.sub(r"\s+", "", text) != joined:
            raise Unsupported(f"matrix expression {text!r} could not be tokenized")
        return toks

    def _mat_rhs_py(self, text):
        self._mtoks = self._mat_tokenize(text)
        self._mpos = 0
        py = self._mat_parse_vcat()
        if self._mpos != len(self._mtoks):
            raise Unsupported(f"matrix expression {text!r}: trailing tokens")
        return py

    def _mat_peek(self):
        return self._mtoks[self._mpos] if self._mpos < len(self._mtoks) else None

    def _mat_next(self):
        t = self._mtoks[self._mpos]
        self._mpos += 1
        return t

    def _mat_expect(self, tok):
        if self._mat_peek() != tok:
            raise Unsupported(f"matrix expression: expected {tok!r}, found {self._mat_peek()!r}")
        self._mpos += 1

    def _mat_parse_vcat(self):
        py = self._mat_parse_hcat()
        while self._mat_peek() == "\\":
            self._mat_next()
            rhs = self._mat_parse_hcat()
            py = f"_mat_vconcat({py}, {rhs})"
        return py

    def _mat_parse_hcat(self):
        py = self._mat_parse_add()
        while self._mat_peek() == ",":
            self._mat_next()
            rhs = self._mat_parse_add()
            py = f"_mat_hconcat({py}, {rhs})"
        return py

    def _mat_parse_add(self):
        py = self._mat_parse_postfix()
        while self._mat_peek() in ("+", "-"):
            op = self._mat_next()
            rhs = self._mat_parse_postfix()
            py = f"_mat_arith({py}, {op!r}, {rhs})"
        return py

    def _mat_parse_postfix(self):
        py = self._mat_parse_primary()
        while self._mat_peek() == "[":
            self._mat_next()
            rspec = self._mat_parse_spec()
            self._mat_expect(",")
            cspec = self._mat_parse_spec()
            self._mat_expect("]")
            py = f"_mat_subset({py}, {rspec}, {cspec})"
        return py

    def _mat_is_item_start(self, t):
        return (
            t == "-"
            or t.startswith('"')
            or bool(re.fullmatch(r"__S\d+__", t))
            or bool(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t))
            or bool(re.fullmatch(r"\d+(\.\d*)?", t))
        )

    def _mat_parse_spec(self):
        if self._mat_peek() == "..":
            self._mat_next()
            return '("all",)'
        first = self._mat_parse_spec_item()
        if first.startswith('("eq",') and self._mat_peek() in (",", "]"):
            return first
        if self._mat_peek() == "..":
            self._mat_next()
            second = self._mat_parse_spec_item()
            return f'("range", {first}, {second})'
        items = [first]
        while True:
            t = self._mat_peek()
            if t is None or not self._mat_is_item_start(t):
                break
            items.append(self._mat_parse_spec_item())
        return f'("list", [{", ".join(items)}])'

    def _mat_parse_spec_item(self):
        t = self._mat_next()
        if t == "-":
            t2 = self._mat_next()
            if not re.fullmatch(r"\d+(\.\d*)?", t2):
                raise Unsupported("matrix subscript: '-' needs a number")
            return repr(-int(float(t2)))
        if t.startswith('"'):
            content = self._decode_stata_string(t)
            m = re.fullmatch(r"\{(__S\d+__)\}(.*)|(__S\d+__)(.*)", content, re.DOTALL)
            if m:
                stok = m.group(1) or m.group(3)
                suffix = m.group(2) if m.group(1) else m.group(4)
                code = self.sentinels.get(stok)
                if code is None:
                    raise Unsupported("matrix subscript string has unknown dynamic content")
                return f'("eq", ({code}) + {suffix!r})'
            if "__S" in content:
                raise Unsupported("matrix subscript string has dynamic content in unsupported position")
            if content.endswith(":"):
                return f'("eq", {content!r})'
            return repr(content)
        if re.fullmatch(r"__S\d+__", t):
            code = self.sentinels.get(t)
            if code is None:
                raise Unsupported("matrix subscript has unknown dynamic content")
            expr = f"({code})"
            while self._mat_peek() in ("+", "-"):
                save = self._mpos
                op = self._mat_next()
                nt = self._mat_peek()
                if nt is not None and re.fullmatch(r"\d+(\.\d+)?", nt):
                    self._mat_next()
                    expr = f"{expr} {op} {nt}"
                else:
                    self._mpos = save
                    break
            return f'("expr", {expr})'
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            return repr(t)
        if re.fullmatch(r"\d+(\.\d*)?", t):
            fv = float(t)
            if not fv.is_integer():
                raise Unsupported("matrix subscript index must be an integer")
            return repr(int(fv))
        raise Unsupported(f"matrix subscript: unexpected token {t!r}")

    def _mat_parse_arg_text(self):
        parts = []
        depth = 0
        while True:
            t = self._mat_peek()
            if t is None:
                raise Unsupported("matrix expression: unterminated '('")
            if depth == 0 and t in (",", ")"):
                break
            if t in ("(", "["):
                depth += 1
            elif t in (")", "]"):
                depth -= 1
            parts.append(self._mat_next())
        return " ".join(parts)

    def _mat_parse_primary(self):
        t = self._mat_peek()
        if t is None:
            raise Unsupported("matrix expression: unexpected end")
        if t == "(":
            self._mat_next()
            py = self._mat_parse_vcat()
            self._mat_expect(")")
            return py
        if t == "-":
            self._mat_next()
            inner = self._mat_parse_primary()
            return f"_mat_arith(_mat_scalar(0.0), '-', {inner})"
        self._mat_next()
        if re.fullmatch(r"e\([bV]\)", t):
            return f"_e_matrix({t[2]!r})"
        if re.fullmatch(r"__S\d+__", t):
            raise Unsupported("dynamic matrix operand is not supported")
        if t.startswith('"'):
            raise Unsupported("string literal is not a matrix")
        if re.fullmatch(r"\d+(\.\d*)?([eE][-+]?\d+)?|\.\d+([eE][-+]?\d+)?", t):
            return f"_mat_scalar({t!r})"
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", t):
            lname = t.lower()
            if lname == "j" and self._mat_peek() == "(":
                self._mat_next()
                args = []
                while True:
                    args.append(self._mat_parse_arg_text())
                    if self._mat_peek() == ",":
                        self._mat_next()
                        continue
                    break
                self._mat_expect(")")
                if len(args) not in (2, 3):
                    raise Unsupported("J() needs 2-3 arguments")
                return f"_mat_J({', '.join(self._expr(a) for a in args)})"
            if lname == "nullmat" and self._mat_peek() == "(":
                self._mat_next()
                nm = self._mat_next()
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", nm):
                    raise Unsupported("nullmat() needs a plain matrix name")
                self._mat_expect(")")
                return f"_mat_null({nm!r})"
            if self._mat_peek() == "(":
                raise Unsupported(f"matrix function {t}() is not supported")
            return f"_mat_get({t!r})"
        raise Unsupported(f"matrix expression: unexpected token {t!r}")

    def cmd_matrix(self, text, toks, stmt):
        rest = text[toks[0].end :].strip()
        low = rest.lower()
        for kw, full in (("rown", "rownames"), ("coln", "colnames")):
            matched = None
            for form in (full, kw):
                if low.startswith(form) and (len(rest) == len(form) or rest[len(form)].isspace()):
                    matched = form
                    break
            if matched is not None:
                tail = rest[len(matched) :].strip()
                ttoks = lex_statement(tail)
                if len(ttoks) < 3 or ttoks[0].type != "NAME" or ttoks[1].value != "=":
                    raise Unsupported(f"mat {kw} needs `name = names`")
                mname = ttoks[0].value
                if "__S" in mname:
                    raise Unsupported("mat rown/coln name is dynamic")
                rhs = tail[ttoks[1].end :].strip()
                fn = "_mat_set_rownames" if kw == "rown" else "_mat_set_colnames"
                if re.fullmatch(r"__S\d+__", rhs):
                    code = self.sentinels.get(rhs)
                    if code is None:
                        raise Unsupported("mat rown/coln names have unknown dynamic content")
                    return [f"{fn}({mname!r}, ({code}))"]
                if "__S" in rhs:
                    raise Unsupported("mat rown/coln names are dynamic")
                return [f"{fn}({mname!r}, {rhs!r})"]
        if low == "list" or low.startswith("list "):
            nm = rest[4:].strip()
            msrc = re.fullmatch(r"([er])\((b|V)\)", nm, re.I)
            if msrc:
                sletter, skey = msrc.group(1).lower(), msrc.group(2)
                py = f"_e_matrix({skey!r})" if sletter == "e" else f"_r.get({skey!r})"
                return [f"_mat_list_src({py}, {nm!r})"]
            if not VAR_RE.match(nm) or "__S" in nm:
                raise Unsupported("mat list needs a plain matrix name")
            return [f"_mat_list({nm!r})"]
        rtoks = lex_statement(rest)
        if len(rtoks) < 3 or rtoks[0].type != "NAME" or rtoks[1].value != "=":
            raise Unsupported("only `mat NAME = expr`, `mat rown/coln NAME = names`, and `mat list NAME` are supported")
        mname = rtoks[0].value
        if "__S" in mname:
            raise Unsupported("matrix name is dynamic")
        rhs = rest[rtoks[1].end :].strip()
        return [f"_mat_set({mname!r}, {self._mat_rhs_py(rhs)})"]

    def cmd_ereturn(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("ereturn with options is not supported")
        words = body.strip().split(None, 1)
        if not words:
            raise Unsupported("ereturn needs a subcommand")
        sub = words[0].lower()
        rest = words[1] if len(words) > 1 else ""
        if sub == "post":
            names = rest.split()
            if not (1 <= len(names) <= 2) or any("__S" in n or not VAR_RE.match(n) for n in names):
                raise Unsupported("eret post needs one or two plain matrix names")
            if len(names) == 1:
                return [f"_eret_post({names[0]!r})"]
            return [f"_eret_post({names[0]!r}, {names[1]!r})"]
        if sub == "local":
            ltoks = lex_statement(rest)
            if len(ltoks) < 2 or ltoks[0].type != "NAME":
                raise Unsupported("eret local needs a name and a value")
            lname = ltoks[0].value
            val_text = rest[ltoks[0].end :].strip()
            vtoks = lex_statement(val_text)
            if len(vtoks) == 1 and vtoks[0].type == "STRING":
                py = self._string_py(val_text)
            else:
                py = f"_stringify({self._expr(val_text)})"
            return [f"_eret_local({lname!r}, {py})"]
        if sub == "scalar":
            stoks = lex_statement(rest)
            if len(stoks) < 2 or stoks[0].type != "NAME":
                raise Unsupported("eret scalar needs a name and an expression")
            sname = stoks[0].value
            expr_text = rest[stoks[0].end :].strip()
            if expr_text.startswith("="):
                expr_text = expr_text[1:].strip()
            if not expr_text:
                raise Unsupported("eret scalar needs an expression")
            return [f"_eret_scalar({sname!r}, ({self._expr(expr_text)}))"]
        raise Unsupported(f"ereturn {sub} is not supported")

    def cmd_tempfile(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        names = self._var_tokens(body)
        lines = []
        for nm in names:
            self.temp_n += 1
            gen_name = f"__doport_temp{self.temp_n}.dta"
            self.locals[nm] = ("str", gen_name)
            lines.append(f"# tempfile {nm} -> {gen_name}")
        return lines

    # -- estimation ------------------------------------------------------------

    def _parse_factor_component(self, part: str):
        part = part.strip()
        m = re.fullmatch(r"(\d+)\.([A-Za-z_][A-Za-z0-9_]*)", part)
        if m:
            return ("dummy", m.group(2), int(m.group(1)))
        m = FACTOR_COMP_RE.fullmatch(part)
        if not m:
            raise Unsupported(f"unsupported varlist term {part!r}")
        kind, var = m.group("kind"), m.group("var")
        if kind is None:
            return ("c", var)
        if kind == "c":
            return ("c", var)
        if kind == "i":
            return ("i", var, None)
        if kind.startswith("ib"):
            return ("i", var, int(kind[2:]))
        if re.fullmatch(r"i\d+", kind):
            return ("i", var, int(kind[1:]))
        raise Unsupported(f"factor operator {kind}. is not supported (bn./o./b. unchecked)")

    def _term_specs(self, token: str) -> list:
        """Expand one varlist token to term specs.

        `##` is factorial: a##b -> a + b + a#b (all non-empty subsets).
        `#` alone is the interaction only: a#b.
        """
        token = token.strip()
        if "*" in token or "(" in token:
            raise Unsupported(f"wildcard/functional varlist terms are not supported: {token!r}")
        parts = re.split(r"(##|#)", token)
        if len(parts) == 1:
            return [self._parse_factor_component(token)]
        comps_raw = parts[0::2]
        seps = parts[1::2]
        comps = tuple(self._parse_factor_component(c) for c in comps_raw)
        # Stata factor notation: a plain variable inside #/## is categorical;
        # only an explicit c. prefix makes it continuous there.
        comps = tuple(
            ("i", comp[1], None) if comp[0] == "c" and not raw.strip().startswith("c.") else comp
            for raw, comp in zip(comps_raw, comps)
        )
        for comp in comps:
            if comp[0] == "dummy":
                raise Unsupported("level-specific terms inside interactions are not supported")
        if all(s == "#" for s in seps):
            return [("inter", comps, True)]
        if not all(s == "##" for s in seps):
            raise Unsupported("mixed ## and # in one term is not supported")
        specs: list = []
        for size in range(1, len(comps) + 1):
            for subset in combinations(range(len(comps)), size):
                sub = tuple(comps[i] for i in subset)
                if size == 1:
                    specs.append(sub[0])
                else:
                    specs.append(("inter", sub, False))
        return specs

    def _estimation(self, text, toks, stmt, family, fe_mode=None, or_display=False):
        """fe_mode: None | 'absorb1' (areg) | 'absorbN' (reghdfe) | 'xtfe'"""
        body, options = self._body_and_options(text, toks)
        qual = self._split_qualifiers(body)
        if qual["weight"] and fe_mode:
            pass  # weights allowed below through generic path
        wtype, wpy, wnotes = self._weight_code(qual["weight"]) if qual["weight"] else (None, None, [])
        terms = self._var_tokens(qual["main"]) if qual["main"] else []
        if len(terms) < 2:
            raise Unsupported("estimation needs a dependent variable and at least one regressor")
        depvar = self._require_plain_var(terms[0])
        specs = []
        for t in terms[1:]:
            specs.extend(self._term_specs(t))
        cluster_vars: list[str] = []
        vce = "unadjusted"
        add_const = True
        level = 95
        fe_vars: list[str] = []
        panel_var = None
        xtre = False
        offset_py = None
        display_ignore = {
            "nolog", "noheader", "nolegend", "noprompt", "nofootnote", "coeflegend",
            "noomitted", "omitted", "baselevels", "allbaselevels", "noskip", "sums",
            "vsquish", "nose", "nocnsreturn", "or", "irr", "nooutheader", "check", "show",
        }
        ml_ignore = {"iterate", "maxiter", "technique", "difficult"}
        allowed = display_ignore | {
            "robust", "cluster", "vce", "nocons", "noconstant", "level",
        }
        if fe_mode == "absorb1":
            allowed |= {"absorb"}
        elif fe_mode == "absorbN":
            allowed |= {"absorb", "compact", "keepsingletons", "tol", "dof", "residuals", "savefe", "fe", "noconstant"}
        elif fe_mode == "xtfe":
            allowed |= {"fe", "re", "i", "t", "rhos", "theta"}
        elif fe_mode == "xtlogit":
            allowed |= {"fe", "re", "pa", "i", "t", "intmethod", "intpoints"}
        if family in ("logit", "probit", "poisson", "nbreg", "xtlogit"):
            allowed |= ml_ignore
        if family in ("logit", "probit", "poisson", "nbreg"):
            allowed |= {"offset", "exposure"}
        if fe_mode == "absorbN":
            for bad in ("residuals", "savefe", "dof"):
                if bad in options:
                    raise Unsupported(f"reghdfe {bad}() is not supported")
        self._check_options(options, allowed)
        if "cluster" in options:
            cv = self._var_tokens(str(options["cluster"]))
            if len(cv) not in (1, 2):
                raise Unsupported("cluster() takes one or two variables")
            cluster_vars = [self._require_plain_var(v) for v in cv]
            vce = "cluster"
        if "vce" in options:
            varg = self._split_ws_top(str(options["vce"]))
            if not varg:
                raise Unsupported("vce() needs an argument")
            v0 = varg[0].lower()
            if v0 == "robust":
                vce = "robust"
            elif v0 in ("hc1", "hc2", "hc3"):
                vce = v0
            elif v0 == "unadjusted":
                vce = "unadjusted"
            elif v0 == "cluster":
                if len(varg) not in (2, 3):
                    raise Unsupported("vce(cluster var...) needs one or two cluster variables")
                cluster_vars = [self._require_plain_var(v) for v in varg[1:]]
                vce = "cluster"
            else:
                raise Unsupported(f"vce({varg[0]}) is not supported")
        if "or" in options and family not in ("logit", "xtlogit"):
            raise Unsupported("or is only supported after logit/logistic/xtlogit")
        if "irr" in options and family not in ("nbreg", "poisson"):
            raise Unsupported("irr is only supported after poisson/nbreg")
        or_flag = bool(or_display) or "or" in options
        irr_flag = family in ("nbreg", "poisson") and "irr" in options
        if "robust" in options and vce != "cluster":
            vce = "robust"
        if "nocons" in options or "noconstant" in options:
            add_const = False
        if "level" in options:
            try:
                level = float(str(options["level"]).strip())
            except ValueError:
                raise Unsupported("level() must be a literal number")
        if family == "ologit":
            add_const = False
        if fe_mode == "absorb1":
            if "absorb" not in options:
                raise Unsupported("areg needs absorb()")
            fe_vars = self._var_tokens(str(options["absorb"]))
            if len(fe_vars) != 1:
                raise Unsupported("areg absorb() takes one variable")
            self._require_plain_var(fe_vars[0])
        elif fe_mode == "absorbN":
            if "absorb" not in options:
                raise Unsupported("reghdfe needs absorb()")
            fe_vars = self._var_tokens(str(options["absorb"]))
            for v in fe_vars:
                self._require_plain_var(v)
        elif fe_mode == "xtfe":
            if "fe" in options and "re" in options:
                raise Unsupported("xtreg, fe and re cannot be combined")
            if "i" in options:
                iv = self._var_tokens(str(options["i"]))
                if len(iv) != 1:
                    raise Unsupported("xtreg i() needs one variable")
                panel_var = self._require_plain_var(iv[0])
            elif self.panel_var:
                panel_var = self.panel_var
            else:
                raise Unsupported("xtreg needs xtset or i(panelvar)")
            if "fe" in options:
                fe_vars = [panel_var]
            else:
                xtre = True
        elif fe_mode == "xtlogit":
            if "pa" in options:
                raise Unsupported("xtlogit, pa is not supported")
            if "fe" in options and "re" in options:
                raise Unsupported("xtlogit, fe and re cannot be combined")
            if "i" in options:
                iv = self._var_tokens(str(options["i"]))
                if len(iv) != 1:
                    raise Unsupported("xtlogit i() needs one variable")
                panel_var = self._require_plain_var(iv[0])
            elif self.panel_var:
                panel_var = self.panel_var
            else:
                raise Unsupported("xtlogit needs xtset or i(panelvar)")
            if "fe" in options:
                fe_vars = [panel_var]
            else:
                fe_vars = []
        if "offset" in options:
            if family not in ("logit", "probit", "poisson", "nbreg"):
                raise Unsupported("offset() only supported for logit/probit/poisson/nbreg")
            offset_py = f"np.log(({self._expr(str(options['offset']).strip())}))"
        if "exposure" in options:
            if family not in ("poisson", "nbreg"):
                raise Unsupported("exposure() only supported for poisson/nbreg")
            offset_py = f"np.log(({self._expr(str(options['exposure']).strip())}))"
        mask = self._mask_code(qual)
        self.last_specs = specs
        self.last_fe_vars = fe_vars
        self._last_family = family
        if len(cluster_vars) == 2 and family != "ols":
            raise Unsupported("multi-way clustering is only supported for linear models in v1")
        _svy_on = getattr(self, "_svy_active", 0) > 0
        if _svy_on:
            if family not in ("ols", "logit", "probit", "poisson"):
                raise Unsupported(f"svy: prefix is not supported for family {family} in v1")
            if fe_vars or xtre:
                raise Unsupported("svy: prefix with fixed/random effects is not supported in v1")
            if wpy:
                raise Unsupported("svy: commands take weights from svyset, not from the command")
            if vce != "unadjusted" or cluster_vars:
                raise Unsupported("svy: commands do not take vce()/cluster() options")
        kwargs = []
        if fe_vars:
            kwargs.append(f"fe_vars={fe_vars!r}")
        if cluster_vars:
            kwargs.append(f"cluster_vars={cluster_vars!r}")
        kwargs.append(f"vce={vce!r}")
        if wpy:
            kwargs.append(f"weights=({wpy})")
            kwargs.append(f"weight_type={wtype!r}")
        kwargs.append(f"add_const={add_const}")
        if panel_var:
            kwargs.append(f"panel_var={panel_var!r}")
        kwargs.append(f"level={level!r}")
        if offset_py:
            kwargs.append(f"offset=({offset_py})")
        if irr_flag:
            kwargs.append("irr=True")
        if or_flag:
            kwargs.append("or_display=True")
        if mask:
            kwargs.append(f"sample_mask=({mask})")
        if _svy_on:
            kwargs.append("svy=True")
            subpop_code = getattr(self, "_svy_subpop", None)
            if subpop_code:
                kwargs.append(f"svy_subpop=({subpop_code})")
        if xtre:
            if wpy:
                raise Unsupported("weighted xtreg, re is not supported")
            if vce != "unadjusted":
                raise Unsupported("xtreg, re with vce() options is not supported (conventional only)")
            re_kwargs = [f"level={level!r}"]
            if not add_const:
                re_kwargs.append("add_const=False")
            if mask:
                re_kwargs.append(f"sample_mask=({mask})")
            re_call = f"_fit_xtreg_re({depvar!r}, {specs!r}, {panel_var!r}, " + ", ".join(re_kwargs) + ")"
            return wnotes + [f"_last = {re_call}", "_print_est(_last)"]
        if family == "xtlogit":
            if wpy:
                raise Unsupported("weighted xtlogit is not supported")
            if vce != "unadjusted":
                raise Unsupported("xtlogit with vce() options is not supported (conventional only)")
            if "fe" in options:
                if "intmethod" in options or "intpoints" in options:
                    raise Unsupported("xtlogit intmethod()/intpoints() are only supported with random effects")
                fe_kwargs = [f"level={level!r}"]
                if or_flag:
                    fe_kwargs.append("or_display=True")
                if mask:
                    fe_kwargs.append(f"sample_mask=({mask})")
                fe_call = f"_fit_xtlogit_fe({depvar!r}, {specs!r}, {panel_var!r}, " + ", ".join(fe_kwargs) + ")"
                return wnotes + [f"_last = {fe_call}", "_print_est(_last)"]
            intpoints = 12
            if "intpoints" in options:
                ipv = str(options["intpoints"]).strip()
                if not re.fullmatch(r"\d+", ipv):
                    raise Unsupported("xtlogit intpoints() must be an integer")
                intpoints = int(ipv)
            intmethod = "mvaghermite"
            if "intmethod" in options:
                intmethod = str(options["intmethod"]).strip().lower()
                if intmethod not in ("mvaghermite", "ghermite"):
                    raise Unsupported("xtlogit intmethod() must be mvaghermite or ghermite")
            re_kwargs = [
                f"level={level!r}",
                f"add_const={add_const}",
                f"intpoints={intpoints}",
                f"intmethod={intmethod!r}",
            ]
            if or_flag:
                re_kwargs.append("or_display=True")
            if mask:
                re_kwargs.append(f"sample_mask=({mask})")
            re_call = f"_fit_xtlogit_re({depvar!r}, {specs!r}, {panel_var!r}, " + ", ".join(re_kwargs) + ")"
            return wnotes + [f"_last = {re_call}", "_print_est(_last)"]
        call = f"_fit_model({depvar!r}, {specs!r}, family={family!r}, " + ", ".join(kwargs) + ")"
        return wnotes + [f"_last = {call}", "_print_est(_last)"]

    def cmd_regress(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "ols")

    def cmd_ivregress(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"vce", "cluster", "robust", "small"})
        if "small" in options and str(options["small"]).strip() not in ("", "small"):
            raise Unsupported("ivregress small option malformed")
        small = "small" in options
        cluster_var = None
        vce = "unadjusted"
        if "cluster" in options:
            cv = self._var_tokens(str(options["cluster"]))
            if len(cv) != 1:
                raise Unsupported("ivregress cluster() needs one variable")
            cluster_var = self._require_plain_var(cv[0])
            vce = "cluster"
        if "vce" in options:
            varg = self._split_ws_top(str(options["vce"]))
            if not varg:
                raise Unsupported("vce() needs an argument")
            v0 = varg[0].lower()
            if v0 == "robust":
                vce = "robust"
            elif v0 == "unadjusted":
                vce = "unadjusted"
            elif v0 == "cluster":
                if len(varg) != 2:
                    raise Unsupported("ivregress vce(cluster var) needs one cluster variable (multi-way clustering not supported for IV)")
                cluster_var = self._require_plain_var(varg[1])
                vce = "cluster"
            else:
                raise Unsupported(f"ivregress vce({varg[0]}) is not supported (hc1/hc2/hc3 n/a for IV)")
        if "robust" in options and vce != "cluster":
            vce = "robust"
        qual = self._split_qualifiers(body)
        main = qual["main"].strip()
        em = re.match(r"(2sls|liml|gmm|cue)\b", main, re.IGNORECASE)
        if not em:
            raise Unsupported("malformed ivregress (missing estimator keyword)")
        estimator = em.group(1).lower()
        if estimator not in ("2sls", "liml"):
            raise Unsupported(f"ivregress estimator '{estimator}' is not supported (2sls/liml only)")
        main = main[em.end() :].strip()
        mtoks = lex_statement(main)
        lparen = next((t for t in mtoks if t.type == "LPAR" and t.depth == 0), None)
        if lparen is None:
            raise Unsupported("ivregress needs (endogenous = instruments)")
        depth = 0
        rparen = None
        for t in mtoks:
            if t is lparen:
                depth = 1
                continue
            if depth:
                if t.type == "LPAR":
                    depth += 1
                elif t.type == "RPAR":
                    depth -= 1
                    if depth == 0:
                        rparen = t
                        break
        if rparen is None or main[rparen.end :].strip():
            raise Unsupported("malformed ivregress endogenous/instrument parentheses")
        head = main[: lparen.start].strip()
        inner = main[lparen.end : rparen.start]
        itoks = lex_statement(inner)
        eq = next((t for t in itoks if t.type == "EQUAL" and t.depth == 0), None)
        if eq is None:
            raise Unsupported("ivregress parentheses need endogenous = instruments")
        endog_terms = self._var_tokens(inner[:eq.start])
        instr_terms = self._var_tokens(inner[eq.end :])
        if not endog_terms or not instr_terms:
            raise Unsupported("ivregress needs endogenous and instrument lists")
        for v in endog_terms:
            if not VAR_RE.match(v):
                raise Unsupported(f"endogenous regressor {v!r} must be a plain variable")
        head_terms = self._var_tokens(head) if head else []
        if not head_terms:
            raise Unsupported("ivregress needs a dependent variable")
        depvar = self._require_plain_var(head_terms[0])
        exog_specs: list = []
        for t in head_terms[1:]:
            exog_specs.extend(self._term_specs(t))
        endog_specs = [("c", v) for v in endog_terms]
        specs = endog_specs + exog_specs
        instr_specs: list = []
        for t in instr_terms:
            instr_specs.extend(self._term_specs(t))
        wtype, wpy, wnotes = self._weight_code(qual["weight"]) if qual["weight"] else (None, None, [])
        mask = self._mask_code(qual)
        self.last_specs = specs
        self.last_fe_vars = []
        self._last_family = "ivregress"
        kwargs = [f"estimator={estimator!r}", f"vce={vce!r}"]
        if cluster_var:
            kwargs.append(f"cluster_var={cluster_var!r}")
        if wpy:
            kwargs.append(f"weights=({wpy})")
            kwargs.append(f"weight_type={wtype!r}")
        if mask:
            kwargs.append(f"sample_mask=({mask})")
        if small:
            kwargs.append("small=True")
        call = f"_fit_iv({depvar!r}, {specs!r}, {exog_specs!r}, {instr_specs!r}, " + ", ".join(kwargs) + ")"
        return wnotes + [f"_last = {call}", "_print_est(_last)"]

    def cmd_logit(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "logit")

    def cmd_logistic(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "logit", or_display=True)

    def _glm_impl(self, text, toks, stmt, cmd_name="glm", forced_family=None, forced_link=None):
        body, options = self._body_and_options(text, toks)
        display_ignore = {
            "nolog", "noheader", "nolegend", "noprompt", "nofootnote", "coeflegend",
            "noomitted", "omitted", "baselevels", "allbaselevels", "noskip", "sums",
            "vsquish", "nose", "nocnsreturn", "nooutheader", "check", "show",
        }
        allowed = display_ignore | {
            "level", "nocons", "noconstant", "offset", "exposure", "vce",
            "iterate", "maxiter", "technique", "difficult",
        }
        if forced_family is None:
            allowed |= {"family", "link"}
        self._check_options(options, allowed)
        if "vce" in options:
            varg = self._var_tokens(str(options["vce"]))
            if not varg or varg[0].lower() != "conventional":
                raise Unsupported("glm only supports the conventional (OIM) VCE")
        if forced_family is not None:
            glm_family, denom_var, glm_link, power = forced_family[0], forced_family[1], forced_link, 1.0
        else:
            fam_toks = self._var_tokens(str(options.get("family", "gaussian")))
            if not fam_toks:
                raise Unsupported("glm family() needs a name")
            fam_map = {
                "binomial": "binomial", "b": "binomial", "bin": "binomial",
                "poisson": "poisson", "p": "poisson", "pois": "poisson",
                "gaussian": "gaussian", "normal": "gaussian", "gauss": "gaussian",
            }
            if fam_toks[0].lower() not in fam_map:
                raise Unsupported(f"glm family({fam_toks[0]}) is not supported (binomial/poisson/gaussian only)")
            glm_family = fam_map[fam_toks[0].lower()]
            denom_var = None
            if len(fam_toks) == 2:
                if glm_family != "binomial":
                    raise Unsupported("glm family denominator is only supported for binomial")
                denom_var = self._require_plain_var(fam_toks[1])
            elif len(fam_toks) > 2:
                raise Unsupported("glm family() takes at most a family and a denominator variable")
            if glm_family == "binomial":
                glm_link = "logit"
            elif glm_family == "gaussian":
                glm_link = "identity"
            else:
                glm_link = "log"
            power = 1.0
            if "link" in options:
                link_toks = self._var_tokens(str(options["link"]))
                if not link_toks:
                    raise Unsupported("glm link() needs a name")
                lname = link_toks[0].lower()
                link_map = {"logit": "logit", "l": "logit", "probit": "probit", "pr": "probit", "cloglog": "cloglog", "cl": "cloglog", "log": "log", "identity": "identity", "id": "identity"}
                if lname == "power":
                    if len(link_toks) != 2:
                        raise Unsupported("glm link(power #) needs a numeric value")
                    try:
                        power = float(link_toks[1])
                    except ValueError:
                        raise Unsupported("glm link(power #) needs a numeric value")
                    glm_link = "power"
                elif lname in link_map:
                    if len(link_toks) != 1:
                        raise Unsupported(f"glm link({link_toks[0]}) takes no argument")
                    glm_link = link_map[lname]
                else:
                    raise Unsupported(f"glm link({link_toks[0]}) is not supported")
            if glm_family == "gaussian" and glm_link != "identity":
                raise Unsupported("glm family(gaussian) only supports link(identity) in this subset")
        qual = self._split_qualifiers(body)
        wtype, wpy, wnotes = self._weight_code(qual["weight"]) if qual["weight"] else (None, None, [])
        if wtype == "iweight":
            raise Unsupported("glm does not support iweights")
        if glm_family == "gaussian" and qual["weight"]:
            raise Unsupported("glm family(gaussian) with weights is not supported")
        if glm_family == "gaussian" and ("offset" in options or "exposure" in options):
            raise Unsupported("glm family(gaussian) offset()/exposure() is not supported")
        terms = self._var_tokens(qual["main"]) if qual["main"] else []
        if len(terms) < 2:
            raise Unsupported("glm needs a dependent variable and at least one regressor")
        depvar = self._require_plain_var(terms[0])
        specs = []
        for t in terms[1:]:
            specs.extend(self._term_specs(t))
        level = 95
        if "level" in options:
            try:
                level = float(str(options["level"]).strip())
            except ValueError:
                raise Unsupported("level() must be a literal number")
        add_const = "nocons" not in options and "noconstant" not in options
        offset_py = None
        if "offset" in options:
            offset_py = self._expr(str(options["offset"]).strip())
        elif "exposure" in options:
            offset_py = f"np.log(({self._expr(str(options['exposure']).strip())}))"
        mask = self._mask_code(qual)
        self.last_specs = specs
        self.last_fe_vars = []
        self._last_family = "glm"
        kwargs = [f"glm_family={glm_family!r}", f"glm_link={glm_link!r}", f"power={power!r}", f"level={level!r}"]
        if denom_var:
            kwargs.append(f"denom_var={denom_var!r}")
        if wpy:
            kwargs.append(f"weights=({wpy})")
        if not add_const:
            kwargs.append("add_const=False")
        if offset_py:
            kwargs.append(f"offset=({offset_py})")
        if mask:
            kwargs.append(f"sample_mask=({mask})")
        if cmd_name == "cloglog":
            kwargs.append("recode_binary=True")
        kwargs.append(f"cmd_name={cmd_name!r}")
        call = f"_fit_glm({depvar!r}, {specs!r}, " + ", ".join(kwargs) + ")"
        return wnotes + [f"_last = {call}", "_print_est(_last)"]

    def cmd_glm(self, text, toks, stmt):
        return self._glm_impl(text, toks, stmt)

    def cmd_cloglog(self, text, toks, stmt):
        return self._glm_impl(text, toks, stmt, cmd_name="cloglog", forced_family=("binomial", None), forced_link="cloglog")

    def cmd_mlogit(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        display_ignore = {
            "nolog", "noheader", "nolegend", "noprompt", "nofootnote", "coeflegend",
            "noomitted", "omitted", "baselevels", "allbaselevels", "noskip", "sums",
            "vsquish", "nose", "nocnsreturn", "nooutheader", "check", "show",
        }
        allowed = display_ignore | {"level", "nocons", "noconstant", "baseoutcome", "rrr", "iterate", "maxiter", "technique", "difficult"}
        self._check_options(options, allowed)
        qual = self._split_qualifiers(body)
        if qual["weight"]:
            raise Unsupported("mlogit with weights is not supported")
        terms = self._var_tokens(qual["main"]) if qual["main"] else []
        if not terms:
            # redisplay form: `mlogit` / `mlogit, rrr`
            if self._last_family == "mlogit" and not (set(options) - display_ignore - {"rrr"}):
                lines = []
                if "rrr" in options:
                    lines.append("_mlogit_set_rrr(True)")
                return lines + ["_print_est(_last)"]
            raise Unsupported("mlogit needs a dependent variable and at least one regressor")
        if len(terms) < 2:
            raise Unsupported("mlogit needs a dependent variable and at least one regressor")
        depvar = self._require_plain_var(terms[0])
        specs = []
        for t in terms[1:]:
            specs.extend(self._term_specs(t))
        level = 95
        if "level" in options:
            try:
                level = float(str(options["level"]).strip())
            except ValueError:
                raise Unsupported("level() must be a literal number")
        base_py = None
        if "baseoutcome" in options:
            try:
                base_py = repr(float(str(options["baseoutcome"]).strip()))
            except ValueError:
                raise Unsupported("mlogit baseoutcome() must be a numeric outcome value")
        mask = self._mask_code(qual)
        self.last_specs = specs
        self.last_fe_vars = []
        self._last_family = "mlogit"
        kwargs = [f"level={level!r}"]
        if base_py is not None:
            kwargs.append(f"base={base_py}")
        if "rrr" in options:
            kwargs.append("rrr=True")
        if "nocons" in options or "noconstant" in options:
            kwargs.append("add_const=False")
        if mask:
            kwargs.append(f"sample_mask=({mask})")
        call = f"_fit_mlogit({depvar!r}, {specs!r}, " + ", ".join(kwargs) + ")"
        return [f"_last = {call}", "_print_est(_last)"]

    def cmd_probit(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "probit")

    def cmd_ologit(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "ologit")

    def cmd_nbreg(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "nbreg")

    def cmd_poisson(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "poisson")

    def cmd_areg(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "ols", fe_mode="absorb1")

    def cmd_reghdfe(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "ols", fe_mode="absorbN")

    def cmd_xtreg(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "ols", fe_mode="xtfe")

    def cmd_xtlogit(self, text, toks, stmt):
        return self._estimation(text, toks, stmt, "xtlogit", fe_mode="xtlogit")

    def cmd_xtset(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("xtset with options is not supported")
        parts = self._var_tokens(body)
        if not (1 <= len(parts) <= 2):
            raise Unsupported("xtset needs panel [time] variables")
        self.panel_var = self._require_plain_var(parts[0])
        self.time_var = self._require_plain_var(parts[1]) if len(parts) == 2 else None
        lines = [f"_panel_var = {self.panel_var!r}"]
        if self.time_var:
            lines.append(f"_time_var = {self.time_var!r}")
        return lines

    def cmd_svyset(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if "clear" in options:
            if str(body).strip():
                raise Unsupported("svyset, clear takes no other specifications")
            return ["_svyset(clear=True)"]
        self._check_options(options, {"strata", "fpc", "singleunit"})
        qual = self._split_qualifiers(body)
        if "||" in body:
            raise Unsupported("multi-stage svyset (||) is not supported in v1")
        main = qual["main"].strip()
        weight_name = None
        if qual["weight"]:
            m = re.match(r"^\s*(pweight|pw|iweight|iw)\s*=\s*(\S+)\s*$", qual["weight"])
            if not m or not VAR_RE.match(m.group(2)):
                raise Unsupported("svyset needs a plain pweight variable")
            weight_name = m.group(2)
        psu_name = None
        if main:
            parts = self._var_tokens(main)
            if len(parts) != 1:
                raise Unsupported("svyset needs at most one PSU variable in v1")
            psu_name = self._require_plain_var(parts[0])
            if psu_name == "_n":
                psu_name = None  # observations are the PSUs
        def _opt_var(key):
            if key not in options:
                return None
            v = str(options[key]).strip()
            if not VAR_RE.match(v):
                raise Unsupported(f"svyset {key}() needs a plain variable name")
            return v

        if not main and not weight_name and not options:
            return ["_svyset(show=True)"]
        singleunit = "missing"
        if "singleunit" in options:
            singleunit = str(options["singleunit"]).strip().lower()
            if singleunit not in ("missing", "certainty"):
                raise Unsupported(f"svyset singleunit({singleunit}) is not supported in v1")
        return [
            f"_svyset(psu={psu_name!r}, weight={weight_name!r}, "
            f"strata={_opt_var('strata')!r}, fpc={_opt_var('fpc')!r}, "
            f"singleunit={singleunit!r})"
        ]

    def cmd_mean(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"level"})
        level = 95
        if "level" in options:
            try:
                level = float(str(options["level"]).strip())
            except ValueError:
                raise Unsupported("level() must be a number")
        qual = self._split_qualifiers(body)
        if qual["weight"]:
            raise Unsupported("mean with weights is not supported (use svy: mean for survey weights)")
        vars_ = self._var_tokens(qual["main"]) if qual["main"] else []
        if not vars_:
            raise Unsupported("mean needs a varlist")
        for v in vars_:
            self._require_plain_var(v)
        if len(set(vars_)) != len(vars_):
            raise Unsupported("mean varlist repeats a variable")
        mask = self._mask_code(qual)
        kwargs = [f"level={level!r}"]
        if mask:
            kwargs.append(f"sample_mask=({mask})")
        if getattr(self, "_svy_active", 0) > 0:
            kwargs.append("svy=True")
            subpop_code = getattr(self, "_svy_subpop", None)
            if subpop_code:
                kwargs.append(f"svy_subpop=({subpop_code})")
        self.last_specs = []
        self.last_fe_vars = []
        self._last_family = "mean"
        return [f"_last = _fit_mean({vars_!r}, {', '.join(kwargs)})", "_print_est(_last)"]

    def cmd_predict(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("predict after mlogit is not supported")
        if self._last_family == "mean":
            raise Unsupported("predict after mean is not supported")
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"xb", "pr", "probability", "residuals", "mu", "score", "outcome", "default", "stdp", "se", "n", "at", "replace"})
        if "score" in options or "stdp" in options or "se" in options or "at" in options:
            raise Unsupported("predict score/stdp/se/at are not supported")
        qual = self._split_qualifiers(body)
        newvar = self._require_plain_var(qual["main"].strip())
        kind = "default"
        seen = [k for k in ("xb", "pr", "probability", "residuals", "mu") if k in options]
        if len(seen) > 1:
            raise Unsupported("predict with multiple statistics is not supported")
        if seen:
            kind = {"pr": "pr", "probability": "pr"}.get(seen[0], seen[0])
        outcome = None
        if "outcome" in options:
            outcome = str(options["outcome"]).strip()
            if "__S" in outcome or not re.fullmatch(r"-?\d+", outcome):
                raise Unsupported("predict outcome() must be a literal category number")
            kind = "pr"
        if self._last_family == "xtlogit" and kind in ("pr", "mu", "residuals"):
            raise Unsupported("predict, pr/mu/residuals after xtlogit is not supported (only xb/default)")
        mask = self._mask_code(qual)
        oc_arg = f", outcome={outcome}" if outcome else ""
        code = f"_predict(_last, kind={kind!r}{oc_arg})"
        if mask:
            return [f"_gen_assign({newvar!r}, ({code}).where({mask}))" if False else f"_gen_assign({newvar!r}, ({code}), {mask})"]
        return [f"_gen_assign({newvar!r}, ({code}))"]

    def _margins_factor_var(self, part: str, tok: str) -> str:
        """Underlying variable of one margins varlist component (i./ibN./plain)."""
        p = part.strip()
        if p.startswith("c."):
            raise Unsupported("margins interactions with c. variables are not supported")
        m = re.fullmatch(r"(?:i\.|ib\d+\.|b\d+\.)?([A-Za-z_][A-Za-z0-9_]*)", p)
        if not m:
            raise Unsupported(f"margins term {tok!r} is not supported")
        return m.group(1)

    def _margins_cells_block(self, parts, tok):
        vars_ = [self._margins_factor_var(p, tok) for p in parts]
        if len(set(vars_)) != len(vars_):
            raise Unsupported(f"margins term {tok!r} repeats a variable")
        for v in vars_:
            self._require_plain_var(v)
        return {"kind": "cells", "var_levels": [(v, None, True) for v in vars_], "fixed": None}

    def _margins_token_blocks(self, tok: str):
        if "##" in tok:
            left, right = tok.split("##", 1)
            blocks = self._margins_token_blocks(left) + self._margins_token_blocks(right)
            blocks.append(self._margins_cells_block([left, right], tok))
            return blocks
        if "#" in tok:
            return [self._margins_cells_block(tok.split("#"), tok)]
        if tok.startswith("c."):
            var = tok[2:]
            self._require_plain_var(var)
            return [{"kind": "dydx", "var": var, "fixed": None}]
        if tok.startswith("i."):
            var = tok[2:]
            self._require_plain_var(var)
            return [{"kind": "cat", "var": var, "fixed": None}]
        self._require_plain_var(tok)
        return [{"kind": "auto", "var": tok, "fixed": None}]

    def cmd_margins(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("margins after mlogit is not supported")
        if self._last_family == "xtlogit":
            raise Unsupported("margins after xtlogit is not supported")
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"dydx", "at", "post", "predict", "over", "subpop", "vce", "nose", "mcompare", "atmeans"})
        if "post" in options or "predict" in options:
            raise Unsupported("margins post/predict() are not supported")
        if "unconditional" in str(options.get("vce", "")):
            raise Unsupported("margins vce(unconditional) is not supported")
        if self.last_fe_vars:
            raise Unsupported("margins after FE models (areg/reghdfe/xtreg) is not supported")
        over_var = None
        if "over" in options:
            ov = self._var_tokens(str(options["over"]))
            if len(ov) != 1:
                raise Unsupported("margins over() with multiple variables is not supported")
            over_var = ov[0]
            self._require_plain_var(over_var)

        def _spec_var_names():
            out = []
            for sp in getattr(self, "last_specs", []) or []:
                if sp[0] in ("c", "i", "dummy"):
                    if sp[1] not in out:
                        out.append(sp[1])
                elif sp[0] == "inter":
                    for comp in sp[1]:
                        if comp[1] not in out:
                            out.append(comp[1])
            return out

        def _stat_marker(tok):
            t = tok.strip().lower()
            if t in ("mean", "means"):
                return "mean"
            if t in ("median", "med"):
                return "median"
            if t == "min":
                return "min"
            if t == "max":
                return "max"
            mm = re.fullmatch(r"p(\d{1,2})", t)
            if mm and 1 <= int(mm.group(1)) <= 99:
                return t
            return None

        # at(): var=(numlist) assignments, var=value, and (stat) varlist
        # groups; multi-value -> varying dims, single/stat -> fixed
        at_dims = []
        at_fixed = {}
        if "atmeans" in options:
            for _v in _spec_var_names():
                at_fixed[_v] = ("stat", "mean")
        if "at" in options:
            at_text = str(options["at"]).strip()
            n_at = len(at_text)
            pos = 0

            def _balanced(i0):
                depth = 0
                j = i0
                while j < n_at:
                    if at_text[j] == "(":
                        depth += 1
                    elif at_text[j] == ")":
                        depth -= 1
                        if depth == 0:
                            return j
                    j += 1
                raise Unsupported("margins at() has unbalanced parentheses")

            def _apply_values(avar, values):
                if not values:
                    raise Unsupported("margins at() needs values")
                if len(values) == 1:
                    at_fixed[avar] = values[0]
                    at_dims[:] = [(v, vals) for v, vals in at_dims if v != avar]
                else:
                    at_dims.append((avar, values))
                    at_fixed.pop(avar, None)

            while pos < n_at:
                while pos < n_at and at_text[pos].isspace():
                    pos += 1
                if pos >= n_at:
                    break
                if at_text[pos] == "(":
                    endp = _balanced(pos)
                    inner = at_text[pos + 1 : endp].strip()
                    stat = _stat_marker(inner)
                    asobs = inner.lower() == "asobserved"
                    if stat is None and not asobs:
                        raise Unsupported(f"margins at() modifier ({inner}) is not supported")
                    pos = endp + 1
                    # following bare varnames (not followed by '=') take the stat
                    while True:
                        while pos < n_at and at_text[pos].isspace():
                            pos += 1
                        mm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)", at_text[pos:])
                        if not mm:
                            break
                        after = at_text[pos + mm.end() :]
                        if re.match(r"\s*=", after):
                            break
                        vname = mm.group(1)
                        pos += mm.end()
                        if vname == "all":
                            if asobs:
                                for _v in _spec_var_names():
                                    at_fixed.pop(_v, None)
                            else:
                                for _v in _spec_var_names():
                                    at_fixed[_v] = ("stat", stat)
                            continue
                        self._require_plain_var(vname)
                        if asobs:
                            at_fixed.pop(vname, None)
                        else:
                            at_fixed[vname] = ("stat", stat)
                    continue
                mm = re.match(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*", at_text[pos:])
                if not mm:
                    raise Unsupported("margins at() must be var=(values) assignments or (stat) varlist")
                avar = mm.group(1)
                self._require_plain_var(avar)
                pos += mm.end()
                if pos < n_at and at_text[pos] == "(":
                    endp = _balanced(pos)
                    inner = at_text[pos + 1 : endp]
                    values = [self._scalar_literal(t) for t in self._numlist_values(inner)]
                    pos = endp + 1
                else:
                    mm2 = re.match(r"[^\s]+", at_text[pos:])
                    if not mm2:
                        raise Unsupported("margins at() needs values")
                    values = [self._scalar_literal(mm2.group(0))]
                    pos += mm2.end()
                _apply_values(avar, values)
        qual = self._split_qualifiers(body)
        tokens = self._var_tokens(qual["main"]) if qual["main"] else []
        mask = self._mask_code(qual)
        if "subpop" in options:
            sub_text = str(options["subpop"]).strip()
            sub_parts = []
            if sub_text.lower().startswith("if "):
                sub_parts.append(self._mask_code({"if": sub_text[3:].strip()}))
            else:
                mm = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*(?:if\s+(.+))?$", sub_text, re.DOTALL)
                if not mm:
                    raise Unsupported("margins subpop() must be [varname] [if exp]")
                self._require_plain_var(mm.group(1))
                sub_parts.append(f"_mask(({self._expr(mm.group(1) + ' != 0')}))")
                if mm.group(2):
                    sub_parts.append(self._mask_code({"if": mm.group(2).strip()}))
            submask = "(" + " & ".join(f"({p})" for p in sub_parts if p) + ")" if len(sub_parts) > 1 else sub_parts[0]
            mask = submask if mask is None else f"(({mask}) & ({submask}))"
        # legacy single-variable at(): keep the established output path
        if not tokens and "dydx" not in options and over_var is None and len(at_dims) == 1 and not at_fixed:
            at_var, values = at_dims[0]
            return [
                f"_samp = _margins_sample(_last, {mask})",
                f"_print_margins_at(_last, {at_var!r}, {values!r}, _samp)",
            ]
        blocks = []
        if "dydx" in options:
            if tokens:
                raise Unsupported("margins with both a variable and dydx() is not supported")
            dydx_text = str(options["dydx"]).strip()
            if "#" in dydx_text:
                raise Unsupported("margins dydx() interactions are not supported")
            if dydx_text.lower() in ("*", "all"):
                dv = _spec_var_names()
            else:
                dv = self._var_tokens(dydx_text)
            if not dv:
                raise Unsupported("margins dydx() needs at least one variable")
            blocks = []
            for tok in dv:
                p = tok.strip()
                if "#" in p:
                    raise Unsupported("margins dydx() interactions are not supported")
                if p.startswith("c."):
                    raise Unsupported("margins dydx() with c. prefix is not supported")
                mm = re.fullmatch(r"(?:i\.|ib\d+\.)?([A-Za-z_][A-Za-z0-9_]*)", p)
                if not mm:
                    raise Unsupported(f"margins dydx() term {tok!r} is not supported")
                var = self._require_plain_var(mm.group(1))
                blocks.append({"kind": "dydx", "var": var, "fixed": None})
        else:
            for tok in tokens:
                blocks.extend(self._margins_token_blocks(tok))
        if at_dims or at_fixed:
            at_vars = {v for v, _ in at_dims} | set(at_fixed)
            merged = []
            for block in blocks:
                if block["kind"] in ("dydx", "auto"):
                    raise Unsupported("margins at() with dydx()/continuous variables is not supported")
                if block["kind"] == "cat":
                    if block["var"] in at_vars:
                        raise Unsupported("margins variable also appears in at()")
                    block = {
                        "kind": "cells",
                        "var_levels": [(block["var"], None, False)] + [(v, vals, False) for v, vals in at_dims],
                        "fixed": dict(at_fixed),
                    }
                elif block["kind"] == "cells":
                    if {v for v, _, _ in block["var_levels"]} & at_vars:
                        raise Unsupported("margins variable also appears in at()")
                    block = {
                        "kind": "cells",
                        "var_levels": list(block["var_levels"]) + [(v, vals, False) for v, vals in at_dims],
                        "fixed": dict(at_fixed),
                    }
                merged.append(block)
            blocks = merged
            if not blocks:
                blocks = [{
                    "kind": "cells" if at_dims else "plain",
                    "var_levels": [(v, vals, False) for v, vals in at_dims],
                    "fixed": dict(at_fixed),
                }]
        elif not blocks:
            blocks = [{"kind": "plain", "var_levels": [], "fixed": None}]
        lines = [f"_samp = _margins_sample(_last, {mask})"]
        for block in blocks:
            kind = block["kind"]
            if over_var is not None:
                okind = "ame" if kind == "dydx" else kind
                lines.append(
                    f"_print_margins_over(_last, _samp, {over_var!r}, {okind!r}, "
                    f"var={block.get('var')!r}, var_levels={block.get('var_levels')!r}, fixed={block.get('fixed')!r})"
                )
            elif kind in ("cells", "plain"):
                lines.append(
                    f"_print_margins_cells(_last, {block.get('var_levels')!r}, _samp, {block.get('fixed')!r})"
                )
            else:
                lines.append(f"_print_margins_auto(_last, {block['var']!r}, _samp, mode={kind!r})")
        return lines

    def _parse_linear_combo(self, expr_text: str):
        """Parse `a + 2*b - c` style test lhs -> {name: coef}."""
        text = expr_text.strip()
        # tokenize into signed terms
        toks = lex_statement(text)
        items: list[str] = []
        cur = None
        for t in toks:
            if t.value in ("+", "-") and t.depth == 0:
                if cur is not None:
                    items.append(cur)
                cur = t.value
            elif t.value == "*":
                if cur is not None:
                    cur += "*"
            else:
                cur = (cur or "+") + text[t.start : t.end] if cur else text[t.start : t.end]
                if t.value == "*":
                    cur += "*"
        if cur:
            items.append(cur)
        coefmap: dict[str, float] = {}
        for item in items:
            sign = 1.0
            body = item.strip()
            if body.startswith("+"):
                body = body[1:].strip()
            elif body.startswith("-"):
                sign = -1.0
                body = body[1:].strip()
            if "*" in body:
                a, b = [p.strip() for p in body.split("*", 1)]
                if re.fullmatch(r"-?[\d.]+", a):
                    coef, name = float(a), b
                elif re.fullmatch(r"-?[\d.]+", b):
                    coef, name = float(b), a
                else:
                    raise Unsupported(f"test term {item!r} is not linear")
            else:
                coef, name = 1.0, body
            name = name.strip()
            if not name:
                continue
            coefmap[name] = coefmap.get(name, 0.0) + sign * coef
        return coefmap

    def cmd_test(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("test after mlogit is not supported")
        rest = text[toks[0].end :].strip()
        if re.search(r",\s*(eq|equal)\s*\(", rest):
            raise Unsupported("test with eq() is not supported")
        # segments: paren groups and bare chunks
        segments: list[str] = []
        i = 0
        buf = ""
        while i < len(rest):
            if rest[i] == "(":
                depth = 1
                j = i + 1
                while j < len(rest) and depth:
                    if rest[j] == "(":
                        depth += 1
                    elif rest[j] == ")":
                        depth -= 1
                    j += 1
                if buf.strip():
                    segments.append(buf.strip())
                    buf = ""
                segments.append(rest[i + 1 : j - 1])
                i = j
                continue
            if rest[i] == ",":
                i += 1
                continue
            buf += rest[i]
            i += 1
        if buf.strip():
            segments.append(buf.strip())
        constraints = []
        for seg in segments:
            if "=" not in seg:
                # bare varlist: each coef = 0
                for nm in self._var_tokens(seg):
                    constraints.append(({nm: 1.0}, 0.0))
                continue
            lhs, rhs = seg.split("=", 1)
            coefmap = {}
            for nm, cf in self._parse_linear_combo(lhs).items():
                key = self._lincom_coef_name(nm)
                if key is None:
                    raise Unsupported(f"test term {nm!r} is not a coefficient reference")
                coefmap[key] = coefmap.get(key, 0.0) + cf
            rhs = rhs.strip()
            if re.fullmatch(r"-?[\d.]+", rhs):
                val = float(rhs)
            else:
                for nm, cf in self._parse_linear_combo(rhs).items():
                    key = self._lincom_coef_name(nm)
                    if key is None:
                        raise Unsupported(f"test term {nm!r} is not a coefficient reference")
                    coefmap[key] = coefmap.get(key, 0.0) - cf
                val = 0.0
            constraints.append((coefmap, val))
        if not constraints:
            raise Unsupported("test needs constraints")
        return [f"_wald_test(_last, {constraints!r})"]

    def cmd_testparm(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("testparm after mlogit is not supported")
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"eq", "equal"})
        terms = self._var_tokens(body)
        if not terms:
            raise Unsupported("testparm needs variables")
        return [f"_wald_varlist(_last, {terms!r})"]

    @staticmethod
    def _lincom_coef_name(nm: str):
        """Normalize a lincom coefficient reference to a stored parameter name.

        Accepts bare names (`x1`, `2.race`, `_cons`), `_b[name]`/`coef[name]`,
        and an optional single-equation prefix (`[eq]name`). Returns None for
        anything that is not a plain coefficient reference (nonlinear terms).
        """
        text = nm.strip()
        m = re.fullmatch(r"(?:_b|coef)\[(.+)\]", text)
        if m:
            text = m.group(1).strip()
        m = re.fullmatch(r"\[[^\]]+\](.+)", text)
        if m:
            text = m.group(1).strip()
        if re.fullmatch(r"[A-Za-z0-9_.#]+", text) and re.search(r"[A-Za-z_]", text):
            return text
        return None

    def cmd_lincom(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("lincom after mlogit is not supported")
        body, options = self._body_and_options(text, toks)
        self._check_options(options, {"or", "irr", "level", "df"})
        if "or" in options and "irr" in options:
            raise Unsupported("lincom or and irr are mutually exclusive")
        try:
            level = float(str(options["level"]).strip()) if "level" in options else 95.0
        except Exception:
            raise Unsupported("lincom level() needs a number")
        if not 0.0 < level < 100.0:
            raise Unsupported("lincom level() must be in (0, 100)")
        df_opt = None
        if "df" in options:
            try:
                df_opt = float(str(options["df"]).strip())
            except Exception:
                raise Unsupported("lincom df() needs a number")
        coefmap = {}
        for nm, cf in self._parse_linear_combo(body).items():
            key = self._lincom_coef_name(nm)
            if key is None:
                raise Unsupported(f"lincom term {nm!r} is not a coefficient reference")
            coefmap[key] = coefmap.get(key, 0.0) + cf
        coefmap = {k: v for k, v in coefmap.items() if v != 0.0}
        if not coefmap:
            raise Unsupported("lincom needs a linear combination of coefficients")
        transform = "or" if "or" in options else ("irr" if "irr" in options else None)
        return [f"_lincom(_last, {coefmap!r}, {transform!r}, level={level!r}, df={df_opt!r})"]

    _NLCOM_FUNCS = {
        "exp": "np.exp",
        "ln": "np.log",
        "log": "np.log",
        "log10": "np.log10",
        "sqrt": "np.sqrt",
        "abs": "abs",
        "normal": "_stats.norm.cdf",
        "invnormal": "_stats.norm.ppf",
        "min": "min",
        "max": "max",
    }

    def _nlcom_expr_py(self, expr):
        """Translate an nlcom expression to a Python lambda body over _B."""
        s = expr
        toks = []
        i = 0
        while i < len(s):
            ch = s[i]
            if ch.isspace():
                i += 1
                continue
            if ch.isdigit() or (ch == "." and i + 1 < len(s) and s[i + 1].isdigit()):
                m = re.match(r"\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?", s[i:])
                toks.append(("num", m.group(0)))
                i += m.end()
                continue
            m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", s[i:])
            if m:
                name = m.group(0)
                j = i + m.end()
                k = j
                while k < len(s) and s[k].isspace():
                    k += 1
                if name in ("_b", "coef") and k < len(s) and s[k] == "[":
                    end = s.find("]", k)
                    if end < 0:
                        raise Unsupported("nlcom expression: unbalanced []")
                    coef = s[k + 1 : end].strip()
                    if not re.fullmatch(r"[A-Za-z0-9_.#]+", coef):
                        raise Unsupported("nlcom multi-equation _b[eq:coef] is not supported")
                    toks.append(("coef", coef))
                    i = end + 1
                    continue
                toks.append(("name", name))
                i = j
                continue
            if ch in "+-*/^(),":
                toks.append((ch, ch))
                i += 1
                continue
            raise Unsupported(f"nlcom expression: unexpected character {ch!r}")
        pos = [0]

        def peek():
            return toks[pos[0]][0] if pos[0] < len(toks) else None

        def advance():
            tok = toks[pos[0]]
            pos[0] += 1
            return tok

        def parse_expr():
            v = parse_term()
            while peek() in ("+", "-"):
                op = advance()[0]
                v = f"({v} {op} {parse_term()})"
            return v

        def parse_term():
            v = parse_factor()
            while peek() in ("*", "/"):
                op = advance()[0]
                v = f"({v} {op} {parse_factor()})"
            return v

        def parse_factor():
            if peek() == "-":
                advance()
                return f"(-{parse_factor()})"
            if peek() == "+":
                advance()
                return parse_factor()
            return parse_power()

        def parse_power():
            v = parse_atom()
            if peek() == "^":
                advance()
                v = f"({v} ** {parse_factor()})"
            return v

        def parse_atom():
            if pos[0] >= len(toks):
                raise Unsupported("nlcom expression: unexpected end")
            kind, val = advance()
            if kind == "num":
                return repr(float(val))
            if kind == "coef":
                return f"_B[{val!r}]"
            if kind == "(":
                v = parse_expr()
                if peek() != ")":
                    raise Unsupported("nlcom expression: unbalanced ()")
                advance()
                return v
            if kind == "name":
                if val not in self._NLCOM_FUNCS:
                    raise Unsupported(f"nlcom function {val}() is not supported")
                if peek() != "(":
                    raise Unsupported(f"nlcom term {val!r} is not a _b[...] reference or function")
                advance()
                args = []
                if peek() != ")":
                    args.append(parse_expr())
                    while peek() == ",":
                        advance()
                        args.append(parse_expr())
                if peek() != ")":
                    raise Unsupported("nlcom expression: unbalanced ()")
                advance()
                if not args:
                    raise Unsupported(f"nlcom function {val}() needs an argument")
                return f"{self._NLCOM_FUNCS[val]}({', '.join(args)})"
            raise Unsupported(f"nlcom expression: unexpected token {val!r}")

        py = parse_expr()
        if pos[0] != len(toks):
            raise Unsupported("nlcom expression: trailing tokens")
        return py

    def _nlcom_split(self, body):
        body = body.strip()
        items = []
        if body.startswith("("):
            rest = body
            while rest.startswith("("):
                depth = 0
                cut = None
                for idx, ch in enumerate(rest):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0:
                            cut = idx
                            break
                if cut is None:
                    raise Unsupported("nlcom expression parentheses are unbalanced")
                items.append(rest[1:cut])
                rest = rest[cut + 1 :].strip()
            if rest:
                raise Unsupported("nlcom: malformed expression list")
        else:
            items = [body]
        out = []
        for it in items:
            it = it.strip()
            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$", it, re.S)
            if m:
                out.append((m.group(1), m.group(2).strip()))
            else:
                out.append((None, it))
        return out

    def cmd_nlcom(self, text, toks, stmt):
        if self._last_family == "mlogit":
            raise Unsupported("nlcom after mlogit is not supported")
        body, options = self._body_and_options(text, toks)
        level = 95.0
        if "level" in options:
            try:
                level = float(str(options["level"]).strip())
            except Exception:
                raise Unsupported("nlcom level() needs a number")
            if not 0.0 < level < 100.0:
                raise Unsupported("nlcom level() must be in (0, 100)")
        df_opt = None
        if "df" in options:
            try:
                df_opt = float(str(options["df"]).strip())
            except Exception:
                raise Unsupported("nlcom df() needs a number")
        body = body.strip()
        if not body:
            self._check_options(options, {"level", "eform", "noheader"})
            if self._last_family != "nlcom":
                raise Unsupported("nlcom without arguments requires a preceding nlcom, post")
            eform_py = repr("eform" in options) if "eform" in options else "None"
            return [
                f"_print_nlcom(_last, level={level!r}, eform={eform_py},"
                f" noheader={'noheader' in options!r}, header_labels=False)"
            ]
        self._check_options(options, {"level", "post", "eform", "df", "iterate", "noheader"})
        specs = []
        for n, (nm, txt) in enumerate(self._nlcom_split(body), start=1):
            py = self._nlcom_expr_py(txt)
            specs.append(f"({(nm or f'_nl_{n}')!r}, {txt!r}, (lambda _B: {py}))")
        if "post" in options:
            self._last_family = "nlcom"
        return [
            f"_nlcom([{', '.join(specs)}], level={level!r}, df={df_opt!r},"
            f" eform={'eform' in options!r}, post={'post' in options!r},"
            f" noheader={'noheader' in options!r})"
        ]

    # -- estimates / tables -------------------------------------------------------

    def cmd_estimates(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split(None, 1)
        if not words:
            raise Unsupported("estimates without subcommand")
        sub = words[0].lower()
        rest = words[1] if len(words) > 1 else ""
        if sub == "store":
            names = self._var_tokens(rest)
            if len(names) != 1:
                raise Unsupported("estimates store needs one name")
            name = self._require_plain_var(names[0])
            if name not in self.stored_estimates:
                self.stored_estimates.append(name)
            return [f"_estimates[{name!r}] = _last"]
        if sub == "restore":
            names = self._var_tokens(rest)
            if names:
                name = self._require_plain_var(names[0])
                return [f"_last = _estimates[{name!r}]", "_e = _e_from(_last)"]
            return ["_last = list(_estimates.values())[-1]", "_e = _e_from(_last)"]
        if sub == "clear":
            self.stored_estimates.clear()
            return ["_estimates.clear()", "_last = None", "_e = {}"]
        if sub == "drop":
            lines = []
            for nm in self._var_tokens(rest):
                self._require_plain_var(nm)
                if nm in self.stored_estimates:
                    self.stored_estimates.remove(nm)
                lines.append(f"_estimates.pop({nm!r}, None)")
            return lines
        raise Unsupported(f"estimates {sub} is not supported")

    def cmd_est(self, text, toks, stmt):
        # `est clear` / `est store` abbreviations landing here
        body_toks = lex_statement(text[toks[0].end :]) if len(toks) > 1 else []
        if body_toks and body_toks[0].value.lower() in ("clear", "store", "restore", "drop"):
            # rewrite command word and redispatch
            rest = text[toks[0].end :]
            new_text = "estimates" + rest
            new_toks = lex_statement(new_text)
            return self.cmd_estimates(new_text, new_toks, stmt)
        raise Unsupported("only `est clear/store/restore/drop` abbreviations are supported")

    def cmd_eststo(self, text, toks, stmt):
        rest = text[toks[0].end :].strip()
        if rest == "clear":
            self.stored_estimates.clear()
            return ["_estimates.clear()"]
        # name is token before first ':'
        colon = rest.find(":")
        if colon < 0:
            raise Unsupported("eststo needs `eststo name: command`")
        name_part = rest[:colon].strip()
        inner_text = rest[colon + 1 :].strip()
        if name_part:
            name = self._require_plain_var(name_part.split()[0])
        else:
            self._est_counter += 1
            name = f"est{self._est_counter}"
        lines, had_bad = self._translate_text(inner_text, stmt.lineno)
        if had_bad:
            return lines + [f"# note: estimate {name} was not stored (previous command unverified)"]
        if name not in self.stored_estimates:
            self.stored_estimates.append(name)
        return lines + [f"_estimates[{name!r}] = _last"]

    def _fmt_from_esttab(self, arg) -> str:
        if arg is True:
            return "%.4g"
        s = str(arg).strip().strip('"')
        m = re.fullmatch(r"%[-+ 0#]*(\d*)\.?(\d*)f", s)
        if m:
            dec = m.group(2) or "0"
            return f"%.{dec}f"
        m = re.fullmatch(r"%[-+ 0#]*(\d*)g", s)
        if m and m.group(1):
            return f"%.{m.group(1)}g"
        if re.fullmatch(r"\d+", s):
            return f"%.{int(s)}f"
        return "%.4g"

    def _esttab_impl(self, text, toks, stmt, default_se: bool, default_append: bool):
        if self._last_family == "mlogit":
            raise Unsupported("esttab/estout after mlogit is not supported")
        body, options = self._body_and_options(text, toks)
        ignore_display = {
            "label", "booktabs", "title", "collabels", "nomtitle", "nonumber", "not",
            "noobs", "nonotes", "nodepvars", "nobaselevels", "baselevels", "eqlabels",
            "compress", "varlabels", "rename", "mgroups", "postfoot", "prehead",
            "posthead", "prefix", "suffix", "addnotes", "style", "replace", "bse",
            "nonote", "note", "unstack", "depvar", "varwidth", "nolines", "lines",
            "cons", "noconstant", "alignment", "wrap", "level", "nogaps", "star", "keep",
            "order", "drop", "b", "se", "coef", "scalars", "mtitles", "append",
            "dec", "starlevels", "ctitles", "subtitles", "indicate", "stats", "refcat",
            "addtext", "excel", "csv", "plain", "text", "singlerow", "width",
        }
        # keep/order/drop etc are handled below; anything else is rejected
        handled = {"keep", "order", "drop", "b", "se", "coef", "scalars", "scalar", "mtitles", "append", "dec", "star", "starlevels", "noconstant", "excel", "csv", "plain", "text", "bse", "addtext", "style", "replace", "cells", "collabels", "label"}
        for name in options:
            if name in handled or name in ignore_display:
                continue
            raise Unsupported(f"esttab/outreg2 option {name}() is not supported")
        if options.get("excel") is True or str(options.get("style", "")).lower() in ("html", "rtf", "smcl", "markdown"):
            raise Unsupported("esttab excel/html/rtf styles are not supported")
        # parse names and using from body
        btoks = lex_statement(body)
        names: list[str] = []
        path_py = "None"
        using_idx = None
        for i, t in enumerate(btoks):
            if t.depth == 0 and t.type == "NAME" and t.value == "using":
                using_idx = i
                break
        namepart = body[: btoks[using_idx].start] if using_idx is not None else body
        if namepart.strip():
            names = self._var_tokens(namepart)
            for nm in names:
                if nm in self.sentinels:
                    raise Unsupported("esttab with a dynamic model name is not supported")
                if not VAR_RE.match(nm):
                    raise Unsupported(f"bad esttab model name {nm!r}")
        if using_idx is not None:
            path_py = self._path_py(body[btoks[using_idx].end :])
        if names:
            names_py = repr(names)
        elif self._last_family == "tabstat":
            names_py = repr(["__tabstat__"])
        elif self._last_family is not None:
            names_py = repr(["__last__"])
        elif self.stored_estimates:
            names_py = repr(list(self.stored_estimates))
        else:
            names_py = "list(_estimates.keys())"
        opts: dict = {}
        if "keep" in options:
            opts["keep"] = self._var_tokens(str(options["keep"]), expand_wildcards=False)
        if "drop" in options and "keep" not in options:
            drop_pats = self._var_tokens(str(options["drop"]), expand_wildcards=False)
            opts["keep"] = ["*"]
            opts["drop"] = drop_pats
        if "b" in options:
            opts["b_fmt"] = self._fmt_from_esttab(options["b"])
        if "dec" in options:
            try:
                opts["b_fmt"] = f"%.{int(str(options['dec']).strip())}f"
            except ValueError:
                raise Unsupported("dec() must be a number")
            opts.setdefault("se_fmt", opts["b_fmt"])
        if "se" in options:
            opts["se"] = True
            if isinstance(options["se"], str):
                opts["se_fmt"] = self._fmt_from_esttab(options["se"])
        elif "bse" in options or default_se:
            opts["se"] = True
        if "coef" in options and "se" not in options and "bse" not in options:
            opts["se"] = False
        if "noconstant" in options:
            opts["noconstant"] = True
        if "noobs" in options:
            opts["noobs"] = True
        # star levels
        star_raw = options.get("star", options.get("starlevels"))
        if star_raw is not None and star_raw is not True:
            parts = self._split_ws_top(str(star_raw))
            stars = []
            i = 0
            while i + 1 < len(parts) + 1 and i < len(parts):
                if i + 1 >= len(parts):
                    break
                sym, thr = parts[i], parts[i + 1]
                try:
                    stars.append((sym.strip('"'), float(thr)))
                except ValueError:
                    raise Unsupported("star levels must be symbol/threshold pairs")
                i += 2
            opts["star"] = stars
        if "scalars" in options or "scalar" in options:
            entries = []
            for tok in self._split_ws_top(str(options.get("scalars", options.get("scalar")))):
                ctoks = lex_statement(tok)
                if len(ctoks) == 1 and ctoks[0].type == "STRING":
                    content = self._decode_stata_string(ctoks[0].value)
                    words = content.split()
                    key = words[0] if words else content
                    label = " ".join(words[1:]) if len(words) > 1 else key
                    entries.append((label, key))
                else:
                    entries.append((tok, tok))
            opts["scalars"] = entries
        if "mtitles" in options:
            titles = []
            for tok in self._split_ws_top(str(options["mtitles"])):
                ctoks = lex_statement(tok)
                if len(ctoks) == 1 and ctoks[0].type == "STRING":
                    titles.append(self._decode_stata_string(ctoks[0].value))
                else:
                    titles.append(tok)
            opts["mtitles"] = titles
        if "cells" in options:
            if names:
                raise Unsupported("esttab cells() with named models is not supported")
            if self._last_family not in (None, "tabstat"):
                raise Unsupported("esttab cells() is only supported after estpost tabstat")
            cells_raw = str(options["cells"]).strip()
            ctoks = lex_statement(cells_raw)
            if len(ctoks) == 1 and ctoks[0].type == "STRING":
                cells_raw = self._decode_stata_string(ctoks[0].value)
            cells = []
            for m in re.finditer(r"([A-Za-z_][\w]*)\s*(?:\(\s*fmt\(([^)]*)\)\s*\))?", cells_raw):
                stat_name, fmt_raw = m.group(1), (m.group(2) or "").strip()
                if stat_name not in ("mean", "sd", "count", "min", "max", "sum", "median"):
                    raise Unsupported(f"esttab cells() statistic {stat_name} is not supported")
                if not fmt_raw or fmt_raw == "%9.0g":
                    fmt = "%.4g"
                elif fmt_raw.isdigit():
                    fmt = f"%.{fmt_raw}f"
                elif fmt_raw.startswith("%"):
                    fmt = fmt_raw
                else:
                    raise Unsupported(f"esttab cells() fmt({fmt_raw}) is not supported")
                cells.append((stat_name, fmt))
            if not cells:
                raise Unsupported("empty esttab cells()")
            opts["cells"] = cells
            if "label" in options:
                opts["label"] = True
            if "collabels" in options:
                collabels = []
                for tok in self._split_ws_top(str(options["collabels"])):
                    ct = lex_statement(tok)
                    if len(ct) == 1 and ct[0].type == "STRING":
                        collabels.append(self._decode_stata_string(ct[0].value))
                    else:
                        collabels.append(tok)
                opts["collabels"] = collabels
        style = str(options.get("style", "")).lower()
        if style in ("tex", "csv"):
            opts["style"] = style
        elif "csv" in options:
            opts["style"] = "csv"
        if "append" in options or (default_append and "replace" not in options):
            opts["append"] = True
        return [f"_esttab(_estimates, {names_py}, {path_py}, {opts!r})"]

    def cmd_esttab(self, text, toks, stmt):
        return self._esttab_impl(text, toks, stmt, default_se=True, default_append=False)

    def cmd_estout(self, text, toks, stmt):
        return self._esttab_impl(text, toks, stmt, default_se=True, default_append=False)

    def cmd_outreg2(self, text, toks, stmt):
        return self._esttab_impl(text, toks, stmt, default_se=False, default_append=True)

    def cmd_estpost(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        self._check_options(
            options,
            {"stat", "stats", "statistics", "c", "columns", "by", "fast", "nose"},
        )
        if "by" in options or "fast" in options or "nose" in options:
            raise Unsupported("estpost tabstat by()/fast/nose are not supported")
        ckey = next((k for k in ("c", "columns") if k in options), None)
        if ckey is None:
            raise Unsupported("estpost tabstat requires c(stat) (Stata's default c(variables) is not supported)")
        cval = str(options[ckey]).strip().lower()
        if cval not in ("stat", "statistics"):
            raise Unsupported("estpost tabstat c() other than c(stat) is not supported")
        stats_raw = next(
            (options[k] for k in ("statistics", "stats", "stat") if k in options),
            "mean",
        )
        stats = [s.strip() for s in re.split(r"[\s,]+", str(stats_raw).strip()) if s.strip()]
        allowed_stats = {"mean", "sd", "count", "min", "max", "sum", "median"}
        bad = [s for s in stats if s not in allowed_stats]
        if bad or not stats:
            raise Unsupported(f"estpost tabstat stats {bad or stats} are not supported")
        qual = self._split_qualifiers(body)
        if qual["if"] or qual["in"]:
            raise Unsupported("estpost tabstat if/in qualifiers are not supported")
        rest = qual["main"].strip()
        words = rest.split()
        if not words or words[0].lower() != "tabstat":
            raise Unsupported("only 'estpost tabstat' is supported")
        varpart = rest[len(words[0]) :].strip()
        vars_ = self._var_tokens(varpart, expand_wildcards=True)
        if not vars_:
            raise Unsupported("estpost tabstat needs a varlist")
        for v in vars_:
            self._require_plain_var(v)
        wtype, wpy, wnotes = self._weight_code(qual["weight"]) if qual["weight"] else (None, None, [])
        labels = {v: self._known_labels[v] for v in vars_ if v in self._known_labels}
        self._last_family = "tabstat"
        return wnotes + [
            f"_last = _estpost_tabstat({vars_!r}, weights=({wpy}), wtype={wtype!r}, "
            f"stats={tuple(stats)!r}, labels={labels!r})"
        ]

    def cmd_estadd(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if options:
            raise Unsupported("estadd with options is not supported")
        btoks = lex_statement(body)
        if len(btoks) < 2 or btoks[0].type != "NAME":
            raise Unsupported("malformed estadd")
        kind = btoks[0].value.lower()
        if kind not in ("local", "scalar"):
            raise Unsupported(f"estadd {kind} is not supported")
        if btoks[1].type != "NAME":
            raise Unsupported("estadd needs a plain name")
        name = btoks[1].value
        rest = body[btoks[1].end :].strip()
        target = None
        if kind == "local":
            rtoks = lex_statement(rest)
            if len(rtoks) == 3 and rtoks[0].type == "STRING" and rtoks[1].value == ":" and rtoks[2].type == "NAME":
                return [f"_est_add_local({name!r}, {self._string_py(rtoks[0].value)}, {rtoks[2].value!r})"]
            if len(rtoks) == 1 and rtoks[0].type == "STRING":
                return [f"_est_add_local({name!r}, {self._string_py(rest)})"]
            raise Unsupported("estadd local needs a single quoted string")
        # scalar: NAME = expr  (or NAME expr), optionally ": estname"
        rtoks = lex_statement(rest)
        colon = next((t for t in rtoks if t.depth == 0 and t.value == ":"), None)
        if colon is not None:
            tpart = rest[colon.end :].strip()
            ttoks = lex_statement(tpart)
            if len(ttoks) != 1 or ttoks[0].type != "NAME":
                raise Unsupported("estadd scalar target must be a single stored estimate name")
            target = ttoks[0].value
            rest = rest[: colon.start].strip()
        expr_text = rest[1:].strip() if rest.startswith("=") else rest
        if not expr_text:
            raise Unsupported("estadd scalar needs an expression")
        if target is None:
            return [f"_est_add_scalar({name!r}, ({self._expr(expr_text)}))"]
        return [f"_est_add_scalar({name!r}, ({self._expr(expr_text)}), {target!r})"]

    def cmd_estat(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split(None, 1)
        if not words:
            raise Unsupported("estat requires a subcommand")
        sub = words[0].lower()
        rest = words[1].strip() if len(words) > 1 else ""
        if sub == "vif":
            if rest:
                raise Unsupported("estat vif takes no arguments")
            self._check_options(options, set())
            return ["_estat_vif(_last)"]
        if sub == "ic":
            if rest:
                raise Unsupported("estat ic takes no arguments")
            self._check_options(options, {"aiccorrected", "aicconsistent", "all", "n", "df"})
            if sum(k in options for k in ("aiccorrected", "aicconsistent", "all")) > 1:
                raise Unsupported("estat ic: only one of aiccorrected, aicconsistent, or all is allowed")
            n_opt = None
            if "n" in options:
                try:
                    n_opt = float(str(options["n"]).strip())
                except Exception:
                    raise Unsupported("estat ic n() needs a number")
                if not n_opt > 0:
                    raise Unsupported("estat ic n() must be positive")
            df_opt = None
            if "df" in options:
                try:
                    df_opt = float(str(options["df"]).strip())
                except Exception:
                    raise Unsupported("estat ic df() needs a number")
                if not df_opt > 0:
                    raise Unsupported("estat ic df() must be positive")
            if "all" in options:
                mode = "all"
            elif "aiccorrected" in options:
                mode = "aiccorrected"
            elif "aicconsistent" in options:
                mode = "aicconsistent"
            else:
                mode = None
            return [f"_estat_ic(_last, n={n_opt!r}, df={df_opt!r}, mode={mode!r})"]
        raise Unsupported(f"estat {sub} is not supported")

    # -- do / run inclusion ---------------------------------------------------------

    def _do_include(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        filepart = body.strip()
        ftoks = lex_statement(filepart)
        if ftoks and ftoks[0].type == "NAME" and ftoks[0].value == "using":
            filepart = filepart[ftoks[0].end :].strip()
        # filename must be static text
        if "__S" in filepart:
            # dynamic filename: cannot inline statically
            raise Unsupported("do/run with a dynamic filename cannot be inlined")
        path_str = None
        toks2 = lex_statement(filepart)
        if len(toks2) == 1 and toks2[0].type == "STRING":
            path_str = self._decode_stata_string(toks2[0].value)
        else:
            path_str = filepart.strip()
        candidates = [self.source_dir / path_str, Path(path_str)]
        found = next((c for c in candidates if c.is_file()), None)
        if found is None:
            raise Unsupported(f"do/run file {path_str!r} not found relative to {self.source_dir}")
        sub_text = found.read_text(encoding="utf-8", errors="replace")
        sub_stmts = split_do_file(sub_text)
        lines, _ = self._stmts_raw(sub_stmts)
        return [f"# --- included from {found} (do/run) ---"] + lines

    def cmd_do(self, text, toks, stmt):
        return self._do_include(text, toks, stmt)

    def cmd_run(self, text, toks, stmt):
        return self._do_include(text, toks, stmt)

    # -- misc ------------------------------------------------------------------------

    def cmd_version(self, text, toks, stmt):
        return [f"# version (no-op): {text.strip()}"]

    def cmd_cls(self, text, toks, stmt):
        return ["# cls (no-op)"]

    def cmd_exit(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        if body.strip() or options:
            raise Unsupported("exit with arguments is not supported")
        return ["raise SystemExit(0)"]

    def cmd_end(self, text, toks, stmt):
        return ["# end (no-op outside program definitions)"]

    def cmd_foreach(self, text, toks, stmt):
        raise Unsupported("foreach without a { } block is not supported")

    def cmd_forvalues(self, text, toks, stmt):
        raise Unsupported("forvalues without a { } block is not supported")

    def cmd_while(self, text, toks, stmt):
        raise Unsupported("while loops are not supported (see roadmap)")

    def cmd_program(self, text, toks, stmt):
        body, options = self._body_and_options(text, toks)
        words = body.strip().split()
        if not words:
            raise Unsupported("program needs a subcommand")
        sub = words[0].lower()
        if sub == "drop":
            if [w.lower() for w in words[1:]] == ["_all"]:
                self.programs.clear()
                return ["pass"]
            for nm in words[1:]:
                self.programs.pop(nm.lower(), None)
            return ["pass"]
        raise Unsupported(f"program {sub} is not supported")

    def cmd_capture(self, text, toks, stmt):
        raise Unsupported("bare capture without a command is not supported")

    def cmd_quietly(self, text, toks, stmt):
        raise Unsupported("bare quietly without a command is not supported")


def t_depth_is(tok: Tok, depth: int) -> bool:
    return tok.depth == depth


def translate_text(text: str, source_name: str = "<memory>", llm_hook=None, source_dir=None) -> TranslationResult:
    translator = Translator(llm_hook=llm_hook, source_dir=source_dir)
    return translator.translate(text, source_name)


def translate_file(path, llm_hook=None) -> TranslationResult:
    p = Path(path)
    text = p.read_text(encoding="utf-8", errors="replace")
    return translate_text(text, source_name=str(p), llm_hook=llm_hook, source_dir=p.parent)
