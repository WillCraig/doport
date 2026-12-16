"""Do-file preprocessing and Lark-based parsing.

Pipeline: strip comments (``*``, ``//``, ``/* */``) and join ``///``
continuations while respecting strings, split into logical statements
honoring ``#delimit``, group ``{ ... }`` blocks, then tokenize each
statement with the Lark grammar in ``grammar.lark`` and parse expressions
with the same grammar.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from lark import Lark

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")


@dataclass
class Statement:
    """One logical Stata statement (comments already blanked)."""

    text: str
    lineno: int = 1
    # For block statements: header before '{', body statements, suffix after '}'.
    header: str | None = None
    body: list[Statement] = field(default_factory=list)
    suffix: str = ""
    # Attached `else { ... }` / `else if (...) { ... }` chain (if-blocks only).
    else_stmt: Statement | None = None

    @property
    def is_block(self) -> bool:
        return self.header is not None

    def original(self) -> str:
        if self.is_block:
            inner = "\n".join(s.original() for s in self.body)
            text = f"{self.header} {{ {inner} }}"
            if self.else_stmt is not None:
                text += " " + self.else_stmt.original()
            return text + self.suffix
        return self.text


@dataclass
class Tok:
    type: str
    value: str
    start: int
    end: int
    depth: int = 0  # paren/bracket depth at this token


@lru_cache(maxsize=1)
def _parser() -> Lark:
    grammar = _GRAMMAR_PATH.read_text(encoding="utf-8")
    return Lark(
        grammar, parser="lalr", start=["start", "statement", "expr"], keep_all_tokens=True
    )


@lru_cache(maxsize=1)
def _lexer() -> Lark:
    grammar = _GRAMMAR_PATH.read_text(encoding="utf-8")
    return Lark(
        grammar, parser="lalr", start=["start", "statement", "expr"], lexer="basic"
    )


def parse_expr_tree(text: str):
    """Parse a Stata expression with the Lark grammar. Raises on failure."""
    return _parser().parse(text.strip(), start="expr")


def lex_statement(text: str) -> list[Tok]:
    """Tokenize one logical statement; annotates paren/bracket depth."""
    toks: list[Tok] = []
    depth = 0
    for t in _lexer().lex(text):
        v = t.value
        if v in (")", "]"):
            depth = max(depth - 1, 0)
        tok = Tok(t.type, v, t.start_pos, t.end_pos, depth)
        toks.append(tok)
        if v in ("(", "["):
            depth += 1
    return toks


def validate_statement(text: str) -> bool:
    """True if the Lark statement grammar accepts the text."""
    try:
        _parser().parse(text.strip(), start="statement")
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------


def _continuation_index(line: str):
    """Index of a /// continuation marker in this line, or None.

    Handles both trailing `///` and `/// comment` forms (used in the wild,
    e.g. coefplot blocks ending `... /// END OF TIMING`). A marker counts
    when it is outside a double-quoted string and is followed by whitespace
    or end-of-line.
    """
    in_str = False
    i = 0
    while i < len(line):
        c = line[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            i += 1
            continue
        if line.startswith("///", i):
            nxt = line[i + 3] if i + 3 < len(line) else ""
            if nxt == "" or nxt.isspace():
                return i
        i += 1
    return None


def _join_continuations(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    buf = ""
    for line in lines:
        idx = _continuation_index(line)
        if idx is not None:
            buf += line[:idx] + " "
        else:
            buf += line
            out.append(buf)
            buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out)


def _skip_string(text: str, i: int) -> int:
    """Return index just past a string starting at i (\" or `\" compound)."""
    n = len(text)
    if text.startswith('`"', i):
        j = text.find("\"'", i + 2)
        return n if j < 0 else j + 2
    if text[i] == '"':
        j = i + 1
        while j < n:
            if text[j] == "\\":
                j += 2
                continue
            if text[j] == '"':
                return j + 1
            if text[j] == "\n":
                return j  # unterminated; bail at newline
            j += 1
        return n
    return i + 1


def blank_comments(text: str) -> str:
    """Replace comment characters with spaces (newlines preserved)."""
    out = list(text)
    n = len(text)
    i = 0
    at_line_start = True  # only whitespace seen since newline
    while i < n:
        c = text[i]
        if c == "\n":
            at_line_start = True
            i += 1
            continue
        if c in (" ", "\t", "\r"):
            i += 1
            continue
        # block comment /* ... */ (nestable in doport; harmless if unused)
        if text.startswith("/*", i):
            depth = 1
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and depth:
                if text.startswith("/*", i):
                    depth += 1
                    out[i] = out[i + 1] = " "
                    i += 2
                elif text.startswith("*/", i):
                    depth -= 1
                    out[i] = out[i + 1] = " "
                    i += 2
                else:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
            at_line_start = False
            continue
        # // line comment (/// already joined away)
        if text.startswith("//", i):
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # * full-line comment
        if c == "*" and at_line_start:
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
            continue
        # string literal: copy verbatim
        if c == '"' or text.startswith('`"', i):
            j = _skip_string(text, i)
            i = j
            at_line_start = False
            continue
        at_line_start = False
        i += 1
    return "".join(out)


def _line_offsets(text: str) -> list[int]:
    offs = [0]
    for idx, ch in enumerate(text):
        if ch == "\n":
            offs.append(idx + 1)
    return offs


def _lineno(offs: list[int], pos: int) -> int:
    lo, hi = 0, len(offs) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if offs[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo + 1


def _find_block_end(text: str, brace_pos: int) -> int:
    """Index of matching '}' for '{' at brace_pos (string aware)."""
    depth = 0
    i = brace_pos
    n = len(text)
    while i < n:
        c = text[i]
        if c == '"' or text.startswith('`"', i):
            i = _skip_string(text, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n  # unbalanced: consume rest


_BLOCK_HEADS = {"foreach", "forvalues", "if", "while", "program", "else"}
_PREFIX_WORDS = {"cap", "capture", "qui", "quietly", "noisily", "surely"}


def _is_block_header(header: str) -> bool:
    """True if a '{' here starts a Stata block (loop/if/program), as opposed
    to a brace inside e.g. an esttab option like prefix(\\multicolumn{@span}{c}{)."""
    stripped = header.strip()
    if not stripped:
        return True
    words = stripped.replace(":", " ").split()
    if not words:
        return True
    first = words[0].lower()
    if first in _BLOCK_HEADS:
        return True
    if first in _PREFIX_WORDS and len(words) > 1 and words[1].lower() in _BLOCK_HEADS:
        return True
    return stripped.lower().endswith("else")


def scan_statements(text: str, delimit: str = "\n", base_offs=None) -> list[Statement]:
    """Split blanked text into statements honoring #delimit and { } blocks."""
    offs = base_offs if base_offs is not None else _line_offsets(text)
    stmts: list[Statement] = []
    n = len(text)
    i = 0
    buf_start = 0
    mode = delimit

    def emit(start: int, end: int) -> None:
        raw = text[start:end]
        if raw.strip():
            lead = len(raw) - len(raw.lstrip())
            stmts.append(Statement(raw.strip(), _lineno(offs, start + lead)))

    while i < n:
        # #delimit directive at statement start
        if not text[buf_start:i].strip():
            j = i
            while j < n and text[j] in " \t":
                j += 1
            if text.startswith("#delimit", j):
                eol = text.find("\n", j)
                if eol < 0:
                    eol = n
                directive = text[j:eol].strip()
                rest = directive[len("#delimit") :].strip()
                mode = ";" if rest == ";" else "\n"
                i = eol + 1 if eol < n else n
                buf_start = i
                continue
        c = text[i]
        if c == '"' or text.startswith('`"', i):
            i = _skip_string(text, i)
            continue
        if c == "{" and _is_block_header(text[buf_start:i]):
            end = _find_block_end(text, i)
            header = text[buf_start:i].strip()
            body_text = text[i + 1 : end]
            body_offs = _line_offsets(body_text)
            # lineno fix-up: body line 1 corresponds to line of '{'
            brace_line = _lineno(offs, i)
            body = scan_statements(body_text, mode, body_offs)
            for s in body:
                s.lineno += brace_line - 1
            # else-chain: `else { ... }` / `else if (...) { ... }` after '}'
            else_stmt = None
            tail = None
            j = end + 1

            def _word_at(pos: int, word: str) -> bool:
                if not text.startswith(word, pos):
                    return False
                after = pos + len(word)
                return after >= n or not (text[after].isalnum() or text[after] == "_")

            def _find_brace(pos: int) -> int:
                k = pos
                while k < n:
                    if text[k] == '"' or text.startswith('`"', k):
                        k = _skip_string(text, k)
                        continue
                    if text[k] == "{":
                        return k
                    if text[k] == "\n" and mode == "\n":
                        return -1
                    k += 1
                return -1

            def _parse_sub_body(brace_pos: int):
                e2 = _find_block_end(text, brace_pos)
                sub_text = text[brace_pos + 1 : e2]
                sub = scan_statements(sub_text, mode, _line_offsets(sub_text))
                bl = _lineno(offs, brace_pos)
                for s2 in sub:
                    s2.lineno += bl - 1
                return sub, e2

            _head_words = header.replace(":", " ").split()
            _is_if_head = bool(_head_words) and (
                _head_words[0].lower() == "if"
                or (_head_words[0].lower() in _PREFIX_WORDS and len(_head_words) > 1 and _head_words[1].lower() == "if")
            )
            while _is_if_head:
                k = j
                while k < n and text[k] in " \t\r\n":
                    k += 1
                if not _word_at(k, "else"):
                    break
                m = k + 4
                while m < n and text[m] in " \t\r\n":
                    m += 1
                if _word_at(m, "if"):
                    b = _find_brace(m)
                    if b < 0:
                        break
                    sub_body, e2 = _parse_sub_body(b)
                    node = Statement("", _lineno(offs, m), header=text[m:b].strip(), body=sub_body)
                    j = e2 + 1
                elif m < n and text[m] == "{":
                    sub_body, e2 = _parse_sub_body(m)
                    node = Statement("", _lineno(offs, k), header="else", body=sub_body)
                    j = e2 + 1
                    if tail is None:
                        else_stmt = node
                    else:
                        tail.else_stmt = node
                    break
                else:
                    break
                if tail is None:
                    else_stmt = node
                else:
                    tail.else_stmt = node
                tail = node
            # suffix until terminator
            suffix_start = j
            while j < n:
                cc = text[j]
                if mode == "\n" and cc == "\n":
                    break
                if mode == ";" and cc == ";":
                    break
                if cc == '"' or text.startswith('`"', j):
                    j = _skip_string(text, j)
                    continue
                j += 1
            suffix = text[suffix_start:j].strip()
            lead = len(text[buf_start:i]) - len(text[buf_start:i].lstrip())
            if header or body:
                stmts.append(
                    Statement(
                        "",
                        _lineno(offs, buf_start + lead),
                        header=header,
                        body=body,
                        suffix=suffix,
                        else_stmt=else_stmt,
                    )
                )
            i = j + 1 if j < n else n
            buf_start = i
            continue
        if (mode == "\n" and c == "\n") or (mode == ";" and c == ";"):
            emit(buf_start, i)
            i += 1
            buf_start = i
            continue
        i += 1
    emit(buf_start, n)
    return stmts


def split_do_file(text: str) -> list[Statement]:
    """Full preprocessing: continuations, comments, statement splitting."""
    text = _join_continuations(text.replace("\r\n", "\n").replace("\r", "\n"))
    blanked = blank_comments(text)
    return scan_statements(blanked)


def split_fragment(text: str, delimit: str = "\n") -> list[Statement]:
    """Split already-blanked fragment text (used for block bodies)."""
    return scan_statements(text, delimit)
