# Contributing to doport

The support checklist in [README.md](README.md) is the source of truth for what works. An item
is checked **only when tests pass**. If a command only works for common options, say so inline
next to the item — do not overclaim.

## Adding a command

1. **Parser rule (only if needed).** Check `src/doport/grammar.lark` first: statement tokenization
   is mostly generic (a command word plus tokens/balanced groups), so most commands need no
   grammar change. Add terminals/rules only when the generic tokenization can't represent the
   syntax (e.g. a new punctuation form), and keep `keep_all_tokens=True` working.
2. **Translator.** Add a `cmd_<name>` handler in `src/doport/translator.py` (register it in the
   dispatch table). Handlers raise `Unsupported` for **anything** outside the subset they
   implement — options, forms, or expressions they can't translate exactly. Never emit a partial
   translation: either the whole statement translates correctly or it lands in an
   `# UNVERIFIED` block with the original Stata. Respect macros already expanded by the
   sequential translation pass, `if`/`in` qualifiers, and weights via the existing helpers
   (`_split_qualifiers`, `_mask_code`, `_weight_code`, `_parse_options`).
3. **Runtime helper (only if needed).** If the semantics don't exist yet, add a helper to the
   `PREAMBLE` string in `src/doport/runtime.py` (it defines every name available in generated
   scripts). Generated code must remain standalone: only stdlib + pandas/numpy/statsmodels
   (+ optional pyfixest/openpyxl behind try/except imports).
4. **Test.** Add tests under `tests/`, following the `exec_do` patterns in `tests/conftest.py`:
   write a small Stata snippet, translate and execute it, assert on the resulting `df`, stored
   estimates, or printed output — and where possible compare numbers directly against
   statsmodels/pandas ground truth computed independently in the test.
5. **Tick the box.** Only after the tests pass: check the item in the README checklist, noting
   inline which options/forms work and which don't. Move roadmap items out of the unchecked list
   only as they genuinely land.
6. **Run everything.** `python3 -m pytest tests/ -q` must be green (and ideally
   `doport check tests/fixtures/example/` still reports 49/49).

## Style and semantics rules

- **Imports at the top of the file only.** No inline imports in function bodies (the preamble in
  `runtime.py` may use a documented try/except optional-import pattern at its top).
- **Stata semantics first.** Match Stata, not Python intuition: missing values sort greater than
  all numbers, `. == .` is true, missing is truthy in `if`, division by zero yields missing,
  `round()` is half-away-from-zero, robust/clustered SEs use Stata's small-sample corrections,
  collinear regressors are dropped. Add a regression test for any semantic you encode.
- **Never guess.** When in doubt about a command's exact behavior, raise `Unsupported` and note
  the gap in the README checklist.
- Keep handlers focused; share segmentation/expansion helpers rather than copy-pasting logic.
