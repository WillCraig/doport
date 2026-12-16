# AGENTS.md — working on doport

Instructions for autonomous agents (and humans) modifying this repository. If anything here
conflicts with CONTRIBUTING.md, this file wins for agents; keep them in sync.

## Project purpose

doport translates Stata `.do` files to runnable Python (pandas for data work, statsmodels —
and pyfixest when installed — for estimation) and verifies the translated output against Stata
`.log` output (`doport check`). It is Will Craig's first public tool, so **correctness and
honesty over breadth**: a smaller feature that matches Stata exactly beats a larger one that
almost matches. Anything not translated exactly is emitted as an `# UNVERIFIED` block containing
the original Stata — never guessed, never partially translated.

## Architecture map

| File | Role |
|---|---|
| `src/doport/grammar.lark` | Lark grammar: full expression grammar (`expr` start) + generic statement tokenization (`statement` start). |
| `src/doport/parser.py` | Statement scanner (`split_do_file`): comments, `///` continuations, `#delimit`, block `{ }` bodies, `program define` spans. Lexer helpers (`lex_statement` with paren depth, `parse_expr_tree`). |
| `src/doport/translator.py` | The translator. Sequential statement walk; macros expanded as it goes (literal macros substituted as text, dynamic values like `e(N)`/`_b[x]` become sentinel identifiers). One `cmd_<name>` handler per Stata command. Segmentation helpers: `_body_and_options`, `_parse_options` (space-separated options), `_split_qualifiers` (`if`/`in`/weights), `_term_specs` (`i.`/`c.`/`##` expansion). Unsupported → `Unsupported` exception → `# UNVERIFIED` block. |
| `src/doport/runtime.py` | `PREAMBLE` string emitted atop every generated script: Stata-semantics helpers (`_eq`, `_gt`, ...), data helpers, `_fit_model`, `_esttab`, factor expansion, `_print_est`. Generated scripts must stay standalone (stdlib + pandas/numpy/statsmodels; pyfixest/openpyxl optional behind try/except at the top). |
| `src/doport/check.py` | Log-number extraction (output lines only, SMCL stripped) and tolerant greedy matching; `check_package` runs translations in a subprocess and scores them. |
| `src/doport/cli.py` | `doport translate` / `doport check` entry points. |
| `tests/` | pytest suite. `tests/conftest.py::exec_do` transpiles+executes Stata snippets against in-memory dataframes. `tests/verified/` holds fixtures whose expected numbers come from published Stata output (see its `SOURCES.md`). |
| `scripts/download_fixtures.py` | Scores doport against two Dataverse replication packages (downloads to a scratch dir; never commit downloads). |

Key invariants:

- **Never partial-translate.** A handler either covers a statement's exact semantics or raises
  `Unsupported`. Options outside the implemented subset → `Unsupported`, not ignored (a small
  display-only ignore list is the documented exception).
- **Stata semantics, not Python intuition**: missing > all numbers, `. == .` true, missing
  truthy in `if`, x/0 = missing, half-away-from-zero rounding, Stata small-sample corrections
  for robust/clustered SEs, collinear regressors dropped.
- **No inline imports** anywhere (generated preamble included): imports at file top only
  (the preamble's try/except optional-dependency imports at its top are the one pattern).
- Macro expansion is sequential and stateful; known-column tracking for wildcards
  (`_known_columns`) is invalidated by reshape/merge/drop/etc.

## The checklist honesty rule

The README support checklist is the public contract. **Tick a box only when a passing test
verifies that command against Stata-faithful expected output** — ideally a fixture in
`tests/verified/` traced to published Stata output (manuals, UCLA OARC worked examples,
replication packages shipping `.log` files), otherwise a unit test whose expected values are
computed independently (e.g. statsmodels/pandas ground truth in the test itself). Never invent
expected numbers. Partial support is written inline next to the item (which options/forms
work); a partly-working command stays ticked **with** the caveat, or unticked if the common
case doesn't work. When in doubt, leave the box unticked and say why in the PR.

## Adding a command, step by step

1. **Check the grammar** (`grammar.lark`): statement tokenization is generic, so most commands
   need no change. Touch the grammar only for genuinely new token shapes.
2. **Add/extend the handler** in `translator.py` (`cmd_<name>`, register in dispatch). Reuse
   helpers (`_split_qualifiers`, `_mask_code`, `_weight_code`, `_parse_options`,
   `_term_specs`, `_var_tokens`). Raise `Unsupported` for every option/form outside the subset.
3. **Runtime helper if needed** in `runtime.py`'s `PREAMBLE`. Keep it dependency-light and
   Stata-semantics-first; add a regression test for any semantic encoded.
4. **Tests**: unit test(s) in `tests/` via `exec_do`, expected values computed independently;
   add a verified fixture under `tests/verified/` when a citable published output exists
   (record URL + data source in `SOURCES.md`; store data download-on-demand, expected numbers
   as YAML/JSON).
5. **Tick the README box** (with inline partial-support notes) only once those tests pass.
6. **Run lint + tests**: `ruff check src tests scripts && pytest -q` — both must be green.
7. Optionally re-score fixtures: `python3 scripts/download_fixtures.py`.

## Test / lint commands

```bash
pip install -e ".[dev]"        # runtime + pytest + ruff + optional deps
ruff check src tests scripts   # lint (config in pyproject.toml)
pytest -q                      # full suite (35+ tests; verified corpus included)
doport check tests/fixtures/example/   # synthetic end-to-end fixture: expect 49/49
```

## PR conventions (hands-off workflow)

- **Issue first.** Every change starts as a GitHub issue (use the templates). Backlog issues are
  labeled by category (`estimation`, `output`, ...) and risk (`risk:1-2` internal/additive,
  `risk:3` changes existing translation semantics or check scoring).
- **Small PRs, one issue each**, branch `cursor/<descriptive-name>-0b8d` off `main`, body ends
  with `Closes #N` (or `Refs #N` while the issue is only partly done, with what's partial
  spelled out). Squash-merge.
- **No GitHub stacked PRs.** Branch off `main`, land the PR, then start the next issue, so
  `main` keeps moving. Stacked PRs refuse the normal merge endpoint and make sequential
  landing painful.
- Commits as Will Craig: `24501963+WillCraig@users.noreply.github.com` (already the repo git
  config; don't override).
- **Merging your own PRs**: an agent may self-merge once tests + ruff pass, CI is green, and
  the README checklist stays honest — including PRs that change existing output or `check`
  scoring. **Call out any scoring changes** (tolerances, matching rules, what counts as a
  match) in the PR body and the final report so Will sees them at a glance. Output-changing
  PRs should be backed by a cited verified fixture that now passes whenever published Stata
  output exists to cite.
- CI is free `ubuntu-latest` only (`.github/workflows/test.yml`): ruff + pytest on 3.11/3.12.
- Never commit downloaded datasets, generated `.py` translations of external packages, or
  secrets. The LLM hook stays off by default; no API keys in the repo, ever.
- Credit prior art (`skranz/stata2r`, `seanmcraig/stata2r`) without copying GPL code into this
  MIT project.
