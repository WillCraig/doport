## What & why

<!-- One issue per PR. Link it: Closes #N -->

## Checklist honesty

- [ ] Every README checklist box ticked in this PR has a passing test against Stata-faithful expected output (verified fixture in `tests/verified/` with citation, or test-computed ground truth)
- [ ] Partial support is noted inline next to the item (which options/forms work); nothing overclaimed
- [ ] Unsupported options/forms raise `Unsupported` (no partial translation, no silent ignores beyond the documented display-only list)

## Semantics risk

- [ ] Additive only (new commands/handlers; existing translations unchanged) — safe to merge autonomously
- [ ] Changes existing translation semantics or `check` scoring — **leave open for Will's review** (`risk:3`)

## Tests

- [ ] `ruff check src tests scripts` clean
- [ ] `pytest -q` green; new tests/fixtures listed:

<!-- e.g. tests/test_estimation.py::test_nbreg; tests/verified/nbreg_ucla.yaml (3/3 pass) -->
