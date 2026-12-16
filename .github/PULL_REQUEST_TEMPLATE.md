## What & why

<!-- One issue per PR, branched off main (no GitHub stacked PRs). Link it: Closes #N, or Refs #N if partial -->

## Checklist honesty

- [ ] Every README checklist box ticked in this PR has a passing test against Stata-faithful expected output (verified fixture in `tests/verified/` with citation, or test-computed ground truth)
- [ ] Partial support is noted inline next to the item (which options/forms work); nothing overclaimed
- [ ] Unsupported options/forms raise `Unsupported` (no partial translation, no silent ignores beyond the documented display-only list)

## Semantics risk

- [ ] Additive only (new commands/handlers; existing translations unchanged)
- [ ] Changes existing output or `check` scoring (`risk:3`) — **call out scoring changes explicitly** under "What & why" (tolerances, matching rules, what counts as a match); self-merge is allowed once CI is green and the checklist above stays honest

## Tests

- [ ] `ruff check src tests scripts` clean
- [ ] `pytest -q` green; new tests/fixtures listed:

<!-- e.g. tests/test_estimation.py::test_nbreg; tests/verified/nbreg_ucla.yaml (3/3 pass) -->
