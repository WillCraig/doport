# doport

**Translate Stata `.do` files to runnable Python — and check the numbers against your Stata logs.**

`doport` parses Stata do-files with a real grammar (Lark), translates data-management commands to
pandas, regressions to statsmodels (and multi-way fixed effects to pyfixest when installed), and
emits a standalone Python script. `doport check` then runs the translation and diffs every number
it prints against the numbers in your Stata `.log`/`.smcl` output, reporting a match score such as
`matched 92/94`.

This is v0.1, aimed first at correctness on common social-science do-files. Anything `doport`
doesn't fully support is emitted as a clearly marked `# UNVERIFIED` block containing the original
Stata — it never silently half-translates a command. The support checklist below is the source of
truth for what works: an item is only checked when tests pass.

## Install

```bash
pip install doport
```

Requires Python 3.11+. Optional extras:

- `pip install "doport[fe]"` — pyfixest, for `reghdfe` multi-way fixed effects
- `pip install "doport[excel]"` — openpyxl, for `import excel` and `putexcel`
- `pip install "doport[graphs]"` — matplotlib, for `twoway`, `histogram`, `coefplot`, `marginsplot`, and `graph export`
- `pip install "doport[docx]"` — python-docx, for `putdocx`
- `pip install "doport[pdf]"` — reportlab, for `putpdf`
- `pip install "doport[all]"` — everything

From source: `pip install -e ".[dev]"` (also installs pytest and the test dependencies).

## Quickstart

```bash
# Stata -> Python (writes analysis.py beside the do-file by default)
doport translate analysis.do            # or: doport translate analysis.do -o analysis.py

# Run the translation and score it against the Stata log
doport check path/to/replication/package/
```

`translate` prints how many statements were supported vs. left `# UNVERIFIED`. Add `--strict` to
exit non-zero when anything is unverified.

`check` pairs each `.do` file with a same-stem `.log`/`.smcl` in the same directory, runs the
translated code in that directory, and compares numbers. Output ends with a line like:

```
matched 92/94 (97.9%), unverified 3
```

followed by one line per unmatched number (the log line it came from and the closest Python
value, if any). Exit codes: `0` = every number matched and nothing unverified; `1` = mismatches
or unverified statements; `2` = errors (missing files, or no numbers found in the logs). Use
`--json` for machine-readable output, `--aggregate` to pool all do-files in a directory against
the directory's log numbers, and `--abs-tol`/`--rel-tol` to adjust matching tolerance.

### How matching works

Numbers are extracted from log **output lines only** (prompt lines starting with `.` or `>` are
skipped, as are header/footer lines like `opened on`/`closed on`), with SMCL markup stripped and
thousands separators handled. A log number matches if some not-yet-used Python-output number
agrees with it at the precision both sides printed: the tolerance is half a unit in each side's
last printed digit (their rounding errors) plus one unit in the coarser side's last digit, so a
translation that differs only beyond Stata's printed digits matches, while one that is wrong
inside those digits does not. The report breaks matches down as exact / printed-precision /
tolerance / mismatched. Each Python number can match at most one log number. (`--abs-tol` /
`--rel-tol` still govern comparisons where a value has no printed form, e.g. the verified-fixture
harness's stored expected values.)

## Support checklist

Checked = covered by passing tests in `tests/`. Items with notes are **partial**: only the listed
options/forms work; anything else in that command becomes `# UNVERIFIED` rather than a guess.
Unchecked items are the visible roadmap.

### Data management

- [x] `use`, `save`, `saveold`, `clear`
- [x] `import delimited` (common forms), `export delimited`
- [x] `import excel` (`sheet()`, `firstrow`; needs the `excel` extra) — `cellrange()` not supported
- [x] `gen` / `replace` (full expression grammar, `if`/`in` qualifiers, `_n`/`_N`)
- [x] `egen` — `mean`, `sum`/`total`, `count`, `min`, `max`, `median`, `pctile`, `rank`, `group`, `tag`, `rowmean`, `rowsum`/`rowtotal`, `rowmin`, `rowmax`, `rowmiss`, `rowcount`, with `by()`
- [x] `drop`, `keep` (variable lists, or `if`/`in` forms)
- [x] `rename` (including `lower`/`upper`)
- [x] `sort`, `gsort` (descending `-var`)
- [x] `recode` (numeric ranges and value lists, `gen()`) — `else=` not supported
- [x] `encode`, `decode` — note: `decode` uses labels from `label define`/`label values` in the do-file; labels stored inside the `.dta` are not read
- [x] `destring` (`gen()`, `replace`, `ignore()`, `force`), `tostring`
- [x] `merge` 1:1, 1:m, m:1, m:m (Stata positional matching with recycling), `update`/`replace`, `keepusing()`, `keep()` (incl. numeric codes), `generate()`/`indicator()`/`nogenerate`
- [x] `append` (multiple `using()` files)
- [x] `collapse` (common functions, `by()`)
- [x] `reshape long` / `reshape wide` (+ `short` as a `wide` alias) — required `i()`, `j()` with optional values subsets/ranges (`j(year 80-82)`), `@` stub patterns, multiple stubs, `string`/`underscore` j identifiers, omitted `j()` on long (creates variable `j`), bare `reshape long`/`wide` reversal of the last reshape; non-`i()` variables must be constant within `i()` as in Stata — `favor()`, if/in qualifiers, `reshape error`/`clear`, and the advanced `reshape i/j/xij/xi` syntax not supported
- [x] `duplicates drop` / `tag` / `list` / `report`
- [x] `preserve` / `restore`
- [x] `cd`, `label define`/`values`/`data`/`variable` (tracked for `decode`; otherwise no output effect)
- [x] `set seed` (fixes the NumPy seed), other `set` options ignored as no-ops
- [x] `mvdecode` / `mvencode` (numeric varlists incl. `_all`, `if`/`in`, `mv()` value/range rules, `mvencode` `override`; system missing only — extended missing codes `.a`–`.z` and `else=` not supported), `contract` (`freq()`, `nomiss`, `zero`, `if`/`in`; weights and `cfreq()`/`percent()`/`cpercent()`/`float`/`format()` not supported), `fillin`, `joinby` (pairwise cross-product join on explicit or common keys; `unmatched()`, `update`, `replace`, `merge()` not supported)

### Estimation

- [x] `reg` / `regress` — `i.`/`c.` factor notation, `##` and `#` interactions, collinear variables dropped Stata-style, `nocons`, `level()`
- [x] `logit`/`logistic` (`or` odds-ratio display), `probit` (including `offset()`)
- [x] `ologit`
- [x] `poisson` (`offset()`, `exposure()`, `irr` display)
- [x] `areg` (absorb), `reghdfe` (absorb; multi-way FE via pyfixest with the `fe` extra, otherwise a dummy-variable fallback — `dof()`/`savefe` not supported)
- [x] `xtreg, fe`/`re` (partial: fixed effects via LSDV; random effects Swamy–Arora GLS with conventional VCE — `sa`/`mle`/`pa` and `vce(robust/cluster)` not supported; Stata has no `xtreg, fd` option — first differences are `regress` on `D.`-differenced variables, or `xtivreg, fd` for IV)
- [x] Standard errors: `robust`, `hc1`/`hc2`/`hc3`, and `cluster()` (one variable; two variables via Cameron-Gelbach-Miller with Stata's small-sample corrections, linear models only — with two-way clustering, fixed-effects models use the dummy-variable fallback, so >1,000 absorbed levels raise a clear error instead)
- [x] Weights: `aweight`, `fweight`, `pweight` — `pweight` implies robust VCE by default in `reg`/`logit`/`probit`/`poisson`/`nbreg`/`ivregress` (Stata default); weighted `glm` and weighted `xtreg` are unsupported (UNVERIFIED)
- [x] `svyset` (single-stage designs: pweight, `strata()`, `cluster()`/PSU var or `_n`, stage-1 `fpc()`, `singleunit(missing/certainty)`) and the `svy:` prefix for `reg`/`logit`/`logistic`/`probit`/`poisson`/`mean` with Taylor-linearized VCE and design df (#PSU − #strata), including `svy, subpop([varname] [if exp]):` (point estimates fit on subpopulation rows; linearization over the full estimation sample with zero scores outside the subpopulation; strata without subpopulation observations omitted; default design df counts all PSUs in the kept strata) — multi-stage (`||`) designs, `subpop()` with `dof()`/`dofsubpop`, and `svy:` for other commands unsupported
- [x] `mean` (joint means over the common nonmissing sample with conventional VCE `S/n`, `level()`; also under `svy:`/`svy, subpop():` above — weights on plain `mean`, `over()`, and `predict`/`margins` after `mean` not supported)
- [x] `test`, `testparm` (linear hypotheses)
- [x] `ivregress 2sls` / `liml` — endogenous/instrument parentheses, `i.` instruments, `vce(robust)`/`vce(cluster var)`, `small`; `gmm`/`cue` estimators not supported
- [x] `nbreg` (NB2 mean dispersion, `irr` display, `offset()`/`exposure()`, robust/cluster SEs)
- [x] `glm` (partial: binomial/poisson families with logit/probit/cloglog/log/identity/power links plus gaussian/normal with identity link (default family; OIM VCE, `noconstant`), binomial denominators, `offset()`/`exposure()` for binomial/poisson only; conventional OIM VCE only — gamma/nbinomial/igaussian families, non-identity gaussian links, weights/offset() for gaussian, and `vce(robust/cluster)` not supported), `cloglog`, `mlogit` (partial: `baseoutcome()`/`rrr` supported; weights and postestimation — `predict`/`margins`/`test`/`lincom`/`esttab` — not supported, except `estat ic`); `mprobit` pending
- [ ] `sem` / `gsem`, `mixed`, survival models (`stcox`, `streg`)
- [x] `xtlogit` (partial: `xtlogit, fe` = Chamberlain conditional logit with conventional VCE, `or` display, `predict, xb`; `xtlogit`/`xtlogit, re` = random-effects logit via adaptive Gauss–Hermite quadrature (default 12 points; `intpoints()`/`intmethod(mvaghermite|ghermite)`, `noconstant`, `or` display, conventional OIM VCE, `/lnsig2u`/`sigma_u`/`rho`) — `pa`, weights, and `vce()` options not supported)
- [x] `jackknife:` prefix (partial: default `_b` coefficients after unweighted OLS `regress` on a complete estimation sample, with `mse` and `level()` options; exp lists, `cluster()`/`keep`/`saving()`, and other commands unsupported) — `bootstrap:` prefix still pending/unsupported
- [ ] `heckman` and other selection models

### Postestimation

- [x] `predict` (`xb`, `pr`, `mu`/`predict`, `residuals`; `outcome(n)` for `ologit`)
- [x] `margins` (partial: `dydx(varlist)` for continuous variables and factor variables (discrete change from base, including factor interactions), `dydx(*)`/`dydx(all)`, categorical margins `margins i.var` / `margins c.var`, interaction cells `margins a#b`/`a##b`, multiple varlist terms, bare `margins`, `at(...)` single/multi-variable incl. numlist ranges and `(mean)`/`(median)`/`(pN)` statistic forms, `atmeans`, `subpop()` as an if-style qualifier, `over()` single variable) — `dydx()` interaction terms and `c.` prefixes, `dydx()`/`at()` combined with continuous variables, multi-variable `over()`, `post`, `predict()`, `vce(unconditional)` not supported
- [x] `estimates store` / `restore` / `drop` / `clear`, `eststo` (named, unnamed, `eststo clear`)
- [x] `lincom` (linear combinations of coefficients — bare names, `_b[]`/`coef[]`, factor levels; `or`/`irr` display transforms, `level()`, `df()`; nonlinear expressions unsupported), `nlcom` (nonlinear combinations via the delta method — single/multiple named or block-named expressions, `_b[...]`/`coef[...]` references, common functions (`exp`, `ln`/`log`, `sqrt`, `abs`, `normal`, `min`/`max`, ...), `level()`/`df()`/`eform`/`noheader`, `post` with bare redisplay and `r(b)`/`r(V)` storage; multi-equation `_b[eq:coef]` not supported), `estat ic` (AIC/BIC/AICc/CAIC, `n()`, `df()`, `aiccorrected`/`aicconsistent`/`all` after `regress`, `logit`, `probit`, `poisson`, `nbreg`, `ologit`, `glm`, `cloglog`, `mlogit` when unweighted and no FE/svy), `estat vif` (centered VIF after unweighted `regress` with an intercept; `uncentered` and non-OLS models unsupported) — `suest` and other `estat` subcommands (`classification`, `gof`, `summarize`, `vce`, ...) pending/unsupported
- [ ] postestimation after fixed-effects models (`margins` after `areg`/`reghdfe`/`xtreg, fe`)

### Output

- [x] `summarize` (default statistics and `meanonly`) — `detail`, `level()`, `sepby()` not supported
- [x] `tabulate` one-way (frequencies, percents, cumulative, `gen()` dummies, `missing`, `nolab`) — two-way cell/row/col percentages and `matsize` tables not supported
- [x] `count`, `describe` (bare form only), `display`
- [x] `esttab` / `estout` / `outreg2` — TeX, CSV, and display tables; `keep()`/`drop()` (with wildcards), `b(%fmt)`, `se`, star thresholds, `scalars()`, `mtitles()`, `dec()`, `noconstant`, `append` — `cells()` supported only for `estpost tabstat` results (below), Excel/Word styles, `booktabs` styling options beyond display-ignored cosmetics not supported
- [x] `putexcel` (partial: `set` with `sheet()`/`modify`/`replace`/`sheet(..., replace)`, `A1`/range assignments of scalar expressions, `merge`, `nformat()` (named subset or quoted Excel format), `bold`/`italic`/`underline`/`strikeout`, horizontal/vertical alignment, `txtwrap`; needs the `excel` extra — `matrix()`, `formula()`, `etable`, returned results, `image()`, `open`/`save`/`using`, borders/fills/fonts, `overwritefmt`, and date options not supported)
- [x] `putdocx` (partial: `begin`, `clear`, `paragraph`, `text` with `bold`/`italic`/`underline` runs, `table name = (rows, cols)` with `table name(i,j) = (expr)` cells and the same run formatting, `save` with `replace`; needs the `docx` extra — `begin`/`paragraph`/other table options, `append`/`using`/`pagebreak`, other formatting and contents forms not supported)
- [x] `putpdf` (partial: `begin`, `clear`, `paragraph`, `text` with `bold`/`italic`/`underline` runs, `table name = (rows, cols)` with `table name(i,j) = (expr)` cells and the same run formatting, `save` with `replace`; needs the `pdf` extra — `begin`/`paragraph`/other table options, `image`/`append`/`using`/`pagebreak`, other formatting and contents forms not supported)
- [x] `estpost tabstat` (partial: `c(stat)`/`columns(statistics)` required — Stata's default `columns(variables)` not supported — `statistics(mean sd count min max sum median)` (default `mean`), weights; `by()`/`fast` not supported) and `estadd local`/`scalar` (single stored-estimate target via `: estname`, usable via `esttab scalars()`)
- [x] Graphs (partial: `twoway scatter`/`line`/`connected`/`bar` (one y vs one x, `if`/`in`, line `sort`/`cmissing()`, bar `base()`/`barwidth()`/`baroffset()`/`horizontal`), `histogram` (continuous: default `bins` rule, `bins()`/`bin()`/`width()`/`start()`, `density`/`fraction`/`frequency`/`percent`, `if`/`in`), `coefplot` (last or named stored estimates, coefficient markers and model-level CIs), `marginsplot` (bare form after a single last `margins` result: categorical/`at()`/`dydx()`/interaction-cell margins and `over()` series, plotted with the same 95% z CIs as `margins`), and `graph export` to PNG/PDF/SVG with `replace`; needs the `graphs` extra — weights, multiple y variables/overlaid plots, `histogram` `discrete`/density overlays/`by()`, other `graph` subcommands, `coefplot`/`marginsplot` options and `grstyle` not supported; titling/legend/axis-label/scheme options are accepted as display-only no-ops)

### Programming and macros

- [x] Comments (`*`, `//`, `/* */`), `///` line continuations, `#delimit`
- [x] Locals and globals: literal text, `` `=expr `` evaluation, deletion; dynamic values (`e(N)`, `r(mean)`, `_b[x]`, `_se[x]`) referenced from expressions
- [x] `foreach` of `varlist`/`namelist`/`numlist`/`local`/string lists (unrolled, so `` i.`v' `` and `` gen `v'2 `` work)
- [x] `forvalues` (literal ranges unrolled; dynamic bounds become a real Python loop)
- [x] Block `if (...) { ... }` on scalar conditions
- [x] Prefixes: `qui`/`quietly`, `cap`/`capture`/`capt` (sets `_rc` for `if _rc` branching), `bysort:` (and bare `bysort g:`), `by:` — both colon and colon-less forms
- [x] `tempvar`, `tempname`, `tempfile`
- [x] Matrix commands: `mat NAME = expr` (`J()`, `nullmat()`, subscripts with ranges/lists/equation prefixes, `,`/`\` joins, `+`/`-`, `e(b)`/`e(V)`), `mat list`, `mat rown`/`coln`(ames), `gettoken` — element assignment (`mat A[1,2]=`) and `*`/`/`/transpose operators unsupported
- [x] `do` / `run` includes (static filenames, inlined relative to the do-file)
- [x] Stata command abbreviations (`sum`, `tab`, `g`, `loc`, `glo`, ...)
- [x] `program define` / `end` (and bare `program NAME`): user programs are inlined at call sites with positional/named args and their own local-macro scope (caller locals invisible inside, callee locals do not leak out, globals persist); `syntax namelist`/`varlist`/`anything`/`name` and the `eclass` option supported (other syntax specs/options unsupported); `ereturn post`/`local`/`scalar` supported; `exit`/`return` unsupported
- [x] `else` blocks (including `else if` chains)
- [x] `while` loops (scalar condition re-evaluated each iteration; loop-carried locals/globals become runtime values, so they work in expression and string positions but not inside variable names; `continue` / `continue, break` supported inside `while` and dynamic-bounds `forvalues`)
- [ ] Extended macro functions (partial: `: word count`, `: word #`, `: piece # # of` with `, nobreak`, `: strlen`/`: ustrlen`, `: copy`, `: subinstr` with `all`/`word`/`count()`, `: list` with `uniq`/`dups`/`sort`/`rsort`/`retokenize`/`clean`/`sizeof`/`posof` and `|`/`&`/`-`/`==`/`===`/`in`, matrix metadata `: rownames`/`: colnames`/`: rowfullnames`/`: colfullnames`/`: roweq`/`: coleq`/`: rowsof`/`: colsof` with optional `, quoted` and `e(b)`/`e(V)`/`r(name)` sources; static inputs only, other functions unsupported)
- [ ] `mata`

## Validation on real replication packages

Annotated transcripts used by the hand-scoring pilot were not available to us, so these scores use
explicit, reproducible definitions (reproduce with `python3 scripts/download_fixtures.py`, which
downloads the packages to a scratch directory and scores doport's output):

- **Synthetic end-to-end fixture** (`tests/fixtures/example/`): `matched 49/49 (100%)`, unverified 0.
- **NJABRM** ([doi:10.7910/DVN/NJABRM](https://doi.org/10.7910/DVN/NJABRM)): the shipped
  `codebook.log` is a `summarize *` + `codebook` log, not a log of the replication do-files, so
  the meaningful fidelity score is the summarize block: doport's `use` + bare `summarize`
  reproduces **476/476** numbers from the Stata `summ *` table. Running both replication do-files
  natively (aggregate mode vs. the whole log) matches 834/1515 numbers with 10 unverified
  statements; the tables do-file translates 67 statements with 0 unverified, and the figures
  do-file 13 with 10 unverified (graph commands).
- **OEGXOW** ([doi:10.7910/DVN/OEGXOW](https://doi.org/10.7910/DVN/OEGXOW)): this package ships
  TeX tables, not logs, so generated `.tex` output is scored against the shipped tables
  (statistical numbers only; LaTeX formatting counts excluded): **156/237 overall** — Table 1:
  39/42, Table 2: 54/57, Table 4: 63/66, Appendix Tables 1/3: not generated (the authors'
  `appendmodels` program, incl. `ereturn post`, is now supported, so Table 1 generates with
  matching coefficients, SEs, and N row; each table's remaining 3 unmatched numbers are the
  p-value thresholds printed inside the shipped table's `postfoot` footnote). Appendix Tables 1/3 are
  not generated because `run_all_exhibits.do` aborts at Figure 3 — the do-file references
  `educ` but the shipped panel data names the variable `education` (Stata errors identically) —
  before the appendix do-files run. 77 statements translated, 80 unverified (mostly
  graph/coefplot/`sem` lines, repeated per unrolled loop iteration).

## Limitations

- Generated Python assumes the Stata semantics that commonly matter: missing values compare
  greater than every number (`. > 5` is true, `. == .` is true, missing in an `if` qualifier is
  true), robust/clustered standard errors use Stata's corrections, and collinear regressors are
  dropped. Where Stata and Python genuinely differ (e.g. label handling), the translation follows
  Stata and notes it inline.
- `decode` depends on `label define`/`label values` appearing in the do-file; labels stored
  inside `.dta` files are not carried over.
- Two-way clustering is supported for linear models only (not logit/nbreg/etc.), and with fixed effects it bypasses pyfixest (dummy-variable fallback with a >1,000-level guard).
- Fixed effects: `reghdfe` uses pyfixest when the `fe` extra is installed, else a
  dummy-variable fallback that is fine for a few dozen categories but slow/memory-heavy beyond
  that.
- Nothing unsupported is ever guessed: the original Stata is preserved in an `# UNVERIFIED`
  block with the reason, and `pass` keeps the script runnable.

## Optional LLM hook

For statements doport can't translate, you can plug in your own LLM translator hook
(`doport translate --llm-hook mymodule:my_function`). The hook receives the original Stata and
its context; whatever Python it returns is inserted under an `# UNVERIFIED (line N): llm-hook`
marker so machine-generated code is always visually distinct from verified translations. The
hook is off by default, and no API keys or credentials are read from the repository.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for how to add a command (parser rule → translator →
runtime helper → tests → tick the checklist box).

## Prior art and license

doport stands on prior art by others, notably
[`skranz/stata2r`](https://github.com/skranz/stata2r) and
[`seanmcraig/stata2r`](https://github.com/seanmcraig/stata2r), which established the
Stata-to-scientific-Python/R translation approach this project continues. doport is original
work written for this repository (no GPL code was copied) and is released under the
[MIT License](LICENSE).
