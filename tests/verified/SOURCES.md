# Verified examples corpus — sources

Every expected number in this directory comes from **published Stata output** listed below.
No expected value is invented: each was copied from the cited output (and, for the UCLA
pages, machine-checked to appear verbatim in the source text). Data files are **not**
committed; the harness downloads them on demand from the URLs in each YAML fixture.
Fixtures store only the small expected-number tables, with citations.

| Fixture | Published output source | Data (download-on-demand) | Status |
|---|---|---|---|
| `ucla_logit.yaml` | UCLA OARC DAE *Logistic Regression*, archived 2017-02-10: https://web.archive.org/web/20170210084551/http://www.ats.ucla.edu/stat/stata/dae/logit.htm (model table: `logit admit gre gpa i.rank`, N=400) | `binary.dta` from https://stats.idre.ucla.edu/stat/stata/dae/binary.dta (UCLA) | active |
| `ucla_probit.yaml` | UCLA OARC DAE *Probit Regression*, archived 2017-02-10: https://web.archive.org/web/20170210050650/http://www.ats.ucla.edu/stat/stata/dae/probit.htm (`probit admit gre gpa i.rank`) | same `binary.dta` | active |
| `ucla_ologit.yaml` | UCLA OARC DAE *Ordered Logistic Regression*, archived 2017-02-10: https://web.archive.org/web/20170210093646/http://www.ats.ucla.edu/stat/stata/dae/ologit.htm (`ologit apply i.pared i.public gpa`) | `ologit.dta` from https://stats.idre.ucla.edu/stat/data/ologit.dta (UCLA) | active |
| `ucla_nbreg.yaml` | UCLA OARC DAE *Negative Binomial Regression*, archived 2017-02-10: https://web.archive.org/web/20170210130459/http://www.ats.ucla.edu/stat/stata/dae/nbreg.htm (`nbreg daysabs math i.prog`, LR chi2(3)=61.69) | `nb_data.dta` from https://stats.idre.ucla.edu/stat/stata/dae/nb_data.dta (UCLA) | active |
| `stata_manual_xtreg_fe.yaml` | Stata 18 [XT] `xtreg` manual, Example 2 (p.18): https://www.stata.com/manuals18/xtxtreg.pdf (`xtreg ln_w ... , fe` on nlswork; grade & 2.race printed as omitted) | `nlswork.dta` from https://www.stata-press.com/data/r18/nlswork.dta (Stata Press) | active (requires pyfixest; SE tol 2% rel — see fixture comment; `_cons` excluded, normalization-dependent) |
| `stata_manual_xtreg_re.yaml` | Stata 18 [XT] `xtreg` manual, Example 4 (p.21): https://www.stata.com/manuals18/xtxtreg.pdf (`xtreg ln_wage grade age c.age#c.age ttl_exp c.ttl_exp#c.ttl_exp tenure c.tenure#c.tenure 2.race not_smsa south, re`) | same `nlswork.dta` | active (default Swamy–Arora σ̂²uT estimator; z/p printed rounded in the manual, excluded) |
| `stata_manual_ivregress.yaml` | Stata 18 [R] `ivregress` manual, Example 1 (p.7): https://www.stata.com/manuals18/rivregress.pdf (`ivregress 2sls rent pcturban (hsngval = faminc i.region)`, R²=0.5989) | `hsng.dta` from https://www.stata-press.com/data/r18/hsng.dta (Stata Press) | active (2SLS + LIML; `gmm`/`cue` and `vce(hc*)` unsupported) |
| `stata_manual_lincom.yaml` | Stata 18 [R] `lincom` manual, Example 1 (p.4): https://www.stata.com/manuals18/rlincom.pdf (`lincom x2 - x1` and `lincom 3*x1 + 500*x3` after `regress y x1 x2 x3`) | `regress.dta` from https://www.stata-press.com/data/r18/regress.dta (Stata Press) | active (t/p printed rounded in the manual, excluded; nonlinear expressions unsupported) |
| `stata_manual_lincom_or.yaml` | Stata 18 [R] `lincom` manual, Example 2 (p.5): https://www.stata.com/manuals18/rlincom.pdf (`lincom 2.race + smoke, or` after `logit low age lwd i.race smoke ptd ht ui`) | `lbw3.dta` from https://www.stata-press.com/data/r18/lbw3.dta (Stata Press) | active (z-based `or` transform; z/p excluded as rounded) |
| `stata_manual_margins_interaction.yaml` | Stata 18 [R] `margins` manual, Example 8 (p.19): https://www.stata.com/manuals18/rmargins.pdf (`margins sex#group` after `logistic outcome i.sex i.group sex#group age`) | `margex.dta` from https://www.stata-press.com/data/r18/margex.dta (Stata Press) | active (z/p printed rounded in the manual, excluded) |
| `stata_manual_margins_over.yaml` | Stata 18 [R] `margins` manual, Example 9 (p.22): https://www.stata.com/manuals18/rmargins.pdf (`margins, over(sex) at(sex=(0 1))` after `logistic outcome i.sex i.group sex#group age`; manual prints the `post` run — estimates identical without `post`) | same `margex.dta` | active (z/p excluded as rounded; `post` itself unsupported) |
| `stata_manual_cloglog.yaml` | Stata 18 [R] `cloglog` manual, Example 1: https://www.stata.com/manuals18/rcloglog.pdf (`cloglog foreign weight mpg`, auto.dta) | `auto.dta` from https://www.stata-press.com/data/r18/auto.dta (Stata Press) | active (observed-information SEs; z/p printed rounded, excluded) |
| `stata_manual_glm_ldose.yaml` | Stata 18 [R] `glm` manual, ldose grouped-binomial examples (pp.13–14): https://www.stata.com/manuals18/rglm.pdf (`glm r ldose, family(binomial n) link(logit/cloglog)`) | `ldose.dta` from https://www.stata-press.com/data/r18/ldose.dta (Stata Press) | active (OIM = observed-information VCE; z/p excluded as rounded) |
| `stata_manual_mlogit.yaml` | Stata 18 [R] `mlogit` manual, Examples 1–3 (pp.5–8): https://www.stata.com/manuals18/rmlogit.pdf (`mlogit insure nonwhite`, `baseoutcome(2)`, `mlogit, rrr` redisplay) | `sysdsn1.dta` from https://www.stata-press.com/data/r18/sysdsn1.dta (Stata Press) | active (z/p excluded as rounded; weights and postestimation unsupported) |
| `stata_manual_merge_update.yaml` | Stata 18 [D] `merge` manual, Examples 6–8 (pp.21–23): https://www.stata.com/manuals18/dmerge.pdf (`merge m:1 id using overlap2, update` / `update replace` / `update keep(3 4 5)`) | `overlap1.dta` + `overlap2.dta` from https://www.stata-press.com/data/r18/ (Stata Press) | active (extended-missing (.a) cells and tag-change-only _merge codes excluded — pandas cannot represent .a vs .; m:m uses Stata positional matching) |
| `stata_manual_matrix.yaml` | Stata 18 [P] `matrix define` manual, Example 2 (p.5): https://www.stata.com/manuals18/pmatrixdefine.pdf (`matrix C = A+B`, `matrix B = A-B`, `matrix rownames/colnames`, `matrix list`) | `auto.dta` from https://www.stata-press.com/data/r18/auto.dta (Stata Press; loaded only to satisfy the harness — matrices are literals) | active (manual's `*`/`'`/`/` examples unsupported and excluded; duplicated printed values listed once) |
| `stata_manual_regress_interaction.yaml` | Stata 18 [R] `regress` manual, Example 7 (p.14): https://www.stata.com/manuals18/rregress.pdf (`regress ln_wage age c.age#c.age tenure`, N=28,101) | `regsmpl.dta` from https://www.stata-press.com/data/r18/regsmpl.dta (Stata Press) | active (t/p printed rounded, excluded; locks Stata interaction name `c.age#c.age`) |
| `stata_manual_svy_logistic.yaml` | Stata 18 [SVY] `svy` estimation manual, Example 2 (p.109): https://www.stata.com/manuals18/svy.pdf (`svy: logistic highbp height weight age female` on nhanes2d; design pweight=finalwgt/strata/psu re-declared explicitly in the fixture) | `nhanes2d.dta` from https://www.stata-press.com/data/r18/nhanes2d.dta (Stata Press) | active (t/P printed rounded, excluded; single-stage Taylor linearization, design df=31) |
| `stata_manual_margins_at.yaml` | Stata 18 [R] `margins` manual, Example 7 (p.18): https://www.stata.com/manuals18/rmargins.pdf (`margins, at(age=40)` after `logistic outcome i.sex i.group sex#group age`) | `margex.dta` from https://www.stata-press.com/data/r18/margex.dta (Stata Press) | active (fixture also exercises the equivalent numlist-range form `at(age=(40(5)40))` the manual gives for 30–50; z/p excluded as rounded) |
| `njabrm_summarize.yaml` | NJABRM replication package, doi:10.7910/DVN/NJABRM — `codebook.log` is a real Stata log; `. summ *` table gives mean/SD/min/max for 83 variables (332 numbers; Obs excluded). Log: https://dataverse.harvard.edu/api/access/datafile/7458447 | `breaks_paper_replication_data.tab` (file 7458446) from Harvard Dataverse, converted to `.dta` by the harness mirroring `scripts/download_fixtures.py` | active |

Notes:

- UCLA OARC pages moved; the original DAE pages now return a redirect stub, so citations use
  the nearest 2017 Web Archive snapshots (the output tables are unchanged). The `.dta` files
  are still served live by UCLA (`stats.idre.ucla.edu`), and their columns match the archived
  pages (verified 2026-12-16: `binary.dta` = admit/gre/gpa/rank, 400 obs).
- Stata manual PDFs are © StataCorp; only the small numeric results needed for tests are
  recorded here, with citation, per the project's testing needs. Datasets are Stata Press
  sample data, downloaded not redistributed.
- NJABRM data/log are from the authors' public Dataverse replication package (cited above);
  only the extracted summary statistics are stored.
- `status: pending` fixtures run as `xfail(strict=True)`: they document ground truth for
  unimplemented commands and will fail CI loudly the moment the command lands, forcing the
  fixture (and README box) to be updated in the implementing PR.
