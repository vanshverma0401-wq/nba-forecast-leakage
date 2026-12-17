# Release notes

## 1.0.0 (December 2026)

The first complete public version of the study: the modern comparison, the earlier-era replication, the timing follow-ups, the working paper and the checks needed to inspect them.

### What is in it

- The working paper (7 pages) and a five-page writing sample, with editable sources.
- Aggregate result tables for the planned hypotheses, the factorial comparison, the timing follow-up and the earlier-era replication.
- The analysis code behind the paper's completed cohorts, 178 fixture tests and an offline smoke check that blocks network access.
- Provenance: `PUBLIC_MANIFEST.json` lists a SHA-256 hash for every other file and records the hashes of the five core scientific modules and the analysis plan. `scripts/verify_public_manifest.py` checks them, and the automatic checks run it on every push.
- An index of [where each reported number comes from](docs/CLAIMS.md).

### Changes since 0.1.0

- README rewritten to open with the question, the main figure, the findings and the limits.
- Added `ROADMAP.md` and this file. `CITATION.cff` now carries version 1.0.0 and a preferred citation for the working paper.
- Both PDFs re-rendered with every font embedded. The footer used a font that was referenced but not embedded; the change is three lines in `src/nba_study/report.py`. The figure is unchanged in both PDFs. The writing sample's text is unchanged; the working paper's text changed in one sentence, the definition of log loss described below.
- `RELEASE_CHECKS.md` gains a Linux x86_64 check of this version, with a receipt in `docs/receipts/`.
- **Removed the experimental collection code.** 0.1.0 shipped unfinished modules for collecting injury reports, lineups and a daily full-slate baseline, with their scheduling and transfer checks. They were outside the paper's completed cohorts, so 1.0.0 leaves them out: eleven modules under `src/nba_study/` (`availability_minutes`, `daily_baseline`, `injury_reports`, `lineup_capture`, `lineup_comparison`, `lineup_daily`, `lineup_reconciliation`, `lineup_study`, `lineup_window`, `starter_continuity`, `studio_collector`), three scripts (`verify_studio_transfer.py`, `compare_pregame_availability.py`, `compare_weighted_availability.py`) and their tests, including three early-slate cases in `tests/test_pregame_live_hardening.py`. Also removed: `cup_closeout.py` and its test, a separate single-game demonstration outside the paper's four-game pilot. No result in the paper used any of them, and no remaining module imports them. The original prospective pilot and its replay code are kept.
- README: the sentence on the model comparison now says what 0.00359 measures (the difference between the two models' leakage gains), gives the scope of the training-exchange result, and defines log loss. The working paper's definition of log loss now says "negative natural logarithm"; no number in the paper changed.
- Added `THIRD_PARTY_NOTICES.md` for the fonts embedded in the PDFs, and the citation now points at the tagged release.

### What did not change

No scientific result changed. The five core scientific modules, `ANALYSIS_PLAN.md`, `uv.lock`, `pyproject.toml` and every file under `results/` are byte-identical to 0.1.0. Every module the paper's results depend on is still present. The Python package metadata therefore still reads 0.1.0: the dependency lock is part of the recorded pre-score state and was left untouched. The release version is the Git tag and `CITATION.cff`.

### Known limits

See the Limits section of the README and section 7 of the working paper. In short: specified recipes and seasons only, no market benchmark, intervals that hold fitted models fixed, a four-game prospective pilot, and no peer review yet.

## 0.1.0 (11 December 2026)

Initial public research snapshot.
