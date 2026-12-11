# Reproduction and evidence scope

## Inspect or rebuild the published documents

The `results/` CSVs are byte-for-byte copies of selected saved aggregate tables, without new fits or inference. `PUBLIC_MANIFEST.json` binds the exported files to SHA-256 hashes and records the originating study commit and current source file hashes. `make writing-sample manuscript` renders the papers from those tables. Some intervals in the original hypothesis and factorial tables use different saved resampling counts; the manuscript labels its table and figure sources.

## Run the fixture checks

Run the README quick start in a fresh environment. `make execution-smoke` blocks external networking after setup and exercises recovery, matched fitting, timing and pregame execution using small synthetic fixtures. A passing fixture suite is a software check, not a fresh run of the scientific study.

## Run new scientific analyses

The full `nba-draft` pipeline can acquire permitted NBA source records and create a new analysis run. This can take substantial time and requires source availability:

```sh
make draft DRAFT_OUTPUT=artifacts/execution/new-public-run
```

This target acquires supplementary data, records a new local pre-score freeze, scores main/final/extension/neural stages and builds a report. A newly recorded freeze documents that rerun; it does not independently preregister the historical study. For the historical follow-up, prepare a fresh output and use `python -m nba_study.historical freeze --design-commit HEAD` after acquisition, then score/analyze. Review each module's `--help` for a separate output path and prerequisite inputs. Timing and other follow-ups require the modern ledger/outputs first.

## Original archive versus fresh public history

This is a fresh-history public snapshot. Original private commits are referenced as provenance, but their Git objects and raw caches are not shipped. Maintainer commands such as `verify_clean_draft.py` (default historical revision), `make verify-execution`, and `build_execution_release.py` reproduce/compare an existing historical archive and can require those original Git objects, reference outputs and caches. They are retained for inspectability and fixture imports; they are not promised as one-command exact historical reproduction from this snapshot alone. Use the new-run path above for a fresh experiment.

Historical macOS ARM64 evidence matched 65 result tables. Fresh Ubuntu ARM64 refits matched 61/65 at absolute tolerance 1e-6; four appendix-model tables differed. Saved-model replay met tolerance for the exceptions, which does not establish refit equality. The summarized records in `results/verification/` are excerpts of archived evidence, with original source hashes, rather than a newly repeated full-data run. Current release checks are recorded separately in `RELEASE_CHECKS.md`.

The ongoing injury/starter-continuity and full-slate collectors are experimental source modules. Their local scheduling, models, live state and credentials are not configured by installing this package and they are outside the completed paper cohorts.
