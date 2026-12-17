# Reproduction and evidence scope

## Inspect or rebuild the published documents

The `results/` CSVs are byte-for-byte copies of selected saved aggregate tables, without new fits or inference. `PUBLIC_MANIFEST.json` binds the exported files to SHA-256 hashes and records the originating study commit and current source file hashes. `make writing-sample manuscript` renders the papers: prose and tables come from the editable Markdown sources in `reports/`, and the figure is drawn from `results/modern/factorial_by_season.csv`. Some intervals in the original hypothesis and factorial tables use different saved resampling counts; the manuscript labels its table and figure sources.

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

Historical macOS ARM64 evidence matched 65 result tables. Fresh Ubuntu ARM64 refits matched 61/65 at absolute tolerance 1e-6; four appendix-model tables differed. A saved-model comparison recorded at the time met tolerance for the exceptions, which does not establish refit equality; that comparison's record is not among the public files, so it is reported here as previously recorded and cannot be checked from this repository. The summarized records in `results/verification/` are excerpts of archived evidence, with original source hashes, rather than a newly repeated full-data run. `archived-evidence-summary.json` covers the macOS run, the Ubuntu refit and the replay of the original prospective pilot. These platform comparisons were recorded before version 0.1.0 and were not repeated for version 1.0.0. Current release checks are recorded separately in `RELEASE_CHECKS.md`, with the commands and their output for the Linux x86_64 check in `docs/receipts/v1.0.0-linux-x86_64.md`.

Version 1.0.0 contains the code behind the completed paper cohorts only. The experimental injury, lineup and full-slate collection modules that shipped in 0.1.0 were outside those cohorts and are not part of this release. That work continues separately.
