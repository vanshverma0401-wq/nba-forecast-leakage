# Current release checks

## Version 1.0.0

December 16, 2026, Ubuntu 24.04 x86_64, Python 3.12.3, fresh locked environment in a clean copy of the release files. Run by Claude (AI assistant).

- Full fixture suite: **175 passed, 3 skipped, 49 subtests passed**. The skips need the original private source caches. The count is lower than 0.1.0's because the experimental collection code, a separate single-game demonstration and their 93 tests are not part of this version (see the release notes).
- Offline execution smoke: **101 passed, 3 skipped, 3 subtests passed**; the check fails on any external network attempt after setup and none occurred.
- Both PDFs re-rendered with matplotlib's stock settings (`make writing-sample manuscript`). The renderers take the prose and tables from the editable Markdown sources in `reports/` and draw the figure from the shipped aggregate CSV (`results/modern/factorial_by_season.csv`). Every font is now embedded (`pdffonts` lists DejaVu Sans regular, bold and oblique only). The extracted words of the writing sample match the December 11 version. The working paper differs from it in one sentence, the definition of log loss in section 3, and in no number. The regenerated figure is pixel-identical to the shipped one in both papers. The commands and results for both PDFs are in the Linux receipt.
- The five core scientific modules, `ANALYSIS_PLAN.md`, `uv.lock`, `pyproject.toml` and all files under `results/` are byte-identical to 0.1.0. No new scientific fits or inference.
- `PUBLIC_MANIFEST.json` regenerated; `scripts/verify_public_manifest.py` reports that every listed hash matches and that the listed files and the files tracked by Git are the same set.
- This Linux x86_64 run is in addition to the repository's automatic checks. It is a software check, not a repeated full-data run. The commands and their output are in `docs/receipts/v1.0.0-linux-x86_64.md`.

## Version 0.1.0

December 11, 2026, macOS ARM64, Python 3.12.16, fresh locked environment in the exported snapshot.

- Full fixture suite: **268 passed, 3 skipped, 49 subtests passed**. Skips require original private source caches; they are not new full-data verification.
- Offline execution smoke: **104 passed, 3 skipped, 3 subtests passed**; zero external network attempts after setup.
- Both PDF render commands completed from the Markdown sources and the shipped aggregate tables. The final 7-page full paper and 5-page sample were rendered and visually inspected locally; H2 wording and repository links were checked separately.
- Primary numerical claims independently traced to saved CSV/JSON evidence; H2's combined training-date/history intervention and probability clipping clarified. No new scientific fits or inference.
- The five core scientific modules, original analysis plan and dependency lock match the recorded pre-score hashes. Current operational extensions are present but outside completed manuscript cohorts.
- Raw responses, prepared game-level records, fitted-model binaries, local environments, credentials and private planning records are excluded. All local Markdown targets resolve; selected text/PDF scans found no private-key/token patterns or personal absolute paths.
- Pandas emitted deprecation warnings for the locked float-precision argument; the fixture checks passed. Those warnings are not scientific-output changes.

Historical full-study reproduction evidence is summarized separately in `results/verification/`. This fresh release check does not claim a repeated full-data run or exact native refit equality across platforms. Working paper, December 2026. Not yet peer reviewed.
