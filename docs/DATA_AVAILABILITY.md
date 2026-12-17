# Data availability

The modern study uses official NBA regular-season records for 2014-15 through 2025-26; the separate earlier-era cohort covers 2004-05 through 2013-14. The acquisition code records endpoint, retrieval time and content hashes and validates paired team records, game counts, designated-home status and documented source exceptions.

This repository distributes original code, manuscript text and aggregate analytical tables. It does not redistribute downloaded NBA responses, prepared game-level datasets, fitted-model binaries, private correspondence or local source caches. No rights to NBA data are granted by this project's MIT license. Users must obtain records through the source under its applicable terms. Endpoint availability and historical revisions may change independently of this release.

The four-game pilot is summarized as an operational check; its original raw feeds and game-level artifacts remain in the local evidence archive. The public summary, `results/verification/archived-evidence-summary.json`, contains the SHA-256 hash of the archived pilot replay record (`original_prospective_replay.archived_record_sha256`), without private filesystem paths. It does not list hashes of the individual raw feeds or game-level files.
