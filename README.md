# Information leakage in NBA win probability forecasts

How much can unavailable outcomes improve apparent NBA win forecasts? Four season-aggregate recipes on 6,150 common chronological test games showed a full-season logistic log-loss gain of **0.02798 nats/game** (adjusted interval **[0.02061, 0.03524]**); the [working paper](reports/manuscript/nba-leakage-working-paper.pdf) reports the comparison and earlier-era follow-up.

## Run locally

Use Python 3.12 and uv:

```sh
uv sync --locked --no-editable
uv run --locked --no-editable python -m pytest -q
make execution-smoke
```

These tests exercise synthetic fixtures and do not download NBA records or train the full study. Environment/dependency setup may need network access; the smoke test blocks external network use afterward. Private-cache-dependent integration cases are skipped without those caches.

Rebuild the included PDFs from the published aggregate tables:

```sh
make writing-sample manuscript
```

## Paper and results

Research code, aggregate results and a working paper (December 2026); not yet peer reviewed. An injury and lineup extension is in progress separately.

- [Working paper PDF](reports/manuscript/nba-leakage-working-paper.pdf) and [editable source](reports/manuscript/nba-leakage-manuscript.md).
- [Five-page writing sample](reports/writing-sample/nba-leakage-writing-sample.pdf).
- [Primary planned results](results/modern/hypotheses.csv), [timing comparison](results/timing/mistake-size-common-games.csv), and [earlier-era replication](results/historical/replication_hypotheses.csv).
- [Reproduction and evidence scope](docs/REPRODUCIBILITY.md), [data availability](docs/DATA_AVAILABILITY.md), [follow-up methods](docs/follow-up-methods.md), and [release provenance](PUBLIC_MANIFEST.json).

An earlier-era follow-up found **0.02908** on 5,909 test games. These quantify specified feature violations; they do not measure leakage in other published pipelines or establish betting profitability.

## Reading the comparison

Strict histories use strictly earlier NBA dates. The four season-aggregate recipes include earlier results only, earlier plus the target, earlier plus later results excluding the target, or the full season. Within a fold/model family each recipe has its own fit on matching train/test IDs and selected settings. Positive paired loss reductions mean that unavailable information makes performance look better. The primary bootstrap holds predictions fixed and resamples dates within observed seasons; it omits full fitting and future-season uncertainty.

The study was developed collaboratively with AI assistance; concrete roles are described in [contributions](docs/CONTRIBUTIONS.md). For fresh scientific runs, see the reproduction notes. Raw responses, game-level datasets, fitted-model binaries, credentials and private planning records are excluded. The MIT license covers original code/documentation; NBA records and third-party dependencies retain their own terms.
