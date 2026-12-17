# Information leakage in NBA win probability forecasts

[![Verification](https://github.com/vanshverma0401-wq/nba-forecast-leakage/actions/workflows/verification.yml/badge.svg)](https://github.com/vanshverma0401-wq/nba-forecast-leakage/actions/workflows/verification.yml)

A model that predicts NBA games can look more accurate than it is when its inputs quietly contain the result it is trying to predict, or results from games that had not been played yet. This study measures how large that false improvement is, and which of the two mistakes causes more of it, by scoring four versions of the same season statistics on the same 6,150 test games.

**Status:** version 1.0.0, December 2026. Working paper, not yet peer reviewed. Start with the [working paper (7 pages)](reports/manuscript/nba-leakage-working-paper.pdf) or the [five-page writing sample](reports/writing-sample/nba-leakage-writing-sample.pdf).

![Apparent log-loss gains from adding the target game, later games, or the full season to season aggregates, for logistic regression and boosted trees](reports/manuscript/figure-1-leakage-effects.png)

*How much better each contaminated recipe looks than the honest pregame recipe, in mean log loss (nats per game) on 6,150 common test games from 2021-22 through 2025-26. Bars are ordinary 95% intervals from the saved factorial contrast table. The dashed line is the honest pregame recipe; all three recipes shown use information that was not available before tipoff.*

## What the study found

- **Full-season statistics flatter the model.** Replacing pregame season aggregates with full-season aggregates lowered logistic regression's apparent log loss by **0.02798 nats per game** (Bonferroni-adjusted interval **[0.02061, 0.03524]**). The gain was positive in each of the five test seasons.
- **Including the target game is the larger mistake.** Adding the target result to the pregame history alone gave a gain of 0.10003. With the number of added games held equal on 5,682 games, the target result gave +0.09866 and one later result gave -0.00010.
- **The direction repeats in an earlier era.** On 5,909 test games from 2009-10 through 2013-14, the full-season gain was **0.02908**, positive in all five seasons.
- **Other effects were small or unstable.** On 3,690 test games, the one specified retrospective training exchange changed log loss by 0.00013, inside the planned 0.01 margin. That result covers this single exchange, not retrospective training in general. Boosting's apparent full-season leakage gain exceeded logistic regression's by 0.00359 nats per game, although the difference varied across seasons. Under the honest pregame recipe, boosting's log loss was 0.00548 higher than logistic regression's.

Log loss is the negative natural logarithm of the probability a forecast gave to the outcome that happened, averaged over games. Lower is better, and a forecast of 50% for every game scores 0.6931. The honest baseline these gains are measured against: strict chronological logistic regression scored 0.6177 mean log loss and 65.8% accuracy on the 6,150 modern test games, against 0.6256 for Elo and 0.6881 for the historical home-win rate. The 5,682-game timing comparison is measured against its own pregame baseline of 0.61940.

## Limits

- The results measure the specified feature recipes, models and NBA seasons. They do not estimate leakage in other published forecasting pipelines.
- There is no betting-market benchmark and no profitability result. No qualifying timestamped moneyline source was verified.
- The intervals hold the fitted models fixed and resample test dates. They leave out refitting and variation across future seasons.
- Historical records were retrieved after the fact. The prospective pilot that locked forecasts before tipoff covers four games, which shows the procedure works and nothing about forecasting skill.
- The paper is a working paper by one author and has not been peer reviewed.

## Run locally

Use Python 3.12 and uv:

```sh
uv sync --locked --no-editable
uv run --locked --no-editable python -m pytest -q
make execution-smoke
```

These tests exercise synthetic fixtures and do not download NBA records or train the full study. Environment/dependency setup may need network access; the smoke test blocks external network use afterward. Private-cache-dependent integration cases are skipped without those caches.

Rebuild the included PDFs from their editable Markdown sources (prose and tables) and the published aggregate CSV (figure):

```sh
make writing-sample manuscript
```

## Paper and results

Research code, aggregate results and a working paper (December 2026); not yet peer reviewed. Work on pregame context such as player availability continues outside this release; see the [roadmap](ROADMAP.md).

- [Working paper PDF](reports/manuscript/nba-leakage-working-paper.pdf) and [editable source](reports/manuscript/nba-leakage-manuscript.md).
- [Five-page writing sample](reports/writing-sample/nba-leakage-writing-sample.pdf).
- [Primary planned results](results/modern/hypotheses.csv), [timing comparison](results/timing/mistake-size-common-games.csv), and [earlier-era replication](results/historical/replication_hypotheses.csv).
- [Where each reported number comes from](docs/CLAIMS.md).
- [Reproduction and evidence scope](docs/REPRODUCIBILITY.md), [data availability](docs/DATA_AVAILABILITY.md), [follow-up methods](docs/follow-up-methods.md), and [release provenance](PUBLIC_MANIFEST.json).
- [Release notes](RELEASE_NOTES.md) and [current release checks](RELEASE_CHECKS.md).

## Reading the comparison

Strict histories use strictly earlier NBA dates. The four season-aggregate recipes include earlier results only, earlier plus the target, earlier plus later results excluding the target, or the full season. Within a fold/model family each recipe has its own fit on matching train/test IDs and selected settings. Positive paired loss reductions mean that unavailable information makes performance look better. The primary bootstrap holds predictions fixed and resamples dates within observed seasons; it omits full fitting and future-season uncertainty.

## Credit and licence

The study was developed collaboratively with AI assistance; concrete roles are described in [contributions](docs/CONTRIBUTIONS.md). To cite it, use [CITATION.cff](CITATION.cff). For fresh scientific runs, see the reproduction notes. Raw responses, game-level datasets, fitted-model binaries, credentials and private planning records are excluded. The MIT license covers original code/documentation; NBA records and third-party dependencies retain their own terms. The fonts embedded in the PDFs are covered by [third-party notices](THIRD_PARTY_NOTICES.md).
