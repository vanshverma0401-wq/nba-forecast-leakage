# Where each reported number comes from

This index lists the headline numbers of the README and of the working paper's abstract with the published table rows they are read from. A single value comes from one row; a range, an interval or a seasonal statement comes from the several rows or columns named. All values are mean log loss in nats per game unless marked otherwise. The tables are byte-for-byte copies of saved aggregate results; see [reproduction and evidence scope](REPRODUCIBILITY.md).

| Claim | Value | File under `results/` | Row | Column |
| --- | --- | --- | --- | --- |
| Full-season gain for logistic regression (H1), 6,150 games | 0.02798 | `modern/hypotheses.csv` | `hypothesis` = H1 | `estimate` |
| Bonferroni-adjusted interval for H1 | [0.02061, 0.03524] | `modern/hypotheses.csv` | H1 | `lower_adjusted`, `upper_adjusted` |
| H1 gain is positive in each of the five test seasons | 0.0259 to 0.0339 | `modern/factorial_by_season.csv` | `season_id` = 22021 to 22025, `phase` = all, `model` = logistic, `metric` = log_loss, `contrast` = joint | `estimate` |
| Gain from adding the target game to the pregame history | 0.10003 | `modern/factorial_by_season.csv` | `season_id` = all, `phase` = all, logistic, log_loss, `contrast` = current_without_later | `estimate` |
| Later results added without the target game | 0.00943 | `modern/factorial_by_season.csv` | `season_id` = all, `phase` = all, logistic, log_loss, `contrast` = later_without_current | `estimate` |
| Target game added once later results were present | 0.01855 | `modern/factorial_by_season.csv` | `season_id` = all, `phase` = all, logistic, log_loss, `contrast` = current_with_later | `estimate` |
| Target result with the number of added games held equal, 5,682 games | +0.09866 | `timing/mistake-size-common-games.csv` | `model` = logistic, `neutral_prior_games` = 2, `recipe` = target | `gain_vs_same_prior_pregame_nats_per_game` |
| One later result, same 5,682 games | -0.00010 | `timing/mistake-size-common-games.csv` | logistic, `neutral_prior_games` = 2, `recipe` = later_1 | `gain_vs_same_prior_pregame_nats_per_game` |
| Earlier-era full-season gain, 5,909 games from 2009-10 through 2013-14 | 0.02908 | `historical/replication_hypotheses.csv` | H1 | `estimate` |
| Earlier-era gain is positive in all five seasons | 0.0259 to 0.0341 | `historical/hypothesis_sensitivity.csv` | H1, `season_id` = 22009 to 22013 | `estimate` |
| Specified retrospective training exchange (H2), 3,690 games | 0.00013, margin 0.01 | `modern/hypotheses.csv` | H2 | `estimate`, `threshold`, `n_games` |
| Boosting's full-season gain minus logistic regression's (H3) | 0.00359 | `modern/hypotheses.csv` | H3 | `estimate` |
| Boosting's log loss minus logistic regression's under the honest pregame recipe | 0.00548 | `modern/factorial_ranking.csv` | `season_id` = all, `phase` = all, `recipe` = strict | `estimate` (logistic minus boosted, so -0.00548) |
| Honest pregame logistic regression on the 6,150 modern test games: log loss and accuracy | 0.6177, 65.8% | `modern/scores.csv` | `experiment` = protocol, `protocol` = P4, `recipe` = strict, `model` = logistic | `log_loss`, `accuracy` |
| Pregame baseline of the 5,682-game timing comparison (a different cohort and fit from the row above) | 0.61940 | `timing/mistake-size-common-games.csv` | logistic, `neutral_prior_games` = 2, `recipe` = strict | `log_loss_nats_per_game` |
| Elo on the 6,150 modern test games | 0.6256 | `modern/scores.csv` | protocol, P4, strict, `model` = elo | `log_loss` |
| Historical home-win rate on the 6,150 modern test games | 0.6881 | `modern/scores.csv` | protocol, P4, strict, `model` = home_rate | `log_loss` |

The two decomposition rows (0.00943 and 0.01855) sum to the H1 gain of 0.02798. What these rows do not cover: the H2 row concerns one specified exchange on three target seasons and says nothing about retrospective training in general, and the H3 difference was not stable across seasons (see section 4 of the working paper).
