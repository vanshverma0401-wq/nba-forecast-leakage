# Information leakage in NBA win probability forecasts

Vansh Verma

Working paper, December 2026

Not yet peer reviewed.

## Abstract

I use 14,439 NBA games to measure how two forms of information leakage change apparent forecast performance. On the same 6,150 chronological test games, replacing logistic regression's pregame season aggregates with full-season aggregates reduced mean log loss by 0.0280 nats per game (adjusted interval 0.0206 to 0.0352). Adding later games while excluding the target game accounted for 0.0094 of that difference. Including the target game after later games were already in the aggregate accounted for the remaining 0.0185. Adding the target game without later games produced an even larger apparent gain, especially early in the season when one result carries more weight. I also examine the effect of changing which seasons supply training rows and how the leakage effects differ between logistic regression and boosted trees. The strongest result is the comparison of feature definitions on common test games.

## 1. Research question

A forecast can appear accurate when its features include information that arrived after the prediction. In basketball, a common example is using a team's final season record to predict a game played during that season. This mixes two sources of unavailable information. The record includes the game being predicted, and it includes other games played later. I ask how much each source changes apparent forecast quality on a common set of NBA games.

Horvat et al. examined how validation choices change basketball prediction scores. Yuan et al. studied contamination from postseason information in NCAA forecasts. Bergmeir et al. showed that ordinary cross-validation can be valid for pure autoregressions under assumptions about prediction errors. Those assumptions do not establish that a shuffled split is valid for the feature pipeline studied here. My contribution is to vary the two sources of unavailable information separately on identical NBA games, report paired loss differences, and make the information cutoff executable as a test.

## 2. Data and feature construction

The study covers the 2014–15 through 2025–26 regular seasons. I join both teams' records by the NBA game identifier and define a single outcome for the designated home team. The dataset includes 1,059 games in 2019–20 and 1,080 in 2020–21, with 1,230 in each of the other ten seasons. When both records for a neutral-site game listed the teams as away, the official box score supplied the home designation. The designated home team determines the outcome label. Known neutral venues omit the Elo home adjustment.

Pregame strength features compare the teams' Elo ratings, recent win rates, season win rates, and mean scoring margins. Rest and schedule workload enter on each side. Elo is a rating updated after each completed game. The season aggregates use a two-game prior corresponding to a win rate of one half and a mean margin of zero. Historical outcome features use strictly earlier NBA dates. Tests change the target or a later result and check that the strict features for the earlier prediction stay fixed while the intended contaminated features change.

<!-- pagebreak -->

## 3. Evaluation design

For each of five test seasons beginning in 2021–22, I fit on earlier seasons and score every game in the target season. Model settings are chosen by log loss on the newest season allowed inside each training pool. Imputation and scaling are fitted within the training pipeline. Fitted coefficients or trees stay fixed within each test season. Pregame team history can update after games conclude. The last fold, 2025–26, was scored separately after the earlier folds. It contributes once to the pooled chronological result.

The controlled experiment uses L2 logistic regression and histogram gradient boosting. Logistic regression models the log odds as a weighted sum of the inputs. Boosting combines shallow decision trees to fit nonlinear patterns. Within each fold and model, I hold the training games, test games, chosen settings, and other features fixed. I refit each recipe using the corresponding versions of the same two season aggregates.

| Aggregate inputs | Earlier games | Target game | Later games |
| --- | --- | --- | --- |
| Pregame | Yes | No | No |
| Target game added | Yes | Yes | No |
| Later games added | Yes | No | Yes |
| Full season | Yes | Yes | Yes |

Two further comparisons examine training procedures. The original random holdout uses 20% of games, stratified by season. Its deliberate contamination variant adds full-season aggregates to the strict inputs. The chronological factorial experiment above replaces the two aggregates instead. The matched training audit keeps each target season out of both training sets and exchanges some preceding-season rows for following-season rows while holding training size fixed.

Log loss measures the negative log of the probability assigned to the observed outcome. For the planned contrasts, positive values denote a reduction in apparent loss or a greater reduction for boosted trees. I resample the paired losses in circular 14-day blocks within each fixed test season. The ordinary intervals show effect sizes. The adjusted intervals use a Bonferroni correction for the three planned decisions, giving 98.33% intervals. The intervals describe variation over test dates conditional on the fitted models and observed seasons. They omit refit variation and variation across possible future seasons.

| Tested claim | Test games | Estimate | Ordinary 95% interval | Adjusted interval | Planned rule |
| --- | --- | --- | --- | --- | --- |
| H1. Full-season feature gain for logistic regression | 6,150 | +0.02798 | [+0.02183, +0.03384] | [+0.02061, +0.03524] | Met |
| H2. Gain from the specified training exchange | 3,690 | +0.00013 | [−0.00027, +0.00051] | [−0.00036, +0.00059] | Met at 0.01 margin |
| H3. Boosted minus logistic feature gain | 6,150 | +0.00359 | [+0.00089, +0.00636] | [+0.00028, +0.00701] | Met |

Table 1. Planned comparisons in nats per game. For H2 the upper adjusted limit is compared with a practical tolerance of 0.01. H3 measures a difference in gains and warrants a weaker interpretation than H1.

<!-- pagebreak -->

## 4. What the contaminated features change

The full-season gain for logistic regression was positive in each of the five test seasons. The pooled gain of 0.0280 splits into 0.0094 when later results are first added and 0.0185 when the target result is then added to that aggregate. For this ordering, the target result accounts for about two-thirds of the full-season gain. A different order produces a different decomposition because the two sources interact.

![Figure 1. Paired log-loss reductions against the pregame recipe. Points show estimates and bars show ordinary 95% intervals.](figure-1-leakage-effects.png)

| Logistic log-loss reduction | Early | Middle | Late |
| --- | --- | --- | --- |
| Add the target game without later games | 0.2078 | 0.0715 | 0.0238 |
| Add later games without the target game | 0.0137 | 0.0103 | 0.0045 |
| Use the full season | 0.0236 | 0.0320 | 0.0283 |

Table 2. Game-weighted differences over five test seasons, grouped by thirds of the season's distinct game dates. Same-date games stay together.

After a team has played g earlier games, the target game receives weight 1/(g + 3) in the target-game recipe because the denominator includes the target itself and the two prior games. In a full 82-game season it receives weight 1/84. The much steeper decline for target-game inclusion than for later information is consistent with dilution. Early-season team strength is also harder to estimate, and the recipes change the number and timing of available games. A subsequent equal-count follow-up used 5,682 eligible games: target inclusion reduced logistic loss by 0.09866, while adding one selected later result reduced it by -0.00010. Both additions contribute one observation per team. These are post-result follow-up estimates on a restricted cohort. The target-game recipe illustrates computing a running aggregate before shifting it back one game.

Boosted trees gained 0.0036 more than logistic regression in the full-season comparison, and the planned within-season interval narrowly excluded zero. Boosting still had higher pooled loss in every recipe. Its deficit shrank as the inputs became more informative. In a follow-up check treating the five season effects as observations, the ordinary 95% t interval was −0.0003 to +0.0075. The full-season logistic effect had an adjusted season-level interval of +0.0220 to +0.0339 in the same check. The seasonal estimates come from overlapping training histories, and five seasons provide limited evidence about model-family differences.

<!-- pagebreak -->

## 5. Training procedure and probability checks

The matched retrospective exchange changed logistic log loss by +0.00013 on average, with season estimates from −0.0001 to +0.0007. The achieved exchange was about 13.0%, 12.9%, and 11.4% of the training rows for the three target seasons. The cap meant that the whole eligible preceding and following seasons were used in two cases, so repeating seeds produced the same exchange. The 0.01 tolerance was fixed ahead of the results and is larger than several model differences in this study. This audit bounds the gain for one exchange. Later-season training histories can still reflect target-season results, so this is a combined date/history intervention. It does not isolate every feedback path.

A follow-up comparison after the planned analysis used the 1,230 recent games scored by both the strict random holdout and rolling fit. On those same games, the random fit's loss was 0.61231 and the forward fit's was 0.61271. The difference, forward minus random, was +0.00040 (paired 95% interval −0.00097 to +0.00174). Pairing removes test composition as a reason for that difference. The procedures still change several aspects of training, including which rows and how many rows they use. The result is an observed comparison of these procedures.

| Strict chronological model | Mean log loss | Brier score | Accuracy | Mean home-win forecast |
| --- | --- | --- | --- | --- |
| Historical home-rate baseline | 0.6881 | 0.2475 | 55.3% | 57.0% |
| Elo | 0.6256 | 0.2180 | 65.2% | 58.2% |
| Logistic regression | 0.6177 | 0.2145 | 65.8% | 56.7% |
| Boosted trees | 0.6232 | 0.2167 | 65.6% | 56.8% |

Table 3. Strict forecasts pooled across five chronological test seasons. The observed home-win rate was 55.3%. Brier score is the mean squared probability error. In the last fold, logistic regression reached log loss 0.5968 and accuracy 69.1%.

All four pooled forecasts placed more probability on home wins than their observed frequency. The gap was roughly 2.9 percentage points for Elo and 1.4 to 1.5 for the fitted classifiers. This suggests checking calibration on later seasons and revisiting the fixed Elo home adjustment. Several features change across seasons, so the discrepancy alone does not identify a single cause.

Two secondary comparisons show how the cutoff matters in practice. Rest and workload features reduced logistic loss by 0.0025 on paired chronological games (ordinary 95% interval for the reduction 0.0012 to 0.0039). On 6,071 common games, using observed participants from the previous game gave log loss 0.6166. Using actual same-game participants gave 0.6107. The latter is a deliberate timing violation. Prior participation is an imperfect proxy for who was expected to play.

| Gain in log loss | 2021–22 | 2022–23 | 2023–24 | 2024–25 | 2025–26 |
| --- | --- | --- | --- | --- | --- |
| H1. Full-season gain for logistic regression | +0.0259 | +0.0277 | +0.0339 | +0.0260 | +0.0265 |
| H3. Boosted minus logistic gain | +0.0009 | −0.0004 | +0.0063 | +0.0049 | +0.0062 |

Table 4. Season estimates show that the full-season feature gain repeated more consistently than the difference between model families.

<!-- pagebreak -->

## 6. Uncertainty and limits

The original simulation used one 84-day season and a constant predictor. Its nominal 95% block intervals covered the target only 87.5% of the time. That setting has six 14-day blocks and measures average accuracy. The NBA study pools paired loss differences over five seasons.

A follow-up simulation after the planned analysis used five synthetic seasons, 168 days per season, and seven games per day. Across 600 simulated datasets, the same 14-day method covered 94.5% for independent accuracy outcomes, 90.7% for accuracy outcomes with strong weekly shocks, and 93.2% to 94.7% for paired log-loss differences under the two simulated dependence settings. For estimates in the low-to-mid 90s, Monte Carlo standard errors are about one percentage point. These results assess a single synthetic contrast at a time and help explain the sensitivity to sample size and the choice of estimand. The size and consistency of the full-season effect support the main conclusion. Small effects, particularly the gap between model families, deserve greater caution.

The comparisons concern particular NBA seasons, feature definitions, and fitted models. They do not estimate how much published accuracy is attributable to leakage. Replacing earlier games with later games changes the stability of team-strength estimates as well as the information cutoff. An earlier-era follow-up found a full-season logistic gain of 0.02908 on 5,909 test games (adjusted interval 0.02203 to 0.03555), positive in all five seasons. Its model-family difference remained inconclusive. Both this replication and the equal-count comparison were designed after the modern results and do not replace the original hypothesis decisions.

## 7. Reproducibility and contribution

The analysis decisions, code hashes, and test IDs were recorded before scoring the held-out predictions. A clean checkout rerun from the cached source responses reproduced the features, predictions, and main result tables. Supplementary model families, travel, and schedule scenarios are maintained with the project materials. Code and aggregate results are available in the [public repository](https://github.com/vanshverma0401-wq/nba-forecast-leakage).

This study was developed collaboratively with AI assistance. I chose to pursue the question, set project goals, requested methodological and execution checks, and directed revisions. ChatGPT contributed to planning, code and tests, data-source investigation, and manuscript drafting and revision. Claude provided an additional AI-assisted review and suggested follow-up checks.

## References

Horvat, T., Havaš, L., and Srpak, D. (2020). The impact of selecting a validation method in machine learning on predicting basketball game outcomes. [Symmetry 12(3), 431](https://www.mdpi.com/2073-8994/12/3/431).

Yuan, L. H., et al. (2015). A mixture-of-modelers approach to forecasting NCAA tournament outcomes. [Journal of Quantitative Analysis in Sports 11(1), 13–27](https://www.lukebornn.com/papers/yuan_jqas_2014.pdf).

Bergmeir, C., Hyndman, R. J., and Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. [Computational Statistics & Data Analysis 120, 70–83](https://robjhyndman.com/publications/cv-time-series/).

Kapoor, S., and Narayanan, A. (2022). Leakage and the reproducibility crisis in ML-based science. [arXiv:2207.07048](https://arxiv.org/abs/2207.07048).

NBA Stats. [LeagueGameLog schema](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamelog.md), [2019–20 season restart](https://www.nba.com/news/nba-nbpa-agree-season-restart), and [example neutral-site box score](https://www.nba.com/game/0022500147/box-score).
