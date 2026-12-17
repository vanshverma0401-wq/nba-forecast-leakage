# Information leakage in NBA win probability forecasts

Vansh Verma

Working paper, December 2026

Not yet peer reviewed.

## Abstract

Season aggregates can make a forecast appear accurate when they contain the outcome being predicted or results from later games. I evaluate these two information violations separately on identical NBA test games. The main dataset contains 14,439 regular-season games from 2014-15 through 2025-26, with five expanding chronological test seasons containing 6,150 games. For logistic regression, replacing pregame season aggregates with full-season aggregates reduced apparent mean log loss by 0.02798 nats per game (Bonferroni-adjusted interval 0.02061 to 0.03524). Adding later results while excluding the target accounted for 0.00943 of this gain; adding the target to that aggregate accounted for 0.01855. A follow-up holding the number of added observations equal found a much larger gain from including the target than from including one later result. An earlier-era replication found a full-season gain of 0.02908 on 5,909 test games, positive in each of five seasons. Comparisons of retrospective fitting and differences between model families produced smaller or less stable effects. Executable timing checks, archived outputs, and a four-game prospective operations pilot support inspection of the pipeline. These findings quantify contamination in the specified feature recipes; they do not estimate leakage across published basketball forecasting research or establish betting profitability.

## 1. Introduction

An NBA win forecast should depend on information available before the game. A team's final season record violates that requirement when used to predict an earlier game: it contains both the target result and results from games that had not yet occurred. Those two violations can change apparent model performance for different reasons. Direct target inclusion feeds part of the answer into an input. Later results also provide additional information about team strength, while changing the weight assigned to individual observations.

Prior basketball work has examined validation methods and contaminated historical covariates. Horvat, Havaš and Srpak (2020) compared validation procedures for basketball classifiers. Yuan et al. (2015) discussed decontamination of NCAA forecasting inputs. Kapoor and Narayanan (2022) described leakage as a broader reproducibility problem in machine-learning-based science. A temporal setting alone does not make every shuffled procedure invalid: Bergmeir, Hyndman and Koo (2018) establish conditions under which cross-validation can be used for purely autoregressive prediction. Those conditions do not certify the feature and fitting pipeline evaluated here.

The present contribution is a controlled comparison of complete feature recipes on common NBA test games. I separate target-result inclusion from later-result inclusion, retain paired losses, and inspect how the apparent gains vary by season and model family. Follow-ups assess equal-count timing errors, an earlier period, and a specific path by which later training rows can carry held-out outcomes. The strongest evidence concerns the season-aggregate experiment.

## 2. Data and prediction boundary

The modern ledger contains 14,439 completed regular-season games from 2014-15 through 2025-26. It includes 1,059 games in 2019-20, 1,080 in 2020-21, and 1,230 in each of the other ten seasons. Official NBA team records are paired by game identifier and checked for consistent dates, opponents, scores and outcome labels. One paired game becomes one observation. The target is whether the designated home team wins. A neutral-site designation is handled separately from the designated-home label.

Strict outcome-derived features use completed games from strictly earlier NBA calendar dates. Same-date outcomes are excluded. The inputs compare team Elo ratings, recent win rates, season win rates and mean scoring margins, together with rest, back-to-back status and recent schedule workload. Known neutral games omit Elo's ordinary home adjustment. Missing histories are represented explicitly and preprocessing is fitted within the permitted training data.

Season aggregates use a two-game neutral prior: one win, one loss and zero total scoring margin. If an included history has n games, w wins and total margin m, its win rate is (w + 1)/(n + 2) and its mean margin is m/(n + 2). The same declared prior is used across the main recipes. This is a modeling convention rather than two observed games.

Historical data were retrieved retrospectively. Their provenance and hashes support reconstruction of the saved records, rather than proof that every historical source field existed in the same form before tipoff. The separate prospective pilot addresses actual issue-time recording on a small operational example.

## 3. Experimental design

The main feature experiment uses five expanding chronological test seasons, 2021-22 through 2025-26. Earlier seasons supply the outer training pool. The newest permitted training season is used for validation, with candidate models fitted on the older training seasons. After settings are selected, the complete pipeline refits on the permitted outer training pool. The classifier remains fixed throughout its test season; team histories may update after earlier games finish. The final 2025-26 chronological fold was scored separately after a local configuration freeze and is counted once in the pooled result.

The two fitted model families are L2-regularized logistic regression and histogram gradient boosting. Within a fold and model family, all recipes use the same training game IDs, test game IDs, selected settings and non-aggregate features. Each recipe has its own fit and training-fitted preprocessing. The diagnostic therefore compares complete feature recipes rather than changing the inputs of one already-fitted classifier.

| Recipe | Earlier results | Target result | Later results |
| --- | --- | --- | --- |
| Pregame, 00 | Included | Excluded | Excluded |
| Target included, 10 | Included | Included | Excluded |
| Later included, 01 | Included | Excluded | Included |
| Full season, 11 | Included | Included | Included |

Let L00, L10, L01 and L11 denote mean log loss under these recipes. The full-season gain is L00 - L11. One decomposition adds later results first, L00 - L01, and then the target, L01 - L11. The reversed ordering need not assign the same contribution to either component because the information sets interact. Positive gains mean lower apparent loss under a contaminated recipe.

Log loss is the negative natural logarithm of the probability assigned to the observed outcome, averaged over games, with probabilities clipped to [1e-6, 1 - 1e-6] only for that calculation. Brier score uses the original probabilities, and accuracy provides a secondary view. Loss differences are formed within the same game. The primary uncertainty procedure resamples paired circular 14-day calendar blocks within each fixed observed test season, retaining the games on sampled dates. Models are not refitted in these draws. Ordinary intervals are 95%; the original three planned decisions use 98.33% Bonferroni-adjusted intervals. These describe evaluation-date variation conditional on fitted models and observed seasons, excluding full refit uncertainty and variation across possible future seasons. The original H2 interval also conditions on the selected training draws.

The original H1 tests logistic regression's full-season gain. H2 bounds the gain from a particular retrospective training exchange by 0.01 nats per game. H3 compares the full-season gains for boosted trees and logistic regression. The local analysis record and source hashes preserve the declared design; they are not an independently timestamped preregistration. Follow-ups designed after the modern results are identified separately below.

## 4. Original planned results

| Tested claim | Test games | Estimate | Ordinary 95% interval | Adjusted interval | Planned rule |
| --- | --- | --- | --- | --- | --- |
| H1. Logistic full-season gain | 6,150 | +0.02798 | [+0.02183, +0.03384] | [+0.02061, +0.03524] | Met |
| H2. Specified training-exchange gain | 3,690 | +0.00013 | [-0.00027, +0.00051] | [-0.00036, +0.00059] | Met at 0.01 margin |
| H3. Boosted minus logistic gain | 6,150 | +0.00359 | [+0.00089, +0.00636] | [+0.00028, +0.00701] | Met |

Table 1. Original planned contrasts in nats per game. H2 is an upper-bound decision for one training exchange; its label does not establish that shuffled evaluation is generally safe.

The logistic full-season gain was positive in every modern test season, ranging from 0.0259 to 0.0339. Its pooled value was 0.02798. Adding later results without the target reduced loss by 0.00943, and adding the target after later results were present reduced it by 0.01855. These sum to the full-season gain. Adding the target to the pregame history alone gave a larger gain, 0.10003; subsequently adding later results reduced that apparent advantage by 0.07205. The decomposition is order dependent.

![Figure 1. Original paired log-loss gains relative to pregame aggregates on 6,150 common test games. Bars show ordinary 95% intervals from the saved factorial contrast table; Table 1 retains the original hypothesis-table intervals.](figure-1-leakage-effects.png)

The target-inclusion gain was largest early in the season. With g earlier games and the declared prior, the included target has weight 1/(g + 3). In a complete 82-game season aggregate, its weight is 1/84. The phase pattern is consistent with dilution of direct target information, but the recipes also alter the amount and timing of information about team strength. The later equal-count follow-up addresses one aspect of this distinction.

| Strict chronological model | Mean log loss | Brier score | Accuracy | Mean home-win forecast |
| --- | --- | --- | --- | --- |
| Historical home-rate baseline | 0.6881 | 0.2475 | 55.3% | 57.0% |
| Elo | 0.6256 | 0.2180 | 65.2% | 58.2% |
| Logistic regression | 0.6177 | 0.2145 | 65.8% | 56.7% |
| Boosted trees | 0.6232 | 0.2167 | 65.6% | 56.8% |

Table 2. Strict forecasts on the five modern chronological test seasons. The observed home-win rate was 55.3%. Accuracy thresholds the home-win probability at 0.5 and is secondary to probability scoring.

Boosting's full-season gain exceeded logistic regression's by 0.00359 under the planned conditional interval, but boosting still had higher pooled loss in every recipe. The difference in gains was less stable across seasons. A post hoc ordinary season-level t interval ranged from -0.0003 to +0.0075. Five seasons with overlapping training histories provide limited evidence for a general difference between model families.

The original retrospective exchange used target seasons 2021-22 through 2023-24 and replaced approximately 11.4% to 13.0% of earlier training rows with next-season rows, excluding target-season rows from both arms. Later-season training histories can nevertheless reflect target-season results, making this a combined training-date/history intervention. Its pooled logistic gain was 0.00013. In two target seasons the cap exhausted the eligible exchange pools, so repeated seed labels produced identical training sets. H2 describes that exchange and its chosen margin. It does not separately test the within-season path in which a later training row carries an earlier held-out outcome.

## 5. Follow-ups designed after the modern results

The following analyses were motivated by the original results and subsequent AI-assisted review. Their designs and saved outputs remain separate from the original hypothesis decisions. Sample sizes differ across comparisons and are not interchangeable.

The timing comparison uses 5,682 common eligible test games, requiring at least one earlier game and five later games for each team. Eligibility also applies to fitting and validation, while histories use the full game ledger. The target-added recipe and a one-later-result recipe each add one observation to each team's season aggregate. The later observation is a fixed seeded selection among the next five games, with the target excluded.

| Logistic aggregate recipe | Gain against its pregame reference | Ordinary 95% interval |
| --- | --- | --- |
| Latest earlier result omitted | +0.00030 | [-0.00065, +0.00146] |
| Target result included | +0.09866 | [+0.07842, +0.12059] |
| One selected later result | -0.00010 | [-0.00082, +0.00061] |
| Next three later results | +0.00180 | [+0.00080, +0.00280] |
| Next five later results | +0.00339 | [+0.00185, +0.00487] |
| Full-season results | +0.02898 | [+0.02252, +0.03528] |

Table 3. Timing follow-up with the two-game prior, 5,682 common games and separately fitted recipes. These ordinary intervals come from the saved timing contrasts. The original 6,150-game H1 estimate remains +0.02798.

The direct one-later-loss minus target-added-loss contrast was +0.0988 for logistic regression and +0.1051 for boosted trees, positive in all five seasons for both families. Increasing the prior from two to ten games reduced the pooled target gain, although the direction reversed late in the season. Direct target inclusion therefore differs substantially from adding one other later observation in this setting; the prior sensitivity does not establish a universal formula for model performance.

The earlier-era replication used 12,059 completed games from 2004-05 through 2013-14, with five chronological test seasons from 2009-10 through 2013-14 containing 5,909 games. It followed the original outcome, feature recipes, temporal tuning and uncertainty convention. A canceled game was excluded, and designated-home and neutral-site exceptions were checked against separate official records. Logistic regression's full-season gain was +0.02908 (adjusted interval +0.02203 to +0.03555), positive in all five earlier test seasons. The boosted-minus-logistic gain was +0.00235 (adjusted interval -0.00100 to +0.00586). This supports the repeatability of the feature-contamination direction across the evaluated eras, while leaving the model-family claim uncertain.

A same-season audit exchanged 246 earlier training rows per season for later rows and then masked held-out outcomes from the later rows' histories. Mutation checks confirmed that held-out results could reach all 246 ordinary later training rows, while the masked histories stayed unchanged. On 1,214 common test games, the gain attributable to unmasked versus masked fitting was -0.000058 for logistic regression and +0.000630 for boosting. The empirical effect was small and model dependent; the mask also changes historical sample counts. Short-calendar simulations gave only 77.7% to 87.5% coverage for nominal 95% 14-day intervals in the tested scenarios. Small audit effects therefore warrant caution.

A separate size-matched fitting comparison used 5,000 rows per fit, ten draws across five seasons and 1,230 common test games. Its pooled logistic earlier-only loss minus retrospective loss was +0.000856 (ordinary 95% interval -0.000562 to +0.002219). The interval crosses zero. This is distinct from a saved-prediction shuffled-versus-forward overlap check, whose difference was +0.00040 on 1,230 games with interval -0.00097 to +0.00174. Neither comparison establishes general equivalence of evaluation procedures.

## 6. Probability checks and prospective execution

The mean strict forecasts in Table 2 exceeded the observed home-win frequency. This motivates future calibration checks, but the overall means do not identify the cause or describe every probability range. Joint calibration intercepts require interpretation together with their slopes, and a constant predictor does not have an identifiable within-fold calibration slope. Evaluation on held-out outcomes is permitted; fitting and evaluating a recalibrator on those same outcomes would require a different claim.

A saved-model historical replay reproduced 1,230 strict 2025-26 forecasts for both logistic regression and boosted trees. The separate prospective operations pilot locked four probabilities before tipoff on December 7, 2026 IST, using 333 completed current-season games. After official finals, reconciliation on December 8 joined unchanged fixture identities to outcomes and rebuilt the original feature rows from fresh feeds using exactly the original history IDs. All 13 features per game and all four probabilities matched exactly, with no new model fits. Mean log loss was 0.7240 and two of four thresholded predictions were correct.

These four games demonstrate forecast locking, official-result reconciliation and replay of the original information boundary. Their scores are descriptive and too small to establish forecasting superiority. New regular-season baseline collection and an injury/starter-continuity comparison are ongoing extensions; they are outside this paper's completed evaluation cohorts.

## 7. Limitations

The comparisons concern the specified NBA periods, features, models and fitting rules. They do not reproduce the pipelines behind published accuracy claims or measure what fraction of the literature's performance comes from leakage. Later outcomes can improve estimation of latent team strength while violating the forecast cutoff. The experiment quantifies a pipeline change; it does not identify a single causal mechanism for every loss difference.

The principal bootstrap conditions on fitted models and observed seasons. It omits refitting and model-selection variation and does not supply independent future-season replication. A larger synthetic coverage study gave 93.2% and 94.7% coverage for nominal 95% intervals in two paired-loss scenarios, while the short-window audit study showed considerably worse coverage. These scenario-specific simulations do not prove real-data coverage. Multiplicity correction does not repair a misspecified dependence model. H1's magnitude and consistency provide stronger evidence than the smaller H3 and retrospective-fitting effects.

Historical records are retrospective source snapshots. Time-ordered feature construction cannot reconstruct undocumented historical feed revisions or injuries known before tipoff. The original historical moneyline benchmark remains unavailable because no qualifying five-season timestamped source was verified. There is consequently no market-relative or profitability result. Travel, schedule scenarios, additional model families and coursework-oriented analyses remain supplementary and do not enlarge the main claim.

## 8. Reproducibility and contributions

The project preserves the analysis plan, split definitions, source manifests, hashes, dependency lock, executable mutation tests and saved aggregate outputs. A prior clean macOS ARM64 offline reconstruction at the reviewed study revision matched the content of 65 tables. Fresh Ubuntu ARM64 refits matched 61 of 65 tables at absolute tolerance 1e-6; four appendix-model tables differed. Replay from saved fitted models met tolerance for those exceptions. Fitted-model replay and fresh training are distinct checks, and these records do not establish exact cross-platform equality for every model.

The [public repository](https://github.com/vanshverma0401-wq/nba-forecast-leakage) provides code, tests, aggregate result tables, manuscript sources and a reproducible data-acquisition path. Raw NBA responses, prepared game-level records, local environments, fitted-model binaries and private planning records are excluded. Published aggregate tables can be inspected directly; fresh scientific reproduction requires obtaining the permitted source records and running the specified pipelines. Archive hashes identify the released files. New release-fixture results are recorded separately from historical full-study reproduction evidence.

This study was developed collaboratively with AI assistance. Vansh Verma chose to pursue the research question, set project goals, requested methodological and execution checks, and directed revisions. ChatGPT contributed to research planning, code and tests, data-source investigation, and manuscript drafting and revision. Claude provided an additional AI-assisted review and suggested follow-up checks.

## 9. Conclusion

Full-season aggregate features produced a consistent apparent forecasting advantage on common chronological NBA test games, with similar logistic gains in the modern study and earlier-era replication. Direct inclusion of the target result produced a much larger gain than adding one other later result at the same added observation count. Evidence about retrospective fitting and differences between model families was narrower and less stable. The practical contribution is an inspectable comparison of information cutoffs with executable timing checks and explicit limits on the resulting claims.

## References

Horvat, T., Havaš, L., and Srpak, D. (2020). The impact of selecting a validation method in machine learning on predicting basketball game outcomes. Symmetry 12(3), 431. https://doi.org/10.3390/sym12030431

Yuan, L. H., Liu, A., Yeh, A., et al. (2015). A mixture-of-modelers approach to forecasting NCAA tournament outcomes. Journal of Quantitative Analysis in Sports 11(1), 13-27. https://doi.org/10.1515/jqas-2014-0056

Bergmeir, C., Hyndman, R. J., and Koo, B. (2018). A note on the validity of cross-validation for evaluating autoregressive time series prediction. Computational Statistics & Data Analysis 120, 70-83. https://doi.org/10.1016/j.csda.2017.11.003

Kapoor, S., and Narayanan, A. (2022). Leakage and the reproducibility crisis in ML-based science. arXiv:2207.07048. https://arxiv.org/abs/2207.07048

NBA Stats. LeagueGameLog and official schedule records, accessed for the archived study. Endpoint schema: https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoints/leaguegamelog.md
