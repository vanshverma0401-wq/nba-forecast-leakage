# Follow-up experimental methods

The following designs were recorded on December 7, 2026 after the modern-era results were known. They remain follow-up analyses, separate from the original planned decisions. The [analysis plan](../ANALYSIS_PLAN.md) and [working paper](../reports/manuscript/nba-leakage-manuscript.md) describe the original comparisons and the completed findings.

## A. Compare common timing errors at a fixed sample size

**Question.** How much of the target-game gain comes from adding its own outcome, and how does shrinking that game's weight change the gain?

Use the original five rolling test seasons, 2021–22 through 2025–26. Keep games for which both teams have at least one earlier game and five later games in that season. Eligibility uses the existence and order of games, rather than their results. Use the same rule for model fitting, validation, and evaluation within this comparison. Report how many games each season contributes and how the restriction changes the eligible period. Keep the original unrestricted result visible.

Recompute only season win rate and mean scoring margin with neutral prior strengths of 2, 5, and 10 games. A prior of size a contributes a/2 wins and zero total scoring margin. The other features and schedule state follow the strict pregame pipeline. Use the following recipes independently for each team.

| Recipe | Outcomes used for the two season aggregates |
| --- | --- |
| Pregame reference | All earlier games in the season |
| One update late | All earlier games except the most recent one, if any |
| Target game added | The pregame reference plus the target game |
| One later game added | The reference plus one result drawn uniformly from that team's next five games |
| Three-game lookahead | The reference plus that team's next three games |
| Five-game lookahead | The reference plus that team's next five games |
| Full-season reference | All earlier games, the target game, and all later games |

Select the single later game by passing the integer value of SHA-256 of the UTF-8 text `42|game_id|team_id` to Python's `random.Random` and drawing an index from 0 through 4. Hold that choice fixed across priors and models. The target outcome stays out of every later-game recipe. The one-update delay is a test of stale information. The single-later-game recipe is a comparison with the same denominator as target inclusion. A later result can carry genuine information about team strength, so its gain need not be zero.

Score the common games using the same training inputs outside the two modified aggregates. Tune once per fold under the strict size-two prior and the existing temporal validation rules, then hold those settings across all arms and prior sizes. Refit each arm on its own eligible features. Logistic regression is the primary comparison. Include boosted trees as a model-family check.

The primary mechanism contrast is same-count **loss with one later result minus loss with the target result**, at prior size two. The planned comparison of attenuation is the current-game gain at prior two minus the same gain at prior ten, with each contrasted against the strict model at its own prior size. Show ordinary paired 95% intervals with the original 14-day within-season block method. Use 6,000 resamples for these two contrasts and 1,000 for descriptive summaries. Treat the remaining recipe and phase comparisons as descriptive or exploratory. Assign phase by the original date-rank rule using all games in the season before filtering. Plot results by prior and original season phase with each group's average target-game weight across the two teams. The plot is a mechanism diagnostic because team history length and phase still vary together.

**Hand check before scoring.** A team with two wins in three games has a strict win-rate feature of (2 + 1)/(3 + 2) = 0.60 under the size-two prior. Adding the target game if it was a win gives (3 + 1)/(4 + 2) = 0.667. Adding one later loss gives (2 + 1)/(4 + 2) = 0.50. Both additions have a denominator of six. The target game's weight at this point falls from 1/6 with the size-two prior to 1/14 with the size-ten prior.

## B. Replicate the feature experiment in an earlier era

**Question.** Do the originally defined feature-leakage contrasts recur in games that were outside the v1 dataset?

Use only the ten earlier regular seasons, 2004–05 through 2013–14. Predict five test seasons, 2009–10 through 2013–14, with models fit on earlier seasons within the old cohort. The first training pool is 2004–05 through 2008–09. The five older test seasons are separate from the five modern test seasons. A design with ten older test seasons would require additional earlier seasons for training and validation.

Use the original four feature recipes, prior, feature cutoff, season rollover, model family, validation procedure, scoring, and block intervals. Treat H1's original logistic contrast as the primary replication. Report H3 as a secondary comparison with per-season estimates and uncertainty. Present modern and earlier results side by side before describing agreement or differences. Recurrence in one older NBA era strengthens evidence of repeatability within the league. Even a successful older H3 result leaves uncertainty about broader model-family claims.

December 7 source probes against NBA Stats `LeagueGameLog` returned 2,460 team rows for 1,230 unique games in 2004–05 and 1,980 team rows for 990 unique games in 2011–12. Both responses included the expected schema. The probes checked field presence and counts and generated no model scores.

The current batch season list, expected counts, and rolling test origins are fixed to the modern study. Use a separate entry point and explicit older-year data and split manifests while preserving the frozen implementation. Validate the full 2004–05 ledger first. Verify season counts, dates, game ID uniqueness, reciprocal teams, final score consistency, designated home teams, and neutral-site coverage. Resolve material exceptions before scoring and disclose differences in metadata coverage. The expected counts include 990 games in the 66-game 2011–12 season and 1,229 games in 2012–13 after the Pacers–Celtics cancellation. Verify against the actual ledger before analysis. The proposed historical cohort should yield 12,059 games total and 5,909 test games if its counts reconcile. [NBA's 2011–12 schedule release](https://pr.nba.com/nba-2011-12-game-broadcast-schedules/), [NBA's 2012–13 cancellation notice](https://pr.nba.com/pacers-celtics-game-canceled/).

**Hand check before scoring.** For the 2009–10 test fold, fit validation candidates on 2004–05 through 2007–08, validate them on 2008–09, refit using 2004–05 through 2008–09, and evaluate on 2009–10. Work through one target game's strict and full-season feature histories to check the boundary.

## C. Diagnose same-season retrospective training

**Question.** What changes when a fit sees later games from the same season, and how much of that difference depends on letting target outcomes enter later training features?

For each of the five modern evaluation seasons, split the sorted distinct game dates into five consecutive groups with sizes differing by at most one date, assigning extra dates to the earliest groups. Hold out the middle group as the target block. The past-only arm uses all earlier seasons and earlier dates from the target season. For the retrospective arm, swap up to 246 rows from before the block for the same number from after it, capped by both candidate pools. Draw uniformly without replacement on each side using seed 42 plus the starting year of the target season. Record both row sets before fitting. The total training count stays fixed and the target IDs stay out of both fits. Reuse the original earlier-season strict configuration for that model and season, and fix the strict test features across arms.

The past-versus-retrospective comparison answers whether this training exchange changes scores. It combines changes in training-era composition and any feedback from target outcomes into later rows' historical features. Add a third arm with the exact same retrospective training IDs and labels. Reconstruct those training features while skipping target-game outcome updates to recent form, season aggregates, and Elo, including downstream rating updates. Recent form uses the last ten unmasked outcomes and the season aggregate denominator counts only unmasked outcomes. Retain the target games' dates for rest, schedule features, and flags for previous appearances. Check that the masked training features are invariant to target outcome changes, while the ordinary retrospective training features may change. Score all arms against the same original pregame target features. This defines a specific masking intervention that can also change the amount of usable history.

Report the paired game-level differences with the original calendar-block method and show each season separately. Treat this as a diagnostic of the specified within-season training design.

**Hand check before scoring.** Suppose a target game was played on January 15 and a later training game on January 18. List which January 18 inputs change if the January 15 winner is flipped. In the masked arm, the January 15 date still counts for rest and workload, while its result contributes to neither the January 18 form and margin features nor the earlier Elo updates used in that training row. The time-valid features for the target game stay fixed across fitting arms.


## Short-window uncertainty design


1. Check the exact 1,214 game IDs, dates, and teams against the saved audit. Preserve the observed calendar of 32–33 days in each test season and the actual number of games on each date.
2. Keep all three saved predictions fixed. Start each simulated game's win probability at the saved earlier-only forecast. Construct Bernoulli outcomes by thresholding a standard-normal latent variable at the corresponding probability quantile. Compare independent latent variables, shared team and weekly shocks, and stronger shocks with a calendar trend in the win probabilities. In the shared-shock scenario, allocate 10% of latent variance to the weekly shock, 5% per team, and 80% to independent game noise. In the stronger scenario double the shared fractions and vary the baseline log odds linearly from −0.30 to +0.30 relative to the saved forecasts across each window. Use opposite signs for home and away team shocks and repeat each team-season shock across that team's fixtures. Compute the exact game-weighted expected Bernoulli log-loss difference from the simulated marginal probabilities and the fixed forecasts. Save those expected values before generating outcomes.
3. Use 600 datasets per scenario and 1,000 resamples per dataset. Use `SeedSequence([20261207, scenario_index, dataset_index])` for simulation and `20261208 + dataset_index` for resampling, with zero-based indexes. Anchor weekly shocks to the first date of each observed target window. Evaluate earlier-only minus retrospective, masked retrospective minus ordinary retrospective, and earlier-only minus masked retrospective log loss for each model. Keep the audit's 14-day block interval as the reference and test 7- and 28-day blocks alongside it. Reuse simulated outcomes across methods. Export empirical coverage, Monte Carlo standard error, and mean interval width. Also recompute the original paired contrasts at all three block lengths using the saved predictions.

**Pass conditions**  The simulator matches a known-truth fixture and reproduces its coverage table for a fixed configuration. Save coverage for every scenario and block length and a sensitivity table for the observed intervals. Keep the original estimate and block specification visible. Interpret the findings as conditional checks on the audit's fixed forecasts, calendar, and chosen simulated dependence.

## Matched training-size design


1. Use the same 1,230 games shared by the earlier shuffled and forward comparisons. Freeze the IDs by test season. Use the original P1 training IDs as the eligible pool. The first modern fold has 6,631 eligible earlier rows, so all five folds can support 5,000 rows per arm.
2. Use ten fixed sampling seeds, 42–51. Sort the eligible pool by game ID and generate one randomized ordering per test season and seed with NumPy `SeedSequence([start_year, seed])`. Take the first 5,000 rows from the appropriate pool for each arm. Reuse each draw across both model families.

| Arm | Training features and rows |
| --- | --- |
| Earlier only | 5,000 rows from seasons before the test season, with strict features |
| Retrospective | 5,000 rows from the full original P1 training pool, with strict features |
| Retrospective with feedback masked | The same 5,000 retrospective rows and labels, with target-season held-out outcome updates omitted from their feature histories |

3. Keep the original strictly earlier-season model settings and the same pregame target features for all three arms. Freeze actual training and test IDs before fitting. In the masked arm, retain the dates of held-out appearances for schedule features. Verify the mask by changing the held-out outcomes and checking that the masked training matrix is invariant.
4. Use game-level log loss as the primary measure and Brier score as a check. The primary contrast is earlier-only minus retrospective logistic loss. The mask contrast is masked retrospective minus ordinary retrospective loss. Keep boosted trees as a check. Average paired game losses across seeds, retain results by seed and season, and report exposure by past season, earlier dates in the same season, same or later dates in the same season, and later seasons. Use 6,000 resamples for pooled contrasts and 1,000 for descriptive intervals, with the existing 14-day within-season block method. The date-block intervals describe evaluation variation conditional on the chosen fits. The training procedures also change time and composition, so the estimates apply to these defined draws.

**Pass conditions**  Every arm has 5,000 unique training rows, identical held-out IDs and target features, and no test ID in its training set. The two retrospective arms match on training IDs and labels. All five folds, ten seeds, three arms, and two models finish before summaries are written, for 300 fits. A clean pilot reproduces its enrollment and scores before the full run proceeds.
