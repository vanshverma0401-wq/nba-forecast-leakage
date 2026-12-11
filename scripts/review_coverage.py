#!/usr/bin/env python3
"""Reproduce the post hoc reviewer simulations with the frozen bootstrap.

This check uses simulated outcomes only. The near-study-size schedules are
balanced approximations. The paired contrast is model B minus model A log loss.
The design and seeds reproduce the supplied reviewer check. The analysis plan
and its original coverage simulation live separately in the frozen pipeline.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
import re
from time import perf_counter

import numpy as np
import pandas as pd

from nba_study.inference import _interval, bootstrap_means


METHODS = ("games", "weeks", "blocks")
LEVELS = (0.95, 1 - 0.05 / 3)
DATA_SEED = 7
TRUTH_SEED = 99
TRUTH_DRAWS = 3_000
BOOT_SEED = 1000


@dataclass(frozen=True)
class Scenario:
    name: str
    seasons: int
    days: int
    games_per_day: int
    outcome: str
    shock_sd: float = 0.0


SCENARIOS = (
    Scenario("toy 1x84d independent", 1, 84, 6, "independent"),
    Scenario("toy 1x84d weekly shocks", 1, 84, 6, "shocks"),
    Scenario("real-size 5x168d independent", 5, 168, 7, "independent"),
    Scenario("real-size 5x168d weekly shocks", 5, 168, 7, "shocks"),
    Scenario("paired loss diff, weekly shock sd 0.0", 5, 168, 7, "paired", 0.0),
    Scenario("paired loss diff, weekly shock sd 0.4", 5, 168, 7, "paired", 0.4),
    Scenario("decaying effect, independent noise", 5, 168, 7, "decay"),
)


def _context(scenario):
    frames = []
    for season in range(scenario.seasons):
        dates = pd.date_range(f"{2000 + season}-10-20", periods=scenario.days)
        frames.append(pd.DataFrame({"season_id": f"s{season}",
                                    "game_date": dates.repeat(scenario.games_per_day)}))
    return pd.concat(frames, ignore_index=True)


def _draw_function(scenario, context):
    dates = context["game_date"]
    elapsed = (dates - dates.groupby(context["season_id"]).transform("min")).dt.days
    count = len(context)
    if scenario.outcome == "independent":
        return lambda rng: rng.binomial(1, 0.6, count).astype(float), 0.6
    if scenario.outcome == "decay":
        trend = 0.6 / (elapsed.to_numpy() / 2.3 + 3)
        return lambda rng: trend + rng.normal(0, 0.25, count), float(trend.mean())

    # The first simulated date defines the shocks' week boundaries. The frozen
    # whole-week bootstrap instead samples Monday-based calendar weeks.
    weeks = (context["season_id"] + "-" + (elapsed // 7).astype(str)).to_numpy()
    codes, inverse = np.unique(weeks, return_inverse=True)
    week_count = len(codes)
    if scenario.outcome == "shocks":
        def draw_shocks(rng):
            weekly_probabilities = rng.choice([0.4, 0.8], week_count)
            return rng.binomial(1, weekly_probabilities[inverse]).astype(float)

        return draw_shocks, 0.6

    def draw_paired(rng):
        strength = rng.normal(0.2, 0.8, count)
        shocks = rng.normal(0, scenario.shock_sd, week_count)[inverse]
        outcome_probability = 1 / (1 + np.exp(-(strength + shocks)))
        outcome = rng.binomial(1, outcome_probability)
        probability_a = 1 / (1 + np.exp(-strength))
        probability_b = 1 / (1 + np.exp(-(0.8 * strength + rng.normal(0, 0.3, count))))
        loss_a = -(outcome * np.log(probability_a) + (1 - outcome) * np.log(1 - probability_a))
        loss_b = -(outcome * np.log(probability_b) + (1 - outcome) * np.log(1 - probability_b))
        return loss_b - loss_a

    return draw_paired, None


def run_scenario(scenario, datasets, resamples):
    context = _context(scenario)
    draw, truth = _draw_function(scenario, context)
    truth_se = 0.0
    if truth is None:
        truth_rng = np.random.default_rng(TRUTH_SEED)
        reference_means = np.array([draw(truth_rng).mean() for _ in range(TRUTH_DRAWS)])
        truth = float(reference_means.mean())
        truth_se = float(reference_means.std(ddof=1) / np.sqrt(TRUTH_DRAWS))

    rng = np.random.default_rng(DATA_SEED)
    hits = np.zeros((len(METHODS), len(LEVELS)), dtype=int)
    widths = np.zeros_like(hits, dtype=float)
    for index in range(datasets):
        values = draw(rng)
        for method_index, method in enumerate(METHODS):
            samples = bootstrap_means(context, values, reps=resamples, method=method,
                                      seed=BOOT_SEED + index)[:, 0]
            for level_index, level in enumerate(LEVELS):
                low, high = _interval(samples, level)
                hits[method_index, level_index] += low <= truth <= high
                widths[method_index, level_index] += (high - low) / datasets

    rows = []
    for method_index, method in enumerate(METHODS):
        for level_index, level in enumerate(LEVELS):
            count = int(hits[method_index, level_index])
            rate = count / datasets
            rows.append({
                "scenario": scenario.name, "outcome_model": scenario.outcome,
                "seasons": scenario.seasons, "days_per_season": scenario.days,
                "games_per_day": scenario.games_per_day, "games_per_dataset": len(context),
                "datasets": datasets, "bootstrap_resamples": resamples,
                "data_seed": DATA_SEED, "first_bootstrap_seed": BOOT_SEED,
                "method": method, "nominal_coverage": level, "covered": count,
                "empirical_coverage": rate, "monte_carlo_se": float(np.sqrt(rate * (1 - rate) / datasets)),
                "mean_width": widths[method_index, level_index], "target": truth,
                "target_monte_carlo_se": truth_se,
                "target_reference_seed": TRUTH_SEED if scenario.outcome == "paired" else None,
                "target_reference_draws": TRUTH_DRAWS if scenario.outcome == "paired" else None,
            })
    return rows


REVIEW_ROW = re.compile(
    r"^(.+?)\s+(games|weeks|blocks)\s+cover95=(\d\.\d+)\s+cover98\.3=(\d\.\d+)"
    r"\s+mean_width=(\d\.\d+)\s+\(MC se (\d\.\d+)\)$"
)


def check_reviewer_output(table, path):
    comparisons = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        match = REVIEW_ROW.fullmatch(line)
        if match is None:
            continue
        scenario, method, *expected = match.groups()
        pair = table.loc[(table["scenario"] == scenario) & (table["method"] == method)]
        base, adjusted = pair.sort_values("nominal_coverage").to_dict("records")
        actual = [f"{base['empirical_coverage']:.3f}", f"{adjusted['empirical_coverage']:.3f}",
                  f"{base['mean_width']:.5f}", f"{base['monte_carlo_se']:.3f}"]
        if actual != expected:
            raise ValueError(f"Reviewer result differs for {scenario}, {method}: {actual} vs {expected}")
        comparisons += 1
    if comparisons != len(SCENARIOS) * len(METHODS):
        raise ValueError(f"Expected 21 reviewer comparison rows, found {comparisons}")
    print(f"Matched all {comparisons} reviewer rows at the published precision.")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", type=int, default=600)
    parser.add_argument("--resamples", type=int, default=1_000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=root / "artifacts/revision-checks/coverage_checks.csv")
    parser.add_argument("--reviewer-output", type=Path,
                        help="optional reviewer text file for verification at reported precision")
    args = parser.parse_args()
    if min(args.datasets, args.resamples, args.workers) <= 0:
        parser.error("datasets, resamples, and workers must be positive")
    start = perf_counter()
    by_scenario = {}
    if args.workers == 1:
        for scenario in SCENARIOS:
            by_scenario[scenario] = run_scenario(scenario, args.datasets, args.resamples)
            print(f"Finished {scenario.name}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(run_scenario, scenario, args.datasets, args.resamples): scenario
                       for scenario in SCENARIOS}
            for future in as_completed(futures):
                scenario = futures[future]
                by_scenario[scenario] = future.result()
                print(f"Finished {scenario.name}", flush=True)
    table = pd.DataFrame([row for scenario in SCENARIOS for row in by_scenario[scenario]])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.12g")
    if args.reviewer_output:
        check_reviewer_output(table, args.reviewer_output)
    print(f"Wrote {len(table)} rows to {args.output} in {perf_counter() - start:.1f} s.")


if __name__ == "__main__":
    main()
