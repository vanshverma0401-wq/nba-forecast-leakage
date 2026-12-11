"""Score forecasts and compare matched games under the prespecified analysis."""

import math
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve, roc_auc_score


CONTEXT = ["experiment", "protocol", "recipe", "model"]
GAME = ["season_id", "game_id", "game_date"]
METRICS = ["log_loss", "brier", "accuracy"]
RECIPES = ["strict", "current", "future", "full"]
CLIP = 1e-6
SEED = 42


def probability_losses(labels, probabilities):
    """Return per-game log loss, Brier score, and correctness in that order."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not np.isin(y, [0, 1]).all():
        raise ValueError("labels must be a vector of binary outcomes aligned to probabilities")
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("probabilities must be finite and between zero and one")
    q = np.clip(p, CLIP, 1 - CLIP)
    return np.column_stack((-y * np.log(q) - (1 - y) * np.log1p(-q),
                            np.square(y - p), (p >= 0.5) == y))


def _calendar_sums(day_numbers, values):
    offsets = day_numbers - day_numbers.min()
    span = offsets.max() + 1
    per_day = np.zeros((span, values.shape[1] + 1))
    np.add.at(per_day[:, :-1], offsets, values)
    np.add.at(per_day[:, -1], offsets, 1)
    return per_day


def _season_resamples(dates, values, rng, reps, method, block_days):
    days = dates.astype("datetime64[D]").astype(int)
    if method == "blocks":
        data = _calendar_sums(days, values)
        span = len(data)
        block = min(block_days, span)
        full, remaining = divmod(span, block)
        lengths = np.array([block] * full + ([remaining] if remaining else []))
        starts = rng.integers(span, size=(reps, len(lengths)))
        prefix = np.vstack((np.zeros((1, data.shape[1])), np.cumsum(np.vstack((data, data)), axis=0)))
        return (prefix[starts + lengths] - prefix[starts]).sum(axis=1)

    if method == "weeks":
        # Day zero is Thursday, so these week indices begin on Mondays.
        data = _calendar_sums((days + 3) // 7, values)
    else:
        data = np.column_stack((values, np.ones(len(values))))
    stats = np.empty((reps, data.shape[1]))
    # Limit temporary index arrays for larger held-out game sets.
    for start in range(0, reps, 100):
        stop = min(start + 100, reps)
        draws = rng.integers(len(data), size=(stop - start, len(data)))
        stats[start:stop] = data[draws].sum(axis=1)
    return stats


def bootstrap_means(context, values, *, reps, method="blocks", block_days=14,
                    equal_season=False, seed=SEED):
    """Resample columns together and sample calendar blocks independently by season."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if len(context) != len(values) or not len(context) or not np.isfinite(values).all():
        raise ValueError("bootstrap requires a finite value per game and aligned context")
    if reps < 1 or block_days < 1 or method not in {"games", "weeks", "blocks"}:
        raise ValueError("invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    dates = np.asarray(pd.to_datetime(context["game_date"], errors="raise"), dtype="datetime64[D]")
    if np.isnat(dates).any():
        raise ValueError("bootstrap dates cannot be missing")
    seasons = context["season_id"].to_numpy()
    resamples = []
    for season in np.unique(seasons):
        keep = seasons == season
        resamples.append(_season_resamples(dates[keep], values[keep], rng, reps, method, block_days))
    stats = np.asarray(resamples)
    if not equal_season:
        stats = stats.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return (stats[:, :, :-1] / stats[:, :, -1:]).mean(axis=0)


def _interval(samples, confidence=0.95):
    tail = (1 - confidence) / 2
    return np.nanquantile(samples, [tail, 1 - tail], axis=0)


def _calibration_fit(y, p):
    if len(np.unique(y)) != 2:
        return np.nan, np.nan
    z = logit(np.clip(p, CLIP, 1 - CLIP))
    if np.ptp(z) < 1e-12:
        # With a constant forecast the slope is unidentified. The offset still
        # compares observed prevalence with the common issued probability.
        return float(logit(y.mean()) - z[0]), np.nan
    # Complete or quasi-separation has no finite joint maximum-likelihood fit.
    if z[y == 0].max() <= z[y == 1].min() or z[y == 1].max() <= z[y == 0].min():
        return np.nan, np.nan
    design = np.column_stack((np.ones(len(y)), z))

    def objective(beta):
        eta = design @ beta
        loss = np.mean(np.logaddexp(0.0, eta) - y * eta)
        gradient = design.T @ (expit(eta) - y) / len(y)
        return loss, gradient

    fitted = minimize(objective, [0.0, 1.0], jac=True, method="BFGS")
    return tuple(fitted.x) if fitted.success else (np.nan, np.nan)


def reliability(labels, probabilities):
    """Return ten equal-width bins and the Murphy decomposition of binned forecasts."""
    y = np.asarray(labels, dtype=float)
    p = np.asarray(probabilities, dtype=float)
    if not len(y):
        raise ValueError("calibration requires at least one game")
    losses = probability_losses(y, p)
    bins = np.minimum(np.searchsorted(np.linspace(0, 1, 11), p, side="right") - 1, 9)
    overall = y.mean()
    reliability_term = resolution = binned = 0.0
    rows = []
    for slot in range(10):
        keep = bins == slot
        count = int(keep.sum())
        forecast = observed = np.nan
        if count:
            forecast, observed = p[keep].mean(), y[keep].mean()
            weight = count / len(y)
            reliability_term += weight * (forecast - observed) ** 2
            resolution += weight * (observed - overall) ** 2
            binned += np.square(forecast - y[keep]).sum() / len(y)
        rows.append({"bin": slot + 1, "bin_lower": slot / 10, "bin_upper": (slot + 1) / 10,
                     "count": count, "mean_probability": forecast, "event_rate": observed})
    raw = losses[:, 1].mean()
    intercept, slope = _calibration_fit(y, p)
    return rows, {"reliability": reliability_term, "resolution": resolution,
                  "uncertainty": overall * (1 - overall), "brier_binned": binned, "brier": raw,
                  "binning_difference": binned - raw, "intercept": intercept, "slope": slope}


def _validate_predictions(predictions):
    needed = [*CONTEXT, *GAME, "home_win", "probability", "seed"]
    if not set(needed).issubset(predictions):
        raise ValueError(f"predictions lack required columns: {sorted(set(needed) - set(predictions))}")
    if predictions.empty or predictions[needed].isna().any().any():
        raise ValueError("predictions must have complete forecast, game, and split fields")
    data = predictions.copy()
    data["game_date"] = pd.to_datetime(data["game_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if data.duplicated([*CONTEXT, "game_id", "seed"]).any():
        raise ValueError("duplicate forecast for one game, experiment, arm, model, recipe, and seed")
    if data.drop_duplicates([*GAME, "home_win"]).duplicated("game_id").any():
        raise ValueError("forecast tables disagree on game outcome, date, or season")
    data[METRICS] = probability_losses(data["home_win"], data["probability"])
    return data


def _classification(y, p):
    y = np.asarray(y, dtype=bool)
    p = np.asarray(p, dtype=float)
    predicted = p >= 0.5
    tp = int((y & predicted).sum())
    tn = int((~y & ~predicted).sum())
    fp = int((~y & predicted).sum())
    fn = int((y & ~predicted).sum())
    precision = tp / (tp + fp) if tp + fp else np.nan
    recall = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else np.nan
    both = np.unique(y).size == 2
    auc = roc_auc_score(y, p) if both else np.nan
    summary = {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "precision": precision,
               "recall": recall, "f1": f1, "roc_auc": auc}
    if not both:
        return summary, []
    prec, rec, thresholds = precision_recall_curve(y, p)
    curve = [{"threshold": threshold, "precision": pr, "recall": re}
             for threshold, pr, re in zip(np.append(thresholds, np.nan), prec, rec, strict=True)]
    return summary, curve


def _marginals(data, summary_reps):
    scores, boot, bins, decompositions, classifications, curves = [], [], [], [], [], []
    for group, frame in data.groupby(CONTEXT, sort=True):
        key = dict(zip(CONTEXT, group, strict=True))
        # Average fixed per-game losses across repeated fitting draws. For a
        # calibration curve use a single identifiable forecast per game only.
        losses = frame.groupby(GAME, as_index=False)[METRICS].mean().sort_values(GAME)
        all_values = losses[METRICS].to_numpy()
        mean = all_values.mean(axis=0)
        scores.append({**key, "n_games": len(losses), **dict(zip(METRICS, mean, strict=True)),
                       "accuracy_iid_se": float(np.sqrt(mean[2] * (1 - mean[2]) / len(losses))),
                       **{f"{metric}_equal_season": value for metric, value in
                          losses.groupby("season_id")[METRICS].mean().mean().items()}})
        for method in ("games", "weeks", "blocks"):
            interval = _interval(bootstrap_means(losses, all_values, reps=summary_reps, method=method))
            for metric_i, metric in enumerate(METRICS):
                boot.append({**key, "method": method, "block_days": 14 if method == "blocks" else None,
                             "metric": metric, "n_games": len(losses), "estimate": mean[metric_i],
                             "lower_95": interval[0, metric_i], "upper_95": interval[1, metric_i]})
        if frame["game_id"].is_unique:
            y, p = frame["home_win"], frame["probability"]
            curve_bins, components = reliability(y, p)
            bins.extend({**key, **record} for record in curve_bins)
            decompositions.append({**key, "n_games": len(frame), **components})
            if key["experiment"] in {"protocol", "appendix"} and key["protocol"] in {"P2", "P4"}:
                classification, pr = _classification(y, p)
                classifications.append({**key, "n_games": len(frame), **classification})
                curves.extend({**key, **record} for record in pr)
    return {name: pd.DataFrame(rows) for name, rows in zip(
        ("scores", "bootstrap", "calibration", "brier_decomposition", "classification", "precision_recall"),
        (scores, boot, bins, decompositions, classifications, curves), strict=True)}


def _factorial(data, summary_reps):
    frame = data.loc[data["experiment"] == "factorial"]
    if frame.empty:
        return {}, [], []
    wide = frame.pivot(index=GAME, columns=["model", "recipe"], values=METRICS).sort_index()
    needed = pd.MultiIndex.from_product([METRICS, ("logistic", "boosted"), RECIPES])
    wide = wide.reindex(columns=needed)
    if wide.isna().any().any():
        raise ValueError("each factorial game must have all four recipes from both main models")
    context = wide.index.to_frame(index=False)
    values = wide.to_numpy().reshape(len(wide), len(METRICS), 2, 4)
    # Positive pairwise values reflect an improvement under added information.
    named = {
        "current_without_later": values[..., 0] - values[..., 1],
        "current_with_later": values[..., 2] - values[..., 3],
        "later_without_current": values[..., 0] - values[..., 2],
        "later_with_current": values[..., 1] - values[..., 3],
        "joint": values[..., 0] - values[..., 3],
    }
    named["interaction"] = named["current_with_later"] - named["current_without_later"]
    contrasts = np.stack(list(named.values()), axis=-1)
    mechanism_rows, rank_rows = [], []
    phase_keys = np.zeros(len(context), dtype=int)
    for _, group in context.groupby("season_id", sort=True):
        _, rank = np.unique(group["game_date"].to_numpy(), return_inverse=True)
        phase_keys[group.index] = np.minimum(2, rank * 3 // (rank.max() + 1))
    windows = [("all", "all", np.ones(len(context), dtype=bool))]
    for season in sorted(context["season_id"].unique()):
        season_mask = context["season_id"].to_numpy() == season
        windows.append((season, "all", season_mask))
        for phase_i, phase in enumerate(("early", "middle", "late")):
            keep = season_mask & (phase_keys == phase_i)
            if keep.any():
                windows.append((season, phase, keep))
    for season, phase, keep in windows:
        selection = contrasts[keep]
        typical = selection.mean(axis=0)
        lo, hi = _interval(bootstrap_means(context.loc[keep], selection.reshape(keep.sum(), -1),
                                          reps=summary_reps))
        lo, hi = lo.reshape(typical.shape), hi.reshape(typical.shape)
        for metric_i, metric in enumerate(METRICS):
            for model_i, model in enumerate(("logistic", "boosted")):
                sign = -1 if metric == "accuracy" else 1
                for index, contrast in enumerate(named):
                    interval = sorted((sign * lo[metric_i, model_i, index], sign * hi[metric_i, model_i, index]))
                    mechanism_rows.append({"season_id": season, "phase": phase, "model": model,
                                           "metric": metric, "contrast": contrast, "n_games": int(keep.sum()),
                                           "estimate": sign * typical[metric_i, model_i, index],
                                           "lower_95": interval[0], "upper_95": interval[1]})
        difference = values[keep, 0, 0, :] - values[keep, 0, 1, :]
        rank_low, rank_high = _interval(bootstrap_means(context.loc[keep], difference, reps=summary_reps))
        rank_means = difference.mean(axis=0)
        for i, recipe in enumerate(RECIPES):
            rank_rows.append({"season_id": season, "phase": phase, "recipe": recipe,
                              "n_games": int(keep.sum()), "logistic_log_loss": values[keep, 0, 0, i].mean(),
                              "boosted_log_loss": values[keep, 0, 1, i].mean(), "estimate": rank_means[i],
                              "lower_95": rank_low[i], "upper_95": rank_high[i],
                              "reversal_vs_strict": bool(np.sign(rank_means[i]) * np.sign(rank_means[0]) == -1)})
    joint = named["joint"][:, 0, :]
    return {"H1": (context, joint[:, 0]),
            "H3": (context, joint[:, 1] - joint[:, 0])}, mechanism_rows, rank_rows


def _retrospective(data):
    frame = data.loc[(data["experiment"] == "retrospective") & (data["model"] == "logistic")]
    if frame.empty:
        return {}, []
    past = frame.loc[frame["protocol"] == "PAST"]
    later = frame.loc[frame["protocol"] == "RETROSPECTIVE"]
    if past.empty or later.empty:
        raise ValueError("retrospective forecasts require PAST and RETROSPECTIVE arms")
    reference = past.groupby(GAME)["log_loss"].mean().sort_index()
    realized = later.groupby(GAME)["log_loss"].mean().sort_index()
    if not reference.index.equals(realized.index):
        raise ValueError("retrospective arms must score the same held-out games")
    draws = []
    for (season, seed), group in later.groupby(["season_id", "seed"], sort=True):
        expected = reference.loc[season]
        observed = group.set_index(["game_id", "game_date"])["log_loss"].sort_index()
        matching_past = past.loc[(past["season_id"] == season) & (past["seed"] == seed)]
        if not matching_past.empty:
            expected = matching_past.set_index(["game_id", "game_date"])["log_loss"].sort_index()
        if not expected.index.equals(observed.index) or not expected.index.equals(reference.loc[season].index):
            raise ValueError("every retrospective draw must score the complete matched test set")
        row = {"season_id": season, "seed": seed, "n_games": len(observed),
               "estimate": (expected - observed).mean()}
        for field in ("swapped_fraction", "swap_count", "train_count"):
            if field in group:
                row[field] = group[field].iloc[0]
        draws.append(row)
    return {"H2": (reference.index.to_frame(index=False), (reference - realized).to_numpy())}, draws


def _hypotheses(paired, reps, sensitivity_reps):
    decisions, sensitivity = [], []
    for hypothesis, (context, values) in sorted(paired.items()):
        threshold = 0.01 if hypothesis == "H2" else 0.0
        estimate = values.mean()
        samples = bootstrap_means(context, values, reps=reps)[:, 0]
        low, high = _interval(samples)
        adj_low, adj_high = _interval(samples, 1 - 0.05 / 3)
        if hypothesis == "H2":
            support, against = adj_high < threshold, adj_low > threshold
        else:
            support, against = adj_low > threshold, adj_high < threshold
        decision = "supported" if support else "against" if against else "inconclusive"
        decisions.append({"hypothesis": hypothesis, "n_games": len(values), "estimate": estimate,
                          "threshold": threshold, "lower_95": low, "upper_95": high,
                          "lower_adjusted": adj_low, "upper_adjusted": adj_high, "decision": decision})
        values_by_season = pd.Series(values).groupby(context["season_id"].to_numpy()).mean()
        for days in (7, 14, 28):
            for equal in (False, True):
                boot = bootstrap_means(context, values, reps=sensitivity_reps, block_days=days,
                                       equal_season=equal)[:, 0]
                q_low, q_high = _interval(boot)
                sensitivity.append({"hypothesis": hypothesis, "block_days": days,
                                    "weighting": "equal_season" if equal else "per_game",
                                    "estimate": values_by_season.mean() if equal else estimate,
                                    "lower_95": q_low, "upper_95": q_high})
        for season in values_by_season.index:
            keep = context["season_id"].to_numpy() == season
            low, high = _interval(bootstrap_means(context.loc[keep], values[keep], reps=sensitivity_reps)[:, 0])
            sensitivity.append({"hypothesis": hypothesis, "block_days": 14, "weighting": "per_game",
                                "season_id": season, "estimate": values_by_season.loc[season],
                                "lower_95": low, "upper_95": high})
    return decisions, sensitivity


def _dm(data, reps):
    def select(experiment, recipe, model):
        return data.loc[(data["experiment"] == experiment) & (data["protocol"] == "P4")
                        & (data["recipe"] == recipe) & (data["model"] == model)]

    logistic = select("protocol", "strict", "logistic")
    comparisons = [
        ("logistic_minus_elo", logistic, select("protocol", "strict", "elo")),
        ("boosted_minus_logistic", select("protocol", "strict", "boosted"), logistic),
        ("schedule_minus_no_schedule", logistic, select("schedule_ablation", "no_schedule", "logistic")),
        ("travel_minus_no_travel", select("travel_ablation", "with_travel", "logistic"),
         select("travel_ablation", "no_travel", "logistic")),
    ]
    results = []
    for name, left, right in comparisons:
        if left.empty or right.empty:
            continue
        joined = left[[*GAME, "log_loss"]].merge(right[[*GAME, "log_loss"]], on=GAME,
                                                  suffixes=("_left", "_right"), validate="one_to_one")
        if joined.empty:
            raise ValueError(f"{name} has no matched test games")
        joined["difference"] = joined["log_loss_left"] - joined["log_loss_right"]
        daily = joined.groupby(["season_id", "game_date"], as_index=False)["difference"].mean()
        mean = daily["difference"].mean()
        residuals = daily["difference"].to_numpy() - mean
        n = len(residuals)
        long_run = float(residuals @ residuals)
        monthly = []
        for _, group in daily.groupby("season_id", sort=True):
            days = np.asarray(pd.to_datetime(group["game_date"]), dtype="datetime64[D]").astype(int)
            offsets = days - days.min()
            calendar = np.zeros(offsets.max() + 1)
            calendar[offsets] = residuals[group.index]
            monthly.append(calendar)
        for lag in range(1, 15):
            lagged = sum(series[lag:] @ series[:-lag] for series in monthly if len(series) > lag)
            long_run += 2 * (1 - lag / 15) * lagged
        standard_error = math.sqrt(max(0.0, long_run)) / n
        statistic = mean / standard_error if standard_error > 0 else np.nan
        p_value = 2 * NormalDist().cdf(-abs(statistic)) if np.isfinite(statistic) else np.nan
        low, high = _interval(bootstrap_means(joined, joined["difference"], reps=reps)[:, 0])
        results.append({"comparison": name, "n_games": len(joined), "n_dates": n,
                        "left_games": len(left), "right_games": len(right),
                        "date_weighted_effect": mean, "game_weighted_effect": joined["difference"].mean(),
                        "lower_95": low, "upper_95": high, "statistic": statistic, "p_value": p_value})
    return results


def _coverage(simulations, bootstrap_reps):
    if not simulations:
        return []
    rng = np.random.default_rng(SEED)
    days_per_season = 84
    games_per_day = 6
    p = 0.6  # An always-home classifier is correct at this true marginal rate.
    dates = pd.date_range("2000-01-03", periods=days_per_season).repeat(games_per_day)
    context = pd.DataFrame({"season_id": "simulation", "game_date": dates})
    rows = []
    for scenario in ("independent", "shared_weekly_shocks"):
        hits = {method: 0 for method in ("games", "weeks", "blocks")}
        for number in range(simulations):
            if scenario == "independent":
                probability = p
            else:
                weekly = rng.choice([0.4, 0.8], size=days_per_season // 7)
                probability = np.repeat(weekly, 7 * games_per_day)
            outcomes = rng.binomial(1, probability, size=len(context))
            for method in hits:
                boot = bootstrap_means(context, outcomes, reps=bootstrap_reps,
                                       method=method, seed=SEED + number)[:, 0]
                lo, hi = _interval(boot)
                hits[method] += bool(lo <= p <= hi)
        for method, count in hits.items():
            coverage = count / simulations
            rows.append({"scenario": scenario, "method": method, "simulations": simulations,
                         "games_per_simulation": len(context), "bootstrap_reps": bootstrap_reps,
                         "true_marginal_accuracy": p, "nominal_coverage": 0.95, "covered": count,
                         "empirical_coverage": coverage,
                         "monte_carlo_se": math.sqrt(coverage * (1 - coverage) / simulations)})
    return rows


def _protocol_gaps(scores, bootstrap):
    rows = []
    for model in scores.loc[scores["experiment"] == "protocol", "model"].unique():
        relevant = bootstrap.loc[(bootstrap["experiment"] == "protocol") & (bootstrap["model"] == model)
                                 & (bootstrap["method"] == "blocks") & (bootstrap["recipe"] == "strict")]
        p1, p4 = relevant.loc[relevant["protocol"] == "P1"], relevant.loc[relevant["protocol"] == "P4"]
        joined = p1.merge(p4, on="metric", suffixes=("_p1", "_p4"))
        for record in joined.itertuples():
            rows.append({"model": model, "metric": record.metric, "p1_estimate": record.estimate_p1,
                         "p4_estimate": record.estimate_p4, "p1_minus_p4": record.estimate_p1 - record.estimate_p4,
                         "p1_lower_95": record.lower_95_p1, "p1_upper_95": record.upper_95_p1,
                         "p4_lower_95": record.lower_95_p4, "p4_upper_95": record.upper_95_p4})
    return rows


def analyze_predictions(predictions, *, hypothesis_reps=6000, summary_reps=1000, simulation_reps=200):
    """Build the analysis tables from a shared per-game prediction ledger."""
    if hypothesis_reps < 1 or summary_reps < 1 or simulation_reps < 0:
        raise ValueError("positive bootstrap replicates and nonnegative simulation count are required")
    data = _validate_predictions(predictions)
    tables = _marginals(data, summary_reps)
    paired, season_effects, ranking = _factorial(data, summary_reps)
    matched, draws = _retrospective(data)
    decisions, sensitivity = _hypotheses({**paired, **matched}, hypothesis_reps, summary_reps)
    season = data.groupby([*CONTEXT, *GAME], as_index=False)[METRICS].mean()
    groups = season.groupby([*CONTEXT, "season_id"])
    season_scores = groups[METRICS].mean().join(groups.size().rename("n_games")).reset_index()
    tables.update({
        "scores_by_season": season_scores,
        "hypotheses": pd.DataFrame(decisions),
        "hypothesis_sensitivity": pd.DataFrame(sensitivity),
        "factorial_by_season": pd.DataFrame(season_effects),
        "factorial_ranking": pd.DataFrame(ranking),
        "retrospective_draws": pd.DataFrame(draws),
        "protocol_gap": pd.DataFrame(_protocol_gaps(tables["scores"], tables["bootstrap"])),
        "dm": pd.DataFrame(_dm(data, summary_reps)),
        "simulation": pd.DataFrame(_coverage(simulation_reps, summary_reps)),
    })
    return tables
