"""Paired scoring summaries for the timing-error follow-up in addendum A."""

from pathlib import Path

import numpy as np
import pandas as pd

from nba_study.inference import METRICS, _interval, bootstrap_means, probability_losses


GAMES = ["season_id", "game_id", "game_date", "phase"]
MODELS = ("logistic", "boosted")
PRIORS = (2, 5, 10)
RECIPES = ("strict", "stale", "target", "later_1", "later_3", "later_5", "full")
PHASES = ("early", "middle", "late")
CONTRASTS = ("same_count", "attenuation")


def _canonical_games(games):
    cols = set(GAMES)
    if not cols.issubset(games):
        raise ValueError(f"missing game fields: {sorted(cols - set(games))}")
    frame = games.copy()
    if frame[GAMES].isna().any().any():
        raise ValueError("game identifier, date, season, and phase must be present")
    frame["season_id"] = frame["season_id"].astype(str)
    frame["game_id"] = frame["game_id"].astype(str)
    frame["game_date"] = pd.to_datetime(frame["game_date"], errors="raise").dt.strftime("%Y-%m-%d")
    if frame["game_date"].isna().any() or not frame["phase"].isin(PHASES).all():
        raise ValueError("need valid game dates and original early, middle, or late phase")
    return frame


def _prediction_arrays(predictions):
    required = {"model", "recipe", "prior", "home_win", "probability", "target_weight"}
    if not required.issubset(predictions):
        raise ValueError(f"missing timing prediction fields: {sorted(required - set(predictions))}")
    frame = _canonical_games(predictions)
    if frame.empty or frame[sorted(required)].isna().any().any():
        raise ValueError("timing predictions must be complete")
    frame["prior"] = pd.to_numeric(frame["prior"], errors="raise")
    variants = {"model": MODELS, "recipe": RECIPES, "prior": PRIORS}
    for column, choices in variants.items():
        if not frame[column].isin(choices).all():
            raise ValueError(f"unexpected timing {column} outside {choices}")
    frame["prior"] = frame["prior"].astype(int)
    frame["target_weight"] = pd.to_numeric(frame["target_weight"], errors="raise")
    if not ((frame["target_weight"] > 0) & (frame["target_weight"] <= 1)).all():
        raise ValueError("target weight must be in (0, 1]")
    if frame.drop_duplicates([*GAMES, "home_win"]).duplicated("game_id").any():
        raise ValueError("timing forecasts disagree on game season, date, phase, or outcome")
    weight_records = frame[[*GAMES, "prior", "target_weight"]].drop_duplicates()
    if weight_records.duplicated(["game_id", "prior"]).any():
        raise ValueError("each game and prior require the same target weight for every fitted arm")
    if frame.duplicated(["game_id", *variants]).any():
        raise ValueError("repeated forecast for one game, model, prior, and recipe")

    frame[METRICS] = probability_losses(frame["home_win"], frame["probability"])
    wide = frame.pivot(index=GAMES, columns=["model", "prior", "recipe"], values=METRICS).sort_index()
    columns = pd.MultiIndex.from_product([METRICS, MODELS, PRIORS, RECIPES])
    wide = wide.reindex(columns=columns)
    if wide.isna().any().any():
        raise ValueError("every game requires complete forecasts for both models, all priors, and all recipes")
    weight = (weight_records.pivot(index=GAMES, columns="prior", values="target_weight")
              .reindex(index=wide.index, columns=PRIORS)
              .to_numpy())
    values = wide.to_numpy().reshape(len(wide), len(METRICS), len(MODELS), len(PRIORS), len(RECIPES))
    return wide.index.to_frame(index=False), values, weight


def _eligibility(context, reference_games):
    if reference_games is not None:
        reference = _canonical_games(reference_games)[GAMES]
        if reference.duplicated("game_id").any():
            raise ValueError("the unrestricted reference must have unique game IDs")
        attached = context.merge(reference, on=GAMES, how="left", indicator=True)
        if not attached["_merge"].eq("both").all():
            raise ValueError("eligible games must agree with the unrestricted reference dates and phases")
    else:
        reference = None

    rows = []
    seasons = reference["season_id"] if reference is not None else context["season_id"]
    for season in ("all", *sorted(seasons.unique())):
        eligible = context if season == "all" else context.loc[context["season_id"] == season]
        first = eligible["game_date"].min() if len(eligible) else None
        last = eligible["game_date"].max() if len(eligible) else None
        record = {"season_id": season, "eligible_games": len(eligible),
                  "first_eligible_date": first, "last_eligible_date": last,
                  "reference_games": None, "excluded_games": None, "eligible_fraction": None,
                  "first_reference_date": None, "last_reference_date": None}
        if reference is not None:
            full = reference if season == "all" else reference.loc[reference["season_id"] == season]
            record.update({"reference_games": len(full), "excluded_games": len(full) - len(eligible),
                           "eligible_fraction": len(eligible) / len(full),
                           "first_reference_date": full["game_date"].min(),
                           "last_reference_date": full["game_date"].max()})
        rows.append(record)
    return pd.DataFrame(rows)


def _windows(context):
    for season in ("all", *sorted(context["season_id"].unique())):
        season_mask = (np.ones(len(context), dtype=bool) if season == "all"
                       else context["season_id"].eq(season).to_numpy())
        for phase in ("all", *PHASES):
            select = season_mask if phase == "all" else season_mask & context["phase"].eq(phase).to_numpy()
            if select.any():
                yield season, phase, select


def _bounds(context, values, reps):
    """Resample every column on the same calendar dates for each draw."""
    return _interval(bootstrap_means(context, values.reshape(len(values), -1), reps=reps,
                                     method="blocks", block_days=14)).reshape(2, *values.shape[1:])


def summarize_timing(predictions, *, reference_games=None, primary_reps=6000, summary_reps=1000):
    """Score a complete matched timing ledger and return long-form paired results.

    Positive values favor the target recipe in ``same_count`` and indicate a
    smaller target-game gain at prior ten in ``attenuation``. Positive recipe
    gains indicate lower loss or higher accuracy than the same-prior strict arm.
    All intervals are ordinary 95% fixed-prediction intervals from 14-day blocks.
    """
    if min(primary_reps, summary_reps) < 1:
        raise ValueError("bootstrap resample counts must be positive")
    context, scores, weight = _prediction_arrays(predictions)
    eligibility = _eligibility(context, reference_games)

    gain = scores[..., :1] - scores[..., 1:]
    gain[:, METRICS.index("accuracy")] *= -1
    log_loss = scores[:, METRICS.index("log_loss")]
    current_gain = gain[:, METRICS.index("log_loss"), :, :, RECIPES.index("target") - 1]
    one_later = log_loss[:, :, PRIORS.index(2), RECIPES.index("later_1")]
    target = log_loss[:, :, PRIORS.index(2), RECIPES.index("target")]
    primary = np.stack((one_later - target, current_gain[:, :, 0] - current_gain[:, :, 2]), axis=-1)

    contrasts, gains, means, weights = [], [], [], []
    for season, phase, select in _windows(context):
        games = context.loc[select]
        scope = {"season_id": season, "phase": phase, "n_games": len(games)}
        observed = scores[select].mean(axis=0)
        estimated = gain[select].mean(axis=0)
        lo, hi = _bounds(games, gain[select], summary_reps)
        p_est = primary[select].mean(axis=0)
        p_lo, p_hi = _bounds(games, primary[select], primary_reps if season == phase == "all" else summary_reps)
        average_weights = weight[select].mean(axis=0)
        for mi, model in enumerate(MODELS):
            for ci, name in enumerate(CONTRASTS):
                contrasts.append({**scope, "model": model, "contrast": name, "metric": "log_loss",
                                  "estimate": p_est[mi, ci], "lower_95": p_lo[mi, ci], "upper_95": p_hi[mi, ci]})
            for pi, prior in enumerate(PRIORS):
                ti = RECIPES.index("target") - 1
                weights.append({**scope, "model": model, "prior": prior,
                                "mean_target_weight": average_weights[pi], "target_gain": estimated[0, mi, pi, ti],
                                "lower_95": lo[0, mi, pi, ti], "upper_95": hi[0, mi, pi, ti]})
                for ri, recipe in enumerate(RECIPES):
                    means.append({**scope, "model": model, "prior": prior, "recipe": recipe,
                                  **dict(zip(METRICS, observed[:, mi, pi, ri], strict=True))})
                    if recipe == "strict":
                        continue
                    for metric_i, metric in enumerate(METRICS):
                        gains.append({**scope, "model": model, "prior": prior, "recipe": recipe, "metric": metric,
                                      "estimate": estimated[metric_i, mi, pi, ri - 1],
                                      "lower_95": lo[metric_i, mi, pi, ri - 1],
                                      "upper_95": hi[metric_i, mi, pi, ri - 1]})
    return {
        "timing_contrasts": pd.DataFrame(contrasts), "timing_gains": pd.DataFrame(gains),
        "timing_scores": pd.DataFrame(means), "timing_weights": pd.DataFrame(weights),
        "timing_eligibility": eligibility,
    }


def plot_timing(tables, path):
    """Plot same-prior target inclusion gains against the mean target weight."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    estimates = tables["timing_weights"]
    estimates = estimates.loc[estimates["season_id"].eq("all") & estimates["phase"].isin(PHASES)]
    if estimates.empty:
        raise ValueError("phase estimates are required for the timing plot")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    phase_style = {"early": ("#146381", "o"), "middle": ("#AF5019", "s"), "late": ("#48612D", "D")}
    model_title = {"logistic": "Logistic regression", "boosted": "Boosted trees"}
    fig = Figure(figsize=(9.2, 4.35), facecolor="white")
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True, sharey=True)
    handles = []
    for ax, model in zip(axes, MODELS, strict=True):
        comparison = estimates.loc[estimates["model"].eq(model)]
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#AAB5BE")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D8DFE5", linewidth=0.65)
        ax.axhline(0.0, color="#74808D", linewidth=0.8, linestyle="--", zorder=0)
        ax.set_title(model_title[model], color="#13293B", fontsize=11, fontweight="bold", pad=10)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        for phase, (color, marker) in phase_style.items():
            group = comparison.loc[comparison["phase"].eq(phase)].sort_values("mean_target_weight")
            if group.empty:
                continue
            x, y = group["mean_target_weight"], group["target_gain"]
            ax.vlines(x, group["lower_95"], group["upper_95"], color=color, alpha=0.65, linewidth=1.4)
            line, = ax.plot(x, y, marker=marker, color=color, markersize=5, linewidth=1.2, label=phase.title())
            if model == MODELS[0]:
                handles.append(line)
    axes[0].set_ylabel("Log-loss reduction (nats/game)", labelpad=7)
    fig.suptitle("Target-game leakage by its weight in the aggregate", color="#13293B",
                 fontsize=15, fontweight="bold", y=0.97)
    fig.supxlabel("Mean weight of the target game's result", fontsize=10, y=0.108)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.90), ncol=3, frameon=False)
    fig.text(0.5, 0.043, "Within each phase, points from left to right use priors of 10, 5, and 2 games. "
             "Bars show paired 95% intervals.", ha="center", fontsize=8, color="#435466")
    fig.subplots_adjust(left=0.105, right=0.98, top=0.75, bottom=0.22, wspace=0.10)
    fig.savefig(path, dpi=200)
    return path
