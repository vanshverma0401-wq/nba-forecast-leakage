"""Check interval coverage on the enrolled same-season audit calendar."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import expit, logit, ndtri

from nba_study.inference import CLIP, _interval, bootstrap_means


DESIGN_COMMIT = "92c3913"
DESIGN_FULL_COMMIT = "92c391355fca3ab1e50dba922aae4e661fbc7e62"
EXPECTED_SEASONS = {"22021": 242, "22022": 243, "22023": 237, "22024": 241, "22025": 251}
MODELS = ("logistic", "boosted")
ARMS = ("A_PAST", "B_RETROSPECTIVE", "C_MASKED")
CONTRASTS = ("retrospective_total_gain", "unmasked_feedback_gain", "masked_retrospective_gain")
COHORT_KEYS = ["season_id", "game_id", "game_date"]
BLOCK_LENGTHS = (7, 14, 28)
SIMULATION_SEED = 20261207
BOOTSTRAP_SEED = 20261208
DATASETS = 600
RESAMPLES = 1000
OBSERVED_RESAMPLES = 6000


@dataclass(frozen=True)
class Scenario:
    name: str
    game_variance: float
    week_variance: float
    team_variance: float
    trend_half_range: float = 0.0


SCENARIOS = (
    Scenario("independent", 1.00, 0.00, 0.00),
    Scenario("shared_team_week", 0.80, 0.10, 0.05),
    Scenario("stronger_shocks_with_trend", 0.60, 0.20, 0.10, 0.30),
)


@dataclass(frozen=True)
class Audit:
    calendar: pd.DataFrame
    probabilities: np.ndarray
    day_index: np.ndarray
    day_span: np.ndarray
    week_codes: np.ndarray
    home_codes: np.ndarray
    away_codes: np.ndarray
    n_weeks: int
    n_teams: int


@dataclass(frozen=True)
class Simulation:
    scenario: Scenario
    probability: np.ndarray
    cutoffs: np.ndarray
    expected: np.ndarray


def _normalize(frame, fields):
    if not set(fields).issubset(frame):
        raise ValueError(f"missing required fields: {sorted(set(fields) - set(frame))}")
    result = frame[fields].copy()
    if result.empty or result.isna().any().any():
        raise ValueError("audit inputs require complete records")
    for column in ("game_id", "season_id", "target_season", "home_team_id", "away_team_id"):
        if column in result:
            result[column] = result[column].astype(str)
    result["game_date"] = pd.to_datetime(result["game_date"], errors="raise").dt.strftime("%Y-%m-%d")
    result["home_win"] = pd.to_numeric(result["home_win"], errors="raise")
    if result["game_date"].isna().any() or not result["home_win"].isin([0, 1]).all():
        raise ValueError("audit inputs require valid dates and binary results")
    result["home_win"] = result["home_win"].astype(int)
    return result


def _factorize(first, second):
    pairs = pd.MultiIndex.from_arrays([first, second])
    codes, keys = pd.factorize(pairs, sort=True)
    return codes, len(keys)


def prepare_audit(games, enrollment, predictions):
    """Match enrolled game IDs, dates, teams and outcomes to every saved fit."""
    keys = [*COHORT_KEYS, "home_win"]
    team_keys = ["home_team_id", "away_team_id"]
    game_rows = _normalize(games, [*keys, *team_keys])
    if game_rows["game_id"].duplicated().any():
        raise ValueError("canonical ledger has duplicate game IDs")
    if "role" not in enrollment:
        raise ValueError("enrollment lacks a role field")
    target = _normalize(enrollment.loc[enrollment["role"].eq("test")], [*keys, "protocol", "target_season"])
    if (set(target["protocol"]) != set(ARMS) or target.duplicated(["protocol", "game_id"]).any()
            or not target["season_id"].eq(target["target_season"]).all()):
        raise ValueError("enrollment has invalid or duplicate test assignments")
    first = target.loc[target["protocol"].eq(ARMS[0]), keys].sort_values(COHORT_KEYS).reset_index(drop=True)
    for arm in ARMS[1:]:
        other = target.loc[target["protocol"].eq(arm), keys].sort_values(COHORT_KEYS).reset_index(drop=True)
        if not first.equals(other):
            raise ValueError("three enrollment arms must have the same game IDs, dates, and outcomes")
    calendar = first.merge(game_rows, on=keys, how="left", validate="one_to_one")
    if calendar[team_keys].isna().any().any():
        raise ValueError("canonical ledger disagrees with enrolled game IDs, dates, or results")
    if calendar["home_team_id"].eq(calendar["away_team_id"]).any():
        raise ValueError("home and away must be distinct teams in the canonical ledger")

    fits = _normalize(predictions, [*keys, "model", "protocol", "probability"])
    if set(fits["model"]) != set(MODELS) or set(fits["protocol"]) != set(ARMS):
        raise ValueError("need complete forecasts for both models and all audit arms")
    if fits.duplicated(["game_id", "model", "protocol"]).any():
        raise ValueError("duplicate forecast for an audit game/model/arm")
    if not fits.merge(first, on=keys, how="left", indicator=True)["_merge"].eq("both").all():
        raise ValueError("saved forecasts disagree with enrollment game IDs, dates, or outcomes")
    fits["probability"] = pd.to_numeric(fits["probability"], errors="raise")
    wide = fits.pivot(index=COHORT_KEYS, columns=["model", "protocol"], values="probability")
    ids = pd.MultiIndex.from_frame(calendar[COHORT_KEYS])
    align = wide.reindex(index=ids, columns=pd.MultiIndex.from_product([MODELS, ARMS]))
    if align.isna().any().any():
        raise ValueError("every enrolled game needs complete forecasts for all models and arms")
    probabilities = align.to_numpy().reshape(len(calendar), len(MODELS), len(ARMS))
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("saved probabilities must be finite and within [0, 1]")

    dates = pd.to_datetime(calendar["game_date"])
    first_date = dates.groupby(calendar["season_id"]).transform("min")
    last_date = dates.groupby(calendar["season_id"]).transform("max")
    day_index = (dates - first_date).dt.days.to_numpy()
    day_span = (last_date - first_date).dt.days.to_numpy() + 1
    week_codes, n_weeks = _factorize(calendar["season_id"], day_index // 7)
    team_codes, n_teams = _factorize(np.tile(calendar["season_id"], 2),
                                     np.concatenate((calendar["home_team_id"], calendar["away_team_id"])))
    home_codes, away_codes = np.split(team_codes, 2)
    calendar = calendar.assign(window_day=day_index, window_week=day_index // 7, window_span_days=day_span)
    return Audit(calendar, probabilities, day_index, day_span, week_codes,
                 home_codes, away_codes, n_weeks, n_teams)


def _loss_contrasts(probabilities, home_win):
    clipped = np.clip(probabilities, CLIP, 1 - CLIP)
    a, b, c = np.moveaxis(np.where(home_win, -np.log(clipped), -np.log1p(-clipped)), -1, 0)
    return np.stack((a - b, c - b, a - c), axis=-1)


def build_simulation_scenarios(audit):
    """Derive exact expected paired losses before drawing any outcomes."""
    base = np.clip(audit.probabilities[:, :, 0], CLIP, 1 - CLIP)
    win = _loss_contrasts(audit.probabilities, True)
    loss = _loss_contrasts(audit.probabilities, False)
    scenarios, rows = [], []
    for index, scenario in enumerate(SCENARIOS):
        if not np.isclose(scenario.game_variance + scenario.week_variance + 2 * scenario.team_variance, 1):
            raise ValueError(f"marginal latent variance must be one for scenario {scenario.name}")
        probability = base.copy()
        if scenario.trend_half_range:
            progress = np.divide(audit.day_index, audit.day_span - 1,
                                 out=np.full(len(base), 0.5), where=audit.day_span > 1)
            trend = scenario.trend_half_range * (2 * progress - 1)
            probability = expit(logit(base) + trend[:, None])
        expected = (loss + probability[:, :, None] * (win - loss)).mean(axis=0)
        scenarios.append(Simulation(scenario, probability, ndtri(probability), expected))
        for model_index, model in enumerate(MODELS):
            for contrast_index, contrast in enumerate(CONTRASTS):
                rows.append({"scenario": scenario.name, "scenario_index": index, "model": model,
                             "contrast": contrast, "n_games": len(base),
                             "mean_outcome_probability": probability[:, model_index].mean(),
                             "expected_gain": expected[model_index, contrast_index],
                             "game_variance": scenario.game_variance, "week_variance": scenario.week_variance,
                             "per_team_variance": scenario.team_variance, "trend_half_range": scenario.trend_half_range})
    return scenarios, pd.DataFrame(rows)


def latent_draw(audit, scenario, scenario_index, dataset_index):
    """Use a standardized game latent value, with season-keyed team and week shocks."""
    rng = np.random.default_rng(np.random.SeedSequence([SIMULATION_SEED, scenario_index, dataset_index]))
    latent = np.sqrt(scenario.game_variance) * rng.standard_normal(len(audit.calendar))
    if scenario.week_variance:
        weekly = rng.standard_normal(audit.n_weeks)
        latent += np.sqrt(scenario.week_variance) * weekly[audit.week_codes]
    if scenario.team_variance:
        team = rng.standard_normal(audit.n_teams)
        latent += np.sqrt(scenario.team_variance) * (team[audit.home_codes] - team[audit.away_codes])
    return latent


def simulate_coverage(audit, scenarios, *, datasets=DATASETS, resamples=RESAMPLES, progress=False):
    if min(datasets, resamples) < 1:
        raise ValueError("dataset and resample counts must be positive")
    n_games = len(audit.calendar)
    win = _loss_contrasts(audit.probabilities, True)
    loss = _loss_contrasts(audit.probabilities, False)
    rows = []
    for index, simulation in enumerate(scenarios):
        shape = (len(BLOCK_LENGTHS), len(MODELS), len(CONTRASTS))
        hits = np.zeros(shape, dtype=int)
        widths = np.zeros(shape)
        for dataset_index in range(datasets):
            latent = latent_draw(audit, simulation.scenario, index, dataset_index)
            outcome = latent[:, None] < simulation.cutoffs
            observed = np.where(outcome[:, :, None], win, loss).reshape(n_games, -1)
            for bi, days in enumerate(BLOCK_LENGTHS):
                samples = bootstrap_means(audit.calendar, observed, reps=resamples, method="blocks",
                                          block_days=days, seed=BOOTSTRAP_SEED + dataset_index)
                low, high = _interval(samples).reshape(2, len(MODELS), len(CONTRASTS))
                hits[bi] += (low <= simulation.expected) & (simulation.expected <= high)
                widths[bi] += high - low
        for bi, days in enumerate(BLOCK_LENGTHS):
            for mi, model in enumerate(MODELS):
                for ci, contrast in enumerate(CONTRASTS):
                    covered = int(hits[bi, mi, ci])
                    rate = covered / datasets
                    rows.append({"scenario": simulation.scenario.name, "scenario_index": index,
                                 "model": model, "contrast": contrast, "block_days": days,
                                 "n_games": n_games, "datasets": datasets, "bootstrap_resamples": resamples,
                                 "nominal_coverage": 0.95, "expected_gain": simulation.expected[mi, ci],
                                 "covered": covered, "empirical_coverage": rate,
                                 "monte_carlo_se": np.sqrt(rate * (1 - rate) / datasets),
                                 "mean_width": widths[bi, mi, ci] / datasets})
        if progress:
            print(f"Finished {simulation.scenario.name}", flush=True)
    return pd.DataFrame(rows)


def observed_sensitivity(audit, *, reps=OBSERVED_RESAMPLES):
    """Repeat the original observed contrasts at all planned block lengths."""
    outcomes = audit.calendar["home_win"].to_numpy(dtype=bool)
    observed = _loss_contrasts(audit.probabilities, outcomes[:, None, None])
    rows = []
    for season in ("all", *sorted(audit.calendar["season_id"].unique())):
        keep = np.ones(len(outcomes), dtype=bool) if season == "all" else audit.calendar["season_id"].eq(season)
        context = audit.calendar.loc[keep]
        values = observed[keep]
        means = values.mean(axis=0)
        for days in BLOCK_LENGTHS:
            samples = bootstrap_means(context, values.reshape(len(context), -1), reps=reps,
                                      method="blocks", block_days=days)
            low, high = _interval(samples).reshape(2, len(MODELS), len(CONTRASTS))
            for mi, model in enumerate(MODELS):
                for ci, contrast in enumerate(CONTRASTS):
                    rows.append({"model": model, "season_id": season, "contrast": contrast,
                                 "n_games": len(context), "estimate": means[mi, ci], "lower_95": low[mi, ci],
                                 "upper_95": high[mi, ci], "block_days": days, "bootstrap_reps": reps,
                                 "reference_block": days == 14})
    return pd.DataFrame(rows)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_verified(audit_dir, games_path):
    metadata_path = audit_dir / "metadata.json"
    enrollment_info = audit_dir / "enrollment.json"
    enrollment_path = audit_dir / "enrollment.csv.gz"
    predictions_path = audit_dir / "predictions.csv.gz"
    summary_path = audit_dir / "summary.csv"
    paths = [metadata_path, enrollment_info, enrollment_path, games_path, predictions_path, summary_path]
    digests = {str(path): _sha(path) for path in paths}
    metadata = json.loads(metadata_path.read_text())
    declared = json.loads(enrollment_info.read_text())
    if (not metadata["original_freeze_verified"] or metadata["bootstrap_block_days"] != 14
            or metadata["bootstrap_reps"] != OBSERVED_RESAMPLES):
        raise ValueError("coverage requires the verified 14-day audit")
    if (metadata["enrollment_sha256"] != digests[str(enrollment_path)]
            or declared["enrollment_sha256"] != digests[str(enrollment_path)]):
        raise ValueError("saved audit enrollment hash differs from its freeze records")
    game_hashes = [digest for name, digest in metadata["inputs_sha256"].items()
                   if Path(name).name == "games.csv.gz"]
    if game_hashes != [digests[str(games_path)]]:
        raise ValueError("canonical ledger hash differs from the audit's consumed input")
    opts = {"dtype": {key: str for key in ("game_id", "season_id", "target_season", "home_team_id", "away_team_id")},
            "float_precision": "round_trip"}
    games = pd.read_csv(games_path, **opts)
    enrollment = pd.read_csv(enrollment_path, **opts)
    predictions = pd.read_csv(predictions_path, **opts)
    if set(predictions["design_commit"]) != {metadata["design_commit"]}:
        raise ValueError("predictions disagree with the saved audit design commit")
    audit = prepare_audit(games, enrollment, predictions)
    counts = audit.calendar.groupby("season_id").size().to_dict()
    declared_counts = {str(origin["season_id"]): origin["target_games"] for origin in declared["origins"]}
    if counts != EXPECTED_SEASONS or counts != declared_counts or not np.isin(audit.day_span, [32, 33]).all():
        raise ValueError("saved calendar differs from the locked five audit windows")
    actual_bounds = [(row.season_id, row.target_block_first, row.target_block_last) for row in
                     predictions[["season_id", "target_block_first", "target_block_last"]].drop_duplicates().itertuples()]
    saved_bounds = audit.calendar.groupby("season_id")["game_date"].agg(["min", "max"])
    if set(actual_bounds) != set(saved_bounds.itertuples(name=None)):
        raise ValueError("target window dates differ from the paired forecast metadata")
    return audit, pd.read_csv(summary_path, **opts), metadata, digests


def verify_reference(observed, reference):
    """Check that the designated 14-day calculation reproduces the saved audit."""
    fields = ["estimate", "lower_95", "upper_95"]
    keys = ["season_id", "model", "contrast", "n_games", "bootstrap_reps"]
    measured = observed.loc[observed["reference_block"]].sort_values(keys).reset_index(drop=True)
    expected = reference.sort_values(keys).reset_index(drop=True)
    if not measured[keys].equals(expected[keys]):
        raise ValueError("observed sensitivity does not match the original audit summary keys")
    difference = np.max(np.abs(measured[fields].to_numpy() - expected[fields].to_numpy()))
    if difference > 1e-12:
        raise ValueError(f"original 14-day intervals changed by {difference}")
    return float(difference)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=Path("artifacts/followups/2026-12-07-same-season"))
    parser.add_argument("--games", type=Path, default=Path("artifacts/draft-v1/games.csv.gz"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("artifacts/followups/2026-12-07-short-window-coverage"))
    parser.add_argument("--design-commit", default=DESIGN_COMMIT)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("choose an empty output directory to preserve previous results")
    if args.design_commit not in {DESIGN_COMMIT, DESIGN_FULL_COMMIT}:
        parser.error(f"the coverage design is fixed at {DESIGN_COMMIT}")
    start = perf_counter()
    audit, reference, metadata, digests = _load_verified(args.audit_dir, args.games)
    simulations, targets = build_simulation_scenarios(audit)
    sensitivity = observed_sensitivity(audit, reps=metadata["bootstrap_reps"])
    difference = verify_reference(sensitivity, reference)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    targets.to_csv(args.output_dir / "simulation_targets.csv", index=False)
    audit.calendar.to_csv(args.output_dir / "target_calendar.csv", index=False)
    sensitivity.to_csv(args.output_dir / "observed_sensitivity.csv", index=False)
    coverage = simulate_coverage(audit, simulations, progress=True)
    coverage.to_csv(args.output_dir / "coverage.csv", index=False)
    details = {
        "design_commit": args.design_commit, "audit_design_commit": metadata["design_commit"],
        "input_sha256": digests, "source_sha256": _sha(Path(__file__)),
        "inference_sha256": _sha(Path(__file__).with_name("inference.py")),
        "output_sha256": {path.name: _sha(path) for path in sorted(args.output_dir.glob("*.csv"))},
        "n_games": len(audit.calendar), "observed_reference_max_absolute_difference": difference,
        "simulation_seed": SIMULATION_SEED, "first_bootstrap_seed": BOOTSTRAP_SEED,
        "datasets": DATASETS, "resamples": RESAMPLES, "block_days": BLOCK_LENGTHS,
        "observed_resamples": metadata["bootstrap_reps"],
        "weekly_anchor": "first observed date in each audit window",
        "outcome_probability": "each model's earlier-only probability, clipped for the baseline",
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(details, indent=2, sort_keys=True) + "\n")
    print(f"Saved {len(coverage)} coverage rows and {len(sensitivity)} sensitivities in {perf_counter()-start:.1f} s.")


if __name__ == "__main__":
    main()
