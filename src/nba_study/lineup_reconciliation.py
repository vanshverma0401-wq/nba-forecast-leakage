"""Reconcile a saved lineup-capture baseline with official NBA finals."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from requests.exceptions import RequestException

from .draft import OUTPUT, _read_output
from .inference import probability_losses
from .pregame_live import (LOG_URL, PILOT_DIR, SCHEDULE_URL, _request, _snapshot, fixture_inventory,
                           reconcile_games, verified_outcomes, verify_pilot_artifacts)
from .pregame_replay import GAME_COLUMNS, OUTCOME_COLUMNS, load_model


def _utc(value):
    time = pd.Timestamp(value)
    if pd.isna(time) or time.tzinfo is None:
        raise ValueError("A recorded timestamp lacks an explicit timezone")
    return time.tz_convert("UTC")


def _safe_path(directory, name):
    relative = Path(name)
    root = directory.resolve()
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root):
        raise ValueError(f"Artifact path is outside its capture directory: {name}")
    return path


def _bound(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"Saved hash mismatch: {path.name}")
    return data


def verify_baseline(baseline_path, *, pilot_dir=PILOT_DIR, input_dir=OUTPUT):
    """Read the original forecast, verify its inputs, and replay its probability."""
    baseline_path, pilot_dir = Path(baseline_path), Path(pilot_dir)
    raw = baseline_path.read_bytes()
    baseline = json.loads(raw)
    forecast = _utc(baseline["forecast_utc"])
    tipoff = _utc(baseline["scheduled_tipoff_utc"])
    cutoff = _utc(baseline["cutoff_utc"])
    if cutoff != tipoff - pd.Timedelta(minutes=15) or forecast >= cutoff:
        raise ValueError("The saved baseline does not precede the locked 15-minute cutoff")
    if baseline["new_model_fits"] != 0:
        raise ValueError("The lineup baseline must use the original saved model")
    p = baseline["baseline_home_win_probability"]
    if not isinstance(p, (int, float)) or isinstance(p, bool) or not 0 <= p <= 1:
        raise ValueError("The locked baseline probability is invalid")

    capture_path = _safe_path(baseline_path.parent.parent, baseline["capture_path"])
    capture = json.loads(_bound(capture_path, baseline["capture_sha256"]))
    if capture["deadline_minutes_before_tip"] != 15 or not (
            _utc(capture["began_at_utc"]) <= _utc(capture["completed_at_utc"]) <= forecast):
        raise ValueError("The parent capture was not completed by the forecast lock")
    captured = [game for game in capture["games"] if game["game_id"] == baseline["game_id"]]
    if len(captured) != 1:
        raise ValueError("The game is missing or duplicated in the parent capture")
    game = captured[0]
    if (game["matchup"] != baseline["matchup"] or _utc(game["cutoff_utc"]) != cutoff
            or _utc(game["scheduled_tipoff_utc"]) != tipoff or game["schedule_pregame"] is not True
            or game["schedule_observed_before_cutoff"] is not True or game["both_inputs_eligible"] is not True
            or game["lineups"]["status"] != "confirmed_both" or game["injury_report"]["status"] != "complete"):
        raise ValueError("The parent capture does not establish the same eligible pregame fixture")

    sources = {}
    for name in ("schedule", "lineups", "injury_index", "injury_report"):
        receipt = capture["sources"][name]
        if _utc(receipt["retrieved_at_utc"]) > _utc(capture["completed_at_utc"]):
            raise ValueError(f"The captured {name} response arrived too late")
        sources[name] = _bound(_safe_path(capture_path.parent, receipt["filename"]), receipt["sha256"])
    injury = capture["sources"]["injury_report"]
    if any(_utc(injury[field]) >= cutoff for field in ("issued_utc", "last_modified_utc")):
        raise ValueError("The locked injury report timestamp is too late")
    logs = baseline["game_logs_source"]
    _bound(baseline_path.parent / "game_logs.json", logs["sha256"])
    if _utc(logs["retrieved_at_utc"]) > forecast:
        raise ValueError("The saved pregame history was retrieved after the baseline forecast")

    features_path = baseline_path.parent / "pregame_features.csv"
    _bound(features_path, baseline["pregame_features_sha256"])
    features = _read_output(features_path)
    if len(features) != 1:
        raise ValueError("Expected one frozen baseline feature row")
    identified = {
        "game_id": baseline["game_id"], "game_date": capture["nba_date"],
        "home_team_id": game["home_team_id"], "away_team_id": game["away_team_id"],
    }
    if any(features.iloc[0][field] != value for field, value in identified.items()):
        raise ValueError("Frozen feature identity and parent lineup fixture disagree")
    year = int(str(features.iloc[0].season_id)[1:])
    archived_inventory = fixture_inventory(json.loads(sources["schedule"]), year)
    observed = archived_inventory.loc[archived_inventory.game_id.eq(baseline["game_id"])]
    if (len(observed) != 1 or observed.iloc[0].status != 1 or observed.iloc[0].postponed
            or f"{observed.iloc[0].away_code}@{observed.iloc[0].home_code}" != baseline["matchup"]):
        raise ValueError("The official archived schedule did not show the locked game as pregame")
    ledger = features[[*GAME_COLUMNS, "neutral_site"]].assign(
        tipoff_utc=tipoff, forecast_utc=forecast, probability=p)
    if reconcile_games(ledger, archived_inventory).iloc[0].resolution != "pending":
        raise ValueError("The locked fixture identity disagrees with the archived official schedule")

    pilot = json.loads((pilot_dir / "pilot.json").read_text())
    verification = verify_pilot_artifacts(pilot_dir, input_dir=input_dir)
    if (verification["pilot_manifest_sha256"] != baseline["original_model_manifest_sha256"]
            or pilot["model_sha256"] != baseline["model_sha256"]):
        raise ValueError("The locked model or its original manifest changed")
    model = load_model(pilot_dir / "logistic.joblib")
    error = abs(float(model.predict(features)[0]) - p)
    if not np.isfinite(error) or error > 1e-12:
        raise ValueError("The saved model and features do not reproduce the locked baseline probability")
    return ledger, year, {
        "baseline_sha256": sha256(raw).hexdigest(), "model_sha256": baseline["model_sha256"],
        "original_model_manifest_sha256": baseline["original_model_manifest_sha256"],
        "capture_sha256": baseline["capture_sha256"], "pregame_features_sha256": baseline["pregame_features_sha256"],
        "pregame_game_logs_sha256": logs["sha256"], "replayed_probability_absolute_error": error,
        "cutoff_utc": cutoff.isoformat(), "matchup": baseline["matchup"],
    }


def reconcile_baseline(baseline_path, *, output_dir=None, pilot_dir=PILOT_DIR, input_dir=OUTPUT):
    baseline_path = Path(baseline_path)
    forecasts, year, verification = verify_baseline(baseline_path, pilot_dir=pilot_dir, input_dir=input_dir)
    checked = datetime.now(timezone.utc)
    destination = (Path(output_dir) if output_dir is not None
                   else baseline_path.parent / "reconciliations" / checked.strftime("%Y%m%dT%H%M%S%fZ"))
    if destination.exists():
        raise ValueError("Choose a new reconciliation run directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".lineup-reconciliation-", dir=destination.parent) as folder:
        staged = Path(folder) / "attempt"
        staged.mkdir()
        sources, errors = {}, {}
        status = forecasts[["game_id"]].assign(resolution="pending",
                                               **{column: np.nan for column in OUTCOME_COLUMNS})
        neutral_check = {}
        try:
            schedule = _request("schedule", year)
            sources["schedule"] = _snapshot(staged, "schedule", schedule, SCHEDULE_URL)
            inventory = fixture_inventory(schedule[0], year)
            status = reconcile_games(forecasts, inventory)
            neutral_check = status.attrs["neutral_site_check"]
        except (RequestException, KeyError, ValueError) as error:
            errors["schedule"] = str(error)

        if status.iloc[0].resolution == "final_awaiting_log":
            try:
                if _utc(schedule[2]) < _utc(forecasts.iloc[0].tipoff_utc):
                    raise ValueError("The final schedule was retrieved before the locked tipoff")
                logs = _request("logs", year)
                sources["logs"] = _snapshot(staged, "logs", logs, LOG_URL)
                if _utc(logs[2]) < _utc(forecasts.iloc[0].tipoff_utc):
                    raise ValueError("The logs were retrieved before the locked tipoff")
                finalists = inventory.loc[inventory.game_id.isin(forecasts.game_id)]
                official = verified_outcomes(finalists, logs[0], require_all=False)
                status = reconcile_games(forecasts, inventory, official)
            except (RequestException, KeyError, ValueError) as error:
                errors["logs"] = str(error)

        row = status.iloc[0]
        probability = float(forecasts.iloc[0].probability)
        log_loss, brier = None, None
        if row.resolution == "scored":
            loss = probability_losses([row.home_win], [probability])[0]
            log_loss, brier = float(loss[0]), float(loss[1])
        outcome_path = staged / "outcomes.csv"
        status.to_csv(outcome_path, index=False)
        summary = {
            "checked_at_utc": datetime.now(timezone.utc).isoformat(),
            "game_id": str(row.game_id), "resolution": str(row.resolution),
            "forecast_utc": _utc(forecasts.iloc[0].forecast_utc).isoformat(),
            "scheduled_tipoff_utc": _utc(forecasts.iloc[0].tipoff_utc).isoformat(),
            "baseline_home_win_probability": probability,
            **{column: int(row[column]) if row.resolution == "scored" else None for column in OUTCOME_COLUMNS},
            "log_loss": log_loss, "brier": brier, "sources": sources, "source_errors": errors,
            "neutral_site_check": neutral_check,
            "outcomes_sha256": sha256(outcome_path.read_bytes()).hexdigest(),
            "artifact_verification": verification,
            "interpretation": "Descriptive evaluation of one locked logistic baseline forecast",
        }
        (staged / "reconciliation.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        staged.rename(destination)
    return destination, summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    directory, summary = reconcile_baseline(args.baseline, output_dir=args.output_dir,
                                            pilot_dir=args.pilot_dir, input_dir=args.input_dir)
    print(f"{summary['game_id']} {summary['resolution']} ({directory})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
