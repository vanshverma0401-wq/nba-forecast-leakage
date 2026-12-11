"""Record a prospective pregame pilot and reconcile it with official finals."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from requests.exceptions import RequestException

from .draft import OUTPUT, _digest, _read_output
from .games import pair_team_games
from .inference import probability_losses
from .ingest import _log_rows
from .pregame_replay import (GAME_COLUMNS, OUTCOME_COLUMNS, fit_pregame, reference_configuration,
                             reference_inputs, replay_features, save_model, load_model)
from .features import STRICT_FEATURES


PILOT_DIR = Path("artifacts/followups/2026-12-07-prospective-pilot")
SCHEDULE_URL = "https://stats.nba.com/stats/scheduleleaguev2"
LOG_URL = "https://stats.nba.com/stats/leaguegamelog"
FIXTURE_COLUMNS = [*GAME_COLUMNS, "neutral_site", "tipoff_utc", "home_code", "away_code"]


def _saved_path(directory, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid persisted artifact path: {name}")
    return Path(directory) / relative


def _forecast_code_from_git(name, expected, root_hint):
    """Find the recorded forecast source bytes without changing the checkout."""
    try:
        root = subprocess.run(["git", "-C", str(root_hint), "rev-parse", "--show-toplevel"],
                              check=True, capture_output=True, text=True).stdout.strip()
        relative = f"src/nba_study/{name}"
        revisions = subprocess.run(["git", "-C", root, "log", "--all", "--format=%H", "--", relative],
                                   check=True, capture_output=True, text=True).stdout.splitlines()
        for revision in revisions:
            blob = subprocess.run(["git", "-C", root, "show", f"{revision}:{relative}"], capture_output=True)
            if blob.returncode == 0 and hashlib.sha256(blob.stdout).hexdigest() == expected:
                return {"source": "git", "revision": revision, "sha256": expected}
    except (OSError, subprocess.CalledProcessError):
        pass
    return None


def _verified_pilot(output_dir, input_dir, code_dir=None):
    """Check declared first-lock hashes; never create or update their baselines."""
    output_dir, input_dir = Path(output_dir), Path(input_dir)
    metadata = json.loads((output_dir / "pilot.json").read_text())
    if "forecasts.csv" not in metadata.get("output_sha256", {}):
        raise ValueError("Pilot manifest lacks its recorded forecasts.csv hash")
    checked = {}

    def check(path, expected):
        if not path.is_file() or _digest(path) != expected:
            raise ValueError(f"Persisted pilot hash mismatch: {path.name}")
        checked[str(path)] = expected

    for name, expected in metadata.get("output_sha256", {}).items():
        check(_saved_path(output_dir, name), expected)
    for name, expected in metadata.get("input_sha256", {}).items():
        check(_saved_path(input_dir, name), expected)
    if "model_sha256" in metadata:
        check(output_dir / "logistic.joblib", metadata["model_sha256"])
    forecast_time = pd.to_datetime(metadata["forecast_utc"], utc=True)
    for name, source in metadata.get("sources", {}).items():
        if "sha256" in source:
            check(_saved_path(output_dir, f"{name}.json"), source["sha256"])
        if "retrieved_at_utc" in source:
            if pd.to_datetime(source["retrieved_at_utc"], utc=True) > forecast_time:
                raise ValueError(f"Saved source {name} was retrieved after the forecast")
    recorded_code = {}
    for name, expected in metadata.get("code_sha256", {}).items():
        if Path(name).name != name or Path(name).suffix != ".py":
            raise ValueError(f"Invalid forecast code name: {name}")
        path = _saved_path(Path(code_dir) if code_dir is not None else Path(__file__).parent, name)
        archived = output_dir / "source" / name
        if path.is_file() and _digest(path) == expected:
            recorded_code[name] = {"source": "file", "path": str(path), "sha256": expected}
        elif code_dir is None and archived.is_file() and _digest(archived) == expected:
            recorded_code[name] = {"source": "archive", "path": str(archived), "sha256": expected}
        else:
            prior = _forecast_code_from_git(name, expected, output_dir) if code_dir is None else None
            if prior is None:
                raise ValueError(f"Recorded forecast code unavailable or changed: {name}")
            recorded_code[name] = prior
    forecasts = _read_output(output_dir / "forecasts.csv")
    if forecasts.game_id.duplicated().any() or len(forecasts) != metadata.get("forecasts", len(forecasts)):
        raise ValueError("Pilot forecast count or game IDs disagree with the manifest")
    issued = pd.to_datetime(forecasts.forecast_utc, utc=True)
    tipoff = pd.to_datetime(forecasts.tipoff_utc, utc=True)
    if issued.isna().any() or tipoff.isna().any() or not issued.eq(forecast_time).all() or (issued >= tipoff).any():
        raise ValueError("Pilot forecast timestamps disagree or do not precede tipoff")
    if metadata.get("role") == "early_regular_season_baseline":
        deadline = tipoff - pd.Timedelta(minutes=15)
        if (not pd.to_datetime(forecasts.cutoff_utc, utc=True).eq(deadline).all()
                or (issued >= deadline).any() or not forecasts.game_date.eq(metadata["nba_date"]).all()):
            raise ValueError("Early forecast violates its NBA date or 15-minute cutoff")
    for column, expected in (("model_sha256", metadata.get("model_sha256")),
                             ("features_sha256", metadata.get("output_sha256", {}).get("pregame_features.csv"))):
        if column in forecasts and expected is not None and not forecasts[column].eq(expected).all():
            raise ValueError(f"Forecast rows disagree on {column}")
    report = {"validated_artifact_files": len(checked), "artifact_sha256": checked,
              "forecast_code": recorded_code, "pilot_manifest_sha256": _digest(output_dir / "pilot.json"),
              "current_checker_sha256": _digest(Path(__file__)), "forecast_rows": len(forecasts),
              "neutral_site_recorded": "neutral_site" in forecasts}
    return metadata, forecasts, report


def verify_pilot_artifacts(output_dir, *, input_dir=OUTPUT, code_dir=None):
    """Read-only integrity report for every hash declared by the pilot manifest."""
    return _verified_pilot(output_dir, input_dir, code_dir)[2]


def replay_pilot_asof(output_dir, *, input_dir=OUTPUT, code_dir=None):
    """Replay the saved pilot model and saved as-of feeds; no refit or network."""
    output_dir, input_dir = Path(output_dir), Path(input_dir)
    metadata, forecasts, verification = _verified_pilot(output_dir, input_dir, code_dir)
    outputs = metadata.get("output_sha256", {})
    required = {"available_current_history.csv", "pregame_features.csv", "forecasts.csv"}
    if not required.issubset(outputs) or "model_sha256" not in metadata:
        raise ValueError("Saved-as-of replay requires recorded history, features, forecast and model hashes")
    if any("sha256" not in metadata.get("sources", {}).get(name, {}) for name in ("schedule_initial", "game_logs")):
        raise ValueError("Saved-as-of replay requires archived source hashes")
    inventory = fixture_inventory(json.loads((output_dir / "schedule_initial.json").read_text()), metadata["season_start_year"])
    prior = inventory.loc[(inventory.game_date < metadata["nba_date"]) & (inventory.status == 3) & ~inventory.postponed]
    source_history = verified_outcomes(prior, json.loads((output_dir / "game_logs.json").read_text()), require_all=True)
    history = _read_output(output_dir / "available_current_history.csv")
    columns = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    left = history[columns].sort_values("game_id").reset_index(drop=True)
    right = source_history[columns].sort_values("game_id").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
    except AssertionError as error:
        raise ValueError("Saved as-of history disagrees with its archived official feeds") from error
    if len(history) != metadata.get("current_season_completed_games", len(history)):
        raise ValueError("Saved as-of history count disagrees with the pilot manifest")
    if (pd.to_datetime(history.game_date) >= pd.Timestamp(metadata["nba_date"])).any():
        raise ValueError("Saved as-of history contains target or later NBA dates")
    historical = _read_output(input_dir / "games.csv.gz")
    played = pd.concat([historical[columns], history[columns]], ignore_index=True)
    fixtures = forecasts[[*GAME_COLUMNS, "neutral_site"]]
    rebuilt = replay_features(fixtures, played)
    saved = _read_output(output_dir / "pregame_features.csv").set_index("game_id").loc[rebuilt.game_id]
    try:
        np.testing.assert_allclose(rebuilt[STRICT_FEATURES], saved[STRICT_FEATURES], rtol=0, atol=1e-12)
    except AssertionError as error:
        raise ValueError("Saved as-of strict features do not reproduce") from error
    model = load_model(output_dir / "logistic.joblib")
    if (model.fit_cutoff != metadata["fit_cutoff"] or model.train_count != metadata["training_games"]
            or model.configuration != metadata["configuration"]):
        raise ValueError("Saved model metadata disagrees with the pilot manifest")
    probability = model.predict(rebuilt)
    original = forecasts.set_index("game_id").loc[rebuilt.game_id, "probability"].to_numpy()
    try:
        np.testing.assert_allclose(probability, original, rtol=1e-11, atol=1e-12)
    except AssertionError as error:
        raise ValueError("Saved as-of pilot probabilities do not reproduce") from error
    feature_difference = np.abs(rebuilt[STRICT_FEATURES].to_numpy(dtype=float) - saved[STRICT_FEATURES].to_numpy(dtype=float))
    return {"games": len(rebuilt), "as_of_forecast_utc": metadata["forecast_utc"],
            "current_history_games": len(history), "model_sha256": metadata["model_sha256"],
            "fit_cutoff": model.fit_cutoff, "max_feature_error": float(np.nanmax(feature_difference, initial=0)),
            "max_probability_error": float(np.max(np.abs(probability - original))),
            "network_requests": 0, "new_model_fits": 0, "artifact_verification": verification}


def replay_pilot_postfinal(output_dir, schedule_document, game_logs_document, *,
                          input_dir=OUTPUT, code_dir=None, sources=None, checked_at_utc=None):
    """Audit fresh feeds using only history IDs available at the original lock.

    This read-only check never refits. Normal reconciliation persists its report
    separately from the saved-as-of replay and retains every terminal fixture flag.
    """
    output_dir, input_dir = Path(output_dir), Path(input_dir)
    metadata, forecasts, verification = _verified_pilot(output_dir, input_dir, code_dir)
    required = {"available_current_history.csv", "pregame_features.csv", "forecasts.csv"}
    if not required.issubset(metadata.get("output_sha256", {})) or "model_sha256" not in metadata:
        raise ValueError("Post-finals replay requires locked history, features, forecasts and model hashes")
    inventory = fixture_inventory(schedule_document, metadata["season_start_year"])
    initial = reconcile_games(forecasts, inventory)
    finalists = inventory.loc[inventory.game_id.isin(initial.loc[initial.resolution == "final_awaiting_log", "game_id"])]
    finals = verified_outcomes(finalists, game_logs_document, require_all=False)
    accounting = reconcile_games(forecasts, inventory, finals)
    terminal = {"scored", "fixture_changed", "not_listed"}
    if not accounting.resolution.isin(terminal).all():
        raise ValueError("The original forecast cohort is not yet fully accounted for")

    columns = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    history = _read_output(output_dir / "available_current_history.csv")
    original_ids = sorted(history.game_id.tolist())
    cutoff = pd.Timestamp(metadata["nba_date"])
    if (history.game_id.duplicated().any() or set(original_ids) & set(forecasts.game_id)
            or not history.season_id.astype(str).eq(f"2{metadata['season_start_year']}").all()
            or (pd.to_datetime(history.game_date) >= cutoff).any()
            or len(history) != metadata.get("current_season_completed_games", len(history))):
        raise ValueError("Invalid original forecast-time availability ledger")
    fresh_rows = _log_rows(game_logs_document)
    fresh_ids = {str(row["GAME_ID"]) for row in fresh_rows}
    history_inventory = inventory.loc[inventory.game_id.isin(original_ids)]
    confirmed = history_inventory.loc[(history_inventory.status == 3) & ~history_inventory.postponed]
    log_counts = Counter(str(row["GAME_ID"]) for row in fresh_rows if row["WL"] in ("W", "L"))
    complete_log_ids = {game_id for game_id in original_ids if log_counts[game_id] == 2}
    missing = sorted(set(original_ids) - (set(confirmed.game_id) & complete_log_ids))
    report = {"checked_at_utc": checked_at_utc or datetime.now(timezone.utc).isoformat(),
              "check": "fresh_official_feed_original_availability_replay", "verified": False,
              "status": "history_unavailable" if missing else "checking",
              "as_of_forecast_utc": metadata["forecast_utc"], "history_nba_date_before": metadata["nba_date"],
              "original_history_ids": original_ids, "missing_original_history_ids": missing,
              "excluded_fresh_log_ids": sorted(fresh_ids - set(original_ids)),
              "fixture_accounting": dict(zip(accounting.game_id, accounting.resolution)),
              "valid_final_ids": sorted(accounting.loc[accounting.resolution == "scored", "game_id"]),
              "terminal_fixture_ids": sorted(accounting.loc[accounting.resolution != "scored", "game_id"]),
              "settled_outcomes_are_descriptive": True,
              "model_sha256": metadata["model_sha256"], "fit_cutoff": metadata["fit_cutoff"],
              "sources": sources or {}, "fresh_document_sha256": {
                  name: hashlib.sha256(json.dumps(document, sort_keys=True).encode()).hexdigest()
                  for name, document in (("schedule", schedule_document), ("logs", game_logs_document))},
              "artifact_verification": verification, "new_model_fits": 0,
              "history_revisions": [], "replay_rows": []}
    if missing:
        return report
    try:
        fresh_history = verified_outcomes(confirmed, game_logs_document, require_all=True)
    except ValueError as error:
        report.update(status="history_invalid", history_error=str(error))
        return report
    original = history[columns].set_index("game_id").sort_index()
    fresh = fresh_history[columns].set_index("game_id").loc[original.index]
    for game_id in original.index:
        changed = [column for column in original.columns
                   if not ((pd.isna(original.at[game_id, column]) and pd.isna(fresh.at[game_id, column]))
                           or original.at[game_id, column] == fresh.at[game_id, column])]
        if changed:
            report["history_revisions"].append({"game_id": game_id, "changed_columns": changed,
                "original": json.loads(original.loc[[game_id], changed].to_json(orient="records"))[0],
                "fresh": json.loads(fresh.loc[[game_id], changed].to_json(orient="records"))[0]})
    historical = _read_output(input_dir / "games.csv.gz")
    if (historical.season_id.astype(str) >= f"2{metadata['season_start_year']}").any():
        raise ValueError("Frozen earlier-season inputs contain the current or a later season")
    played = pd.concat([historical[columns], fresh_history[columns]], ignore_index=True)
    # The fixture is the original forecasted fixture, even if its current listing changed.
    rebuilt = replay_features(forecasts[[*GAME_COLUMNS, "neutral_site"]], played)
    saved = _read_output(output_dir / "pregame_features.csv").set_index("game_id").loc[rebuilt.game_id]
    left, right = rebuilt[STRICT_FEATURES].to_numpy(float), saved[STRICT_FEATURES].to_numpy(float)
    feature_match = bool(np.array_equal(left, right, equal_nan=True))
    feature_within_tolerance = bool(np.isclose(left, right, rtol=0, atol=1e-12, equal_nan=True).all())
    model = load_model(output_dir / "logistic.joblib")
    if (model.fit_cutoff != metadata["fit_cutoff"] or model.train_count != metadata["training_games"]
            or model.configuration != metadata["configuration"]):
        raise ValueError("Saved model metadata disagrees with the pilot manifest")
    probability = np.asarray(model.predict(rebuilt), dtype=float)
    locked_probability = forecasts.set_index("game_id").loc[rebuilt.game_id, "probability"].to_numpy(float)
    probability_match = bool(np.isclose(probability, locked_probability, rtol=1e-11, atol=1e-12).all())
    result_rows = rebuilt.assign(probability=probability, locked_probability=locked_probability)
    report.update(status="matched" if feature_match and probability_match else "replay_changed",
                  verified=feature_match and probability_match,
                  strict_features_equal_exactly=feature_match,
                  strict_features_within_tolerance=feature_within_tolerance,
                  strict_features_reproduce=feature_match, probabilities_reproduce=probability_match,
                  feature_nan_pattern_equal=bool(np.array_equal(np.isnan(left), np.isnan(right))),
                  max_feature_error=float(np.nanmax(np.abs(left - right), initial=0)),
                  max_probability_error=float(np.max(np.abs(probability - locked_probability), initial=0)),
                  feature_absolute_tolerance=1e-12, probability_absolute_tolerance=1e-12,
                  probability_relative_tolerance=1e-11,
                  revisions_alter_replay=bool(report["history_revisions"]) and not (feature_match and probability_match),
                  replay_rows=json.loads(result_rows.to_json(orient="records", double_precision=15)))
    return report


def _neutral_flag(value):
    if pd.isna(value):
        return None
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "1"):
            return True
        if normalized in ("false", "0"):
            return False
    elif value in (False, True, 0, 1):
        return bool(value)
    raise ValueError("neutral_site must be boolean or 0/1 when recorded")


def fixture_inventory(document, year):
    schedule = document["leagueSchedule"]
    if schedule["seasonYear"] != f"{year}-{(year + 1) % 100:02d}":
        raise ValueError("The NBA schedule response has the wrong season")
    records = []
    for group in schedule["gameDates"]:
        for game in group["games"]:
            game_id = str(game["gameId"])
            if not game_id.startswith(f"002{year % 100:02d}"):
                continue
            home, away = game["homeTeam"], game["awayTeam"]
            if not home.get("teamId") or not away.get("teamId"):
                continue
            records.append({"game_id": game_id, "season_id": f"2{year}",
                            "game_date": str(game["gameDateEst"])[:10],
                            "tipoff_utc": game["gameDateTimeUTC"],
                            "home_team_id": str(home["teamId"]), "away_team_id": str(away["teamId"]),
                            "home_code": home["teamTricode"], "away_code": away["teamTricode"],
                            "neutral_site": game["isNeutral"], "status": int(game["gameStatus"]),
                            "postponed": game.get("postponedStatus") not in (None, "", "A", "N")})
    frame = pd.DataFrame(records)
    if frame.empty or frame.game_id.duplicated().any():
        raise ValueError("The NBA schedule needs unique regular-season game IDs")
    if pd.to_datetime(frame.game_date, format="%Y-%m-%d").isna().any():
        raise ValueError("The NBA schedule needs valid game dates")
    frame["tipoff_utc"] = pd.to_datetime(frame.tipoff_utc, utc=True, errors="coerce")
    return frame.sort_values(["game_date", "tipoff_utc", "game_id"]).reset_index(drop=True)


def pending_forecasts(inventory, observed_at, *, nba_date=None):
    upcoming = inventory.loc[(inventory.status == 1) & ~inventory.postponed
                             & (inventory.tipoff_utc > observed_at)]
    selected_date = nba_date or upcoming.game_date.min()
    fixtures = upcoming.loc[upcoming.game_date == selected_date, FIXTURE_COLUMNS]
    if fixtures.empty:
        raise ValueError("No verified future regular-season fixtures for the requested NBA date")
    return fixtures.copy()


def verified_outcomes(inventory, document, *, require_all):
    columns = [*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]
    if inventory.empty:
        return pd.DataFrame(columns=columns)
    wanted = set(inventory.game_id)
    game_rows = defaultdict(list)
    for row in _log_rows(document):
        if row["GAME_ID"] in wanted and row["WL"] in ("W", "L"):
            game_rows[row["GAME_ID"]].append(row)
    neutral_homes = inventory.loc[inventory.neutral_site.eq(True)].set_index("game_id").home_team_id.to_dict()
    rows, resolved = [], []
    for game_id, pair in game_rows.items():
        if len(pair) == 1 and not require_all:
            continue
        rows.extend(pair)
        if game_id not in neutral_homes or len(pair) != 2 or any(" @ " not in row["MATCHUP"] for row in pair):
            continue
        home = [row for row in pair if str(row["TEAM_ID"]) == neutral_homes[game_id]]
        if len(home) != 1:
            raise ValueError(f"Neutral game {game_id} lacks its schedule-designated home team")
        home[0]["MATCHUP"] = home[0]["MATCHUP"].replace(" @ ", " vs. ", 1)
        resolved.append(game_id)
    paired = pd.DataFrame(pair_team_games(rows)) if rows else pd.DataFrame(columns=columns[:-1])
    if require_all and set(paired.game_id) != wanted:
        raise ValueError(f"NBA game logs have not yet confirmed {len(wanted - set(paired.game_id))} scheduled finals")
    verified = paired.merge(inventory[[*GAME_COLUMNS, "neutral_site"]], on=list(GAME_COLUMNS),
                            how="inner", validate="one_to_one")
    if len(verified) != len(paired):
        raise ValueError("An official outcome disagrees with the designated schedule date or teams")
    result = verified[columns]
    result.attrs["schedule_resolved_neutral_ids"] = sorted(resolved)
    return result


def reconcile_games(forecasts, inventory, outcomes=None):
    if outcomes is None:
        outcomes = pd.DataFrame(columns=["game_id", *OUTCOME_COLUMNS])
    if forecasts.game_id.duplicated().any():
        raise ValueError("The forecast ledger contains duplicate game IDs")
    ledger = forecasts[[*GAME_COLUMNS, "tipoff_utc", "forecast_utc"]].copy()
    ledger["tipoff_utc"] = pd.to_datetime(ledger.tipoff_utc, utc=True)
    ledger["forecast_utc"] = pd.to_datetime(ledger.forecast_utc, utc=True)
    if ledger[["tipoff_utc", "forecast_utc"]].isna().any().any() or (ledger.forecast_utc >= ledger.tipoff_utc).any():
        raise ValueError("Forecast timestamps must precede their scheduled tipoff")
    verified = ledger.merge(inventory[[*GAME_COLUMNS, "tipoff_utc", "postponed", "status"]],
                            on="game_id", how="left", suffixes=("", "_current"), validate="one_to_one")
    same = (verified[[name for name in (*GAME_COLUMNS[1:], "tipoff_utc")]].to_numpy(dtype=object)
            == verified[[f"{name}_current" for name in (*GAME_COLUMNS[1:], "tipoff_utc")]].to_numpy(dtype=object)).all(axis=1)
    neutral_check = {"policy": "not_recorded_in_legacy_input", "compared_rows": 0}
    if "neutral_site" in forecasts and "neutral_site" in inventory:
        original_neutral = forecasts.set_index("game_id").neutral_site.map(_neutral_flag)
        current_neutral = inventory.set_index("game_id").neutral_site.map(_neutral_flag)
        original_flags = verified.game_id.map(original_neutral)
        current_flags = verified.game_id.map(current_neutral)
        recorded = original_flags.notna()
        neutral_same = ~recorded | (current_flags.notna() & original_flags.eq(current_flags))
        same &= neutral_same.to_numpy(dtype=bool)
        neutral_check = {"policy": "compare_when_recorded", "compared_rows": int(recorded.sum()),
                         "changed_or_unverified_rows": int((recorded & ~neutral_same).sum())}
    verified = verified.merge(outcomes[["game_id", *OUTCOME_COLUMNS]], on="game_id", how="left", validate="one_to_one")
    verified["resolution"] = np.select([verified.status.isna(), ~same | verified.postponed.eq(True),
                                        verified.status.ne(3), verified.home_win.isna()],
                                       ["not_listed", "fixture_changed", "pending", "final_awaiting_log"], default="scored")
    verified.loc[verified.resolution != "scored", list(OUTCOME_COLUMNS)] = np.nan
    result = verified[["game_id", "resolution", *OUTCOME_COLUMNS]].copy()
    result.attrs["neutral_site_check"] = neutral_check
    return result


def _request(kind, year):
    from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog
    from nba_api.stats.endpoints.scheduleleaguev2 import ScheduleLeagueV2

    options = {"season": f"{year}-{(year + 1) % 100:02d}", "league_id": "00", "timeout": 20}
    for attempt in range(2):
        try:
            if kind == "schedule":
                endpoint = ScheduleLeagueV2(**options)
            else:
                endpoint = LeagueGameLog(**options, season_type_all_star="Regular Season",
                                         player_or_team_abbreviation="T")
            content = endpoint.get_response().encode()
            return json.loads(content), content, datetime.now(timezone.utc).isoformat(), endpoint.parameters
        except (RequestException, ValueError):
            if attempt == 1:
                raise


def _snapshot(directory, name, response, url):
    _, content, capture_time, parameters = response
    path = directory / f"{name}.json"
    path.write_bytes(content)
    return {"url": url, "parameters": parameters, "retrieved_at_utc": capture_time, "sha256": _digest(path)}


def forecast_pilot(input_dir, output_dir, year, *, nba_date=None, frozen_pilot=None, game_ids=None):
    """Archive one prospective batch, optionally using a previously verified fit."""
    if output_dir.exists():
        raise ValueError("Choose a new prospective pilot directory")
    lead = pd.Timedelta(minutes=15 if frozen_pilot is not None else 0)

    def select(fixtures, day):
        target = pending_forecasts(fixtures, pd.Timestamp.now(tz="UTC") + lead, nba_date=day)
        if game_ids is not None:
            target = target.loc[target.game_id.isin(game_ids)].copy()
            if target.empty or set(target.game_id) != set(game_ids):
                raise ValueError("Requested games changed or reached the forecast cutoff")
        return target

    with ThreadPoolExecutor(max_workers=2) as pool:
        schedule_request = pool.submit(_request, "schedule", year)
        logs_request = pool.submit(_request, "logs", year)
        schedule, logs = schedule_request.result(), logs_request.result()
    inventory = fixture_inventory(schedule[0], year)
    target = select(inventory, nba_date)
    day = target.game_date.iloc[0]
    prior = inventory.loc[inventory.game_date < day]
    confirmed_finals = prior.loc[(prior.status == 3) & ~prior.postponed]
    current_history = verified_outcomes(confirmed_finals, logs[0], require_all=True)
    eligible_pending = prior.loc[(prior.status != 3) & ~prior.postponed]
    target_teams = set(target.home_team_id) | set(target.away_team_id)
    if eligible_pending.home_team_id.isin(target_teams).any() or eligible_pending.away_team_id.isin(target_teams).any():
        raise ValueError("Wait for earlier games involving the target teams to be confirmed final")
    games, features, reference = reference_inputs(input_dir)
    if features.season_id.max() != f"2{year - 1}":
        raise ValueError("The pilot needs a frozen ledger through the previous NBA season")
    historical = games[[*GAME_COLUMNS, *OUTCOME_COLUMNS, "neutral_site"]]
    played = pd.concat([historical, current_history], ignore_index=True)
    rebuilt = replay_features(target[[*GAME_COLUMNS, "neutral_site"]], played)
    if frozen_pilot is None:
        bundle = fit_pregame(features, "logistic", reference_configuration(reference, "logistic"), first_forecast_date=day)
    else:
        original, _, proof = _verified_pilot(frozen_pilot, input_dir)
        bundle = load_model(frozen_pilot / "logistic.joblib")
        if bundle.model != "logistic" or original["season_start_year"] != year:
            raise ValueError("The frozen logistic model must belong to this forecast season")
    probability = pd.Series(bundle.predict(rebuilt), index=rebuilt.game_id)
    if not probability.between(0, 1).all():
        raise ValueError("Invalid forecast probability")
    confirmation = _request("schedule", year)
    fresh = fixture_inventory(confirmation[0], year)
    latest = select(fresh, day)
    pd.testing.assert_frame_equal(target.reset_index(drop=True), latest.reset_index(drop=True))

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent, prefix=".prospective-") as directory:
        staged = Path(directory) / "pilot"
        staged.mkdir()
        sources = {
            "schedule_initial": _snapshot(staged, "schedule_initial", schedule, SCHEDULE_URL),
            "schedule_confirmation": _snapshot(staged, "schedule_confirmation", confirmation, SCHEDULE_URL),
            "game_logs": _snapshot(staged, "game_logs", logs, LOG_URL),
        }
        rebuilt.to_csv(staged / "pregame_features.csv", index=False)
        current_history.to_csv(staged / "available_current_history.csv", index=False)
        if frozen_pilot is None:
            save_model(bundle, staged / "logistic.joblib")
        else:
            shutil.copyfile(frozen_pilot / "logistic.joblib", staged / "logistic.joblib")
            if _digest(staged / "logistic.joblib") != original["model_sha256"]:
                raise ValueError("The original logistic model changed during forecast preparation")
        timestamp = pd.Timestamp.now(tz="UTC")
        if (timestamp >= latest.tipoff_utc - lead).any():
            raise ValueError("A fixture reached its forecast deadline during preparation")
        model_hash = _digest(staged / "logistic.joblib")
        feature_hash = _digest(staged / "pregame_features.csv")
        ledger = latest.assign(forecast_utc=timestamp.isoformat(), model="logistic",
                               probability=latest.game_id.map(probability), model_sha256=model_hash,
                               features_sha256=feature_hash)
        if frozen_pilot is not None:
            ledger["cutoff_utc"] = latest.tipoff_utc - lead
        ledger.to_csv(staged / "forecasts.csv", index=False)
        metadata = {"season_start_year": year, "forecast_utc": timestamp.isoformat(),
                    "nba_date": day, "forecasts": len(ledger), "model_sha256": model_hash,
                    "fit_cutoff": bundle.fit_cutoff, "configuration": bundle.configuration,
                    "training_games": bundle.train_count,
                    "code_sha256": {name: _digest(Path(__file__).with_name(name)) for name in
                                    ("pregame_live.py", "pregame_replay.py", "experiments.py")},
                    "history_policy": "Strictly earlier NBA dates with finals confirmed by both official feeds",
                    "schedule_resolved_neutral_ids": current_history.attrs.get("schedule_resolved_neutral_ids", []),
                    "prior_schedule_games_awaiting_final": eligible_pending.game_id.tolist(),
                    "current_season_completed_games": len(current_history), "sources": sources,
                    "input_sha256": {name: _digest(input_dir / name) for name in
                                     ("games.csv.gz", "features.csv.gz", "predictions_final.csv.gz", "freeze.json")},
                    "output_sha256": {name: _digest(staged / name) for name in
                                      ("forecasts.csv", "pregame_features.csv", "available_current_history.csv")}}
        if frozen_pilot is not None:
            metadata.update(role="early_regular_season_baseline", new_model_fits=0,
                            original_model_manifest_sha256=proof["pilot_manifest_sha256"])
            archive = staged / "source"
            archive.mkdir()
            for name in metadata["code_sha256"]:
                shutil.copyfile(Path(__file__).with_name(name), archive / name)
        (staged / "pilot.json").write_text(json.dumps(metadata, indent=2) + "\n")
        if frozen_pilot is not None:
            replay_pilot_asof(staged, input_dir=input_dir, code_dir=archive)
            if (pd.Timestamp.now(tz="UTC") >= ledger.cutoff_utc).any():
                raise ValueError("The verified forecast batch reached its cutoff before saving")
        staged.rename(output_dir)
    print(f"Recorded {len(ledger)} timestamped NBA forecasts for {day} in {output_dir}.")


def resolve_pilot(output_dir, *, input_dir=OUTPUT, code_dir=None):
    output_dir = Path(output_dir)
    metadata, forecast, verification = _verified_pilot(output_dir, input_dir, code_dir)
    year = metadata["season_start_year"]
    schedule = _request("schedule", year)
    inventory = fixture_inventory(schedule[0], year)
    status = reconcile_games(forecast, inventory)
    final_ids = status.loc[status.resolution == "final_awaiting_log", "game_id"]
    logs = None
    terminal = {"scored", "fixture_changed", "not_listed"}
    last_original_tipoff = pd.to_datetime(forecast.tipoff_utc, utc=True).max()
    window_elapsed = pd.to_datetime(schedule[2], utc=True) > last_original_tipoff
    if not final_ids.empty or (window_elapsed and status.resolution.isin(terminal).all()):
        logs = _request("logs", year)
        finalists = inventory.loc[inventory.game_id.isin(final_ids)]
        outcomes = verified_outcomes(finalists, logs[0], require_all=False)
        status = reconcile_games(forecast, inventory, outcomes)
    checked_at = datetime.now(timezone.utc)
    directory = output_dir / "reconciliations" / checked_at.strftime("%Y%m%dT%H%M%S%fZ")
    directory.mkdir(parents=True)
    sources = {"schedule": _snapshot(directory, "schedule", schedule, SCHEDULE_URL)}
    if logs:
        sources["logs"] = _snapshot(directory, "logs", logs, LOG_URL)
    status.to_csv(directory / "outcomes.csv", index=False)
    scored = status.loc[status.resolution == "scored"].merge(forecast[["game_id", "probability"]], on="game_id")
    if len(scored):
        metrics = dict(zip(("log_loss", "brier", "accuracy"),
                           probability_losses(scored.home_win, scored.probability).mean(axis=0)))
    else:
        metrics = {}
    summary = {"checked_at_utc": checked_at.isoformat(), "counts": status.resolution.value_counts().to_dict(),
               "metrics_on_scored_games": metrics, "sources": sources,
               "metrics_interpretation": "Descriptive settled pilot outcomes; no performance inference",
               "artifact_verification": verification, "neutral_site_check": status.attrs["neutral_site_check"]}
    fresh_closeout = window_elapsed and logs is not None and pd.to_datetime(logs[2], utc=True) > last_original_tipoff
    if status.resolution.isin(terminal).all() and fresh_closeout:
        try:
            postfinal = replay_pilot_postfinal(output_dir, schedule[0], logs[0], input_dir=input_dir,
                                              code_dir=code_dir, sources=sources,
                                              checked_at_utc=checked_at.isoformat())
        except (ValueError, KeyError) as error:
            postfinal = {"check": "fresh_official_feed_original_availability_replay",
                         "status": "validation_failed", "verified": False,
                         "error_type": type(error).__name__, "error": str(error),
                         "sources": sources, "artifact_verification": verification,
                         "checked_at_utc": checked_at.isoformat()}
        path = directory / "postfinal_replay.json"
        path.write_text(json.dumps(postfinal, indent=2) + "\n")
        summary["postfinal_replay"] = {"path": path.name, "sha256": _digest(path),
                                       "status": postfinal["status"], "verified": postfinal["verified"]}
    else:
        summary["postfinal_replay"] = {"status": "not_ready", "reason":
            "original_tipoff_window_not_elapsed" if not window_elapsed else "original_cohort_or_fresh_logs_incomplete",
            "last_original_tipoff_utc": last_original_tipoff.isoformat(), "unresolved_ids":
            sorted(status.loc[~status.resolution.isin(terminal), "game_id"])}
    (directory / "reconciliation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Verified pilot ledger: {summary['counts']}. Reconciliation: {directory}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("forecast", "reconcile", "verify", "replay"))
    parser.add_argument("--input-dir", type=Path, default=OUTPUT)
    parser.add_argument("--output-dir", type=Path, default=PILOT_DIR)
    parser.add_argument("--season-year", type=int, default=2026)
    parser.add_argument("--nba-date")
    args = parser.parse_args(argv)
    if args.stage == "forecast":
        forecast_pilot(args.input_dir, args.output_dir, args.season_year, nba_date=args.nba_date)
    elif args.stage == "reconcile":
        resolve_pilot(args.output_dir, input_dir=args.input_dir)
    elif args.stage == "verify":
        print(json.dumps(verify_pilot_artifacts(args.output_dir, input_dir=args.input_dir), indent=2))
    else:
        print(json.dumps(replay_pilot_asof(args.output_dir, input_dir=args.input_dir), indent=2))


if __name__ == "__main__":
    main()
