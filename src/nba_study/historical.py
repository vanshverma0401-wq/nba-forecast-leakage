"""Separate 2004–14 replication; original frozen modules and outputs stay intact.

Run ``python -m nba_study.historical prepare`` then ``freeze --design-commit
0b12c24`` and ``score``. Acquisition and ledger checks do not fit models.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd

from .experiments import (
    ExperimentSplit, feature_columns, fit_predict, select_configuration,
)
from .features import build_features
from .games import pair_team_games
from .inference import analyze_predictions
from .ingest import _log_rows


YEARS = tuple(range(2004, 2014))
TARGET_YEARS = tuple(range(2009, 2014))
EXPECTED = {year: {2011: 990, 2012: 1229}.get(year, 1230) for year in YEARS}
DEFAULT_OUTPUT = Path("artifacts/followups/2026-12-07-historical")
SOURCES = {
    "team_logs": "https://stats.nba.com/stats/leaguegamelog",
    "schedule": "https://stats.nba.com/stats/scheduleleaguev2",
}
DOMESTIC_VENUE_CITIES = {
    "atlanta", "auburnhills", "batonrouge", "boston", "brooklyn", "charlotte", "chicago",
    "cleveland", "dallas", "denver", "detroit", "eastrutherford", "houston", "indianapolis",
    "losangeles", "memphis", "miami", "milwaukee", "minneapolis", "newark", "neworleans",
    "newyork", "newyorkcity", "norman", "oakland", "oklahomacity", "orlando", "philadelphia",
    "phoenix", "portland", "sacramento", "saltlakecity", "sanantonio", "seattle", "toronto", "washington",
}
LONDON_HISTORY = "https://www.nba.com/news/nba-london-game-2026-everything-to-know"
NEUTRAL_GAMES = {
    "0021000914": {"date": "2011-03-04", "home_id": "1610612751", "away_id": "1610612761",
                    "url": "https://www.nba.com/game/tor-vs-njn-0021000914"},
    "0021000925": {"date": "2011-03-05", "home_id": "1610612751", "away_id": "1610612761",
                    "url": "https://www.nba.com/game/tor-vs-njn-0021000925"},
    "0021200580": {"date": "2013-01-17", "home_id": "1610612765", "away_id": "1610612752",
                    "url": "https://www.nba.com/game/nyk-vs-det-0021200580"},
    "0021300579": {"date": "2014-01-16", "home_id": "1610612737", "away_id": "1610612751",
                    "url": "https://www.nba.com/game/bkn-vs-atl-0021300579"},
}
DESIGN = {
    "recorded_design_date": "2026-12-07", "cohort": "NBA_2004_05_to_2013_14",
    "training_start_year": 2004, "target_start_years": list(TARGET_YEARS),
    "expected_games": 12059, "expected_test_games": 5909,
    "seed": 42, "feature_prior_games": 2,
    "recipes": ["strict", "current", "future", "full"],
    "primary": "H1: strict logistic loss minus full-season logistic loss",
    "secondary": "H3: boosted full-season gain minus logistic full-season gain",
    "tuning": "Original strict-feature grids; latest outer training season validates older rows; shared settings across recipes",
    "inference": "Original fixed-prediction within-season circular 14-day blocks, 6,000 replicates; 95% and original 98.333% intervals; 7/28-day and equal-season sensitivities",
    "multiplicity_note": "Original conservative 98.333% interval convention retained for side-by-side replication; H1 primary, H3 secondary; no historical H2",
    "neutral_rule": "NBA ScheduleLeagueV2 isNeutral plus four source-backed London showcase classifications; preserve statistical home. Domestic temporary home bases are not reclassified merely by city.",
    "venue_metadata_limit": "Venue names/cities are source-reported historical schedule fields and can use later commercial names or regional labels. No municipality, arena-coordinate, or travel imputation is performed; this replication uses neutral classification only.",
    "global_history_url": LONDON_HISTORY,
    "london_game_sources": NEUTRAL_GAMES,
    "schedule_exceptions": {
        "2011-12": "66 games per team, 990 games; https://pr.nba.com/nba-2011-12-game-broadcast-schedules/",
        "2012-13": "1,229 games; Boston/Indiana 81 each; exclude only unplayed game 0021201214, with two null-WL, zero-minute, zero-point rows; https://pr.nba.com/pacers-celtics-game-canceled/",
        "2013_Mexico": "Canceled Mexico City game was played April 8, 2014 in Minnesota; https://www.nba.com/timberwolves/news/wolves-rescheduled-game-vs-san-antonio-set-april-8",
        "Katrina": "Hornets domestic replacement venues retain home status;https://ak-static-int.nba.com/wp-content/uploads/sites/3/2016/10/2016-17-Media-Guide-Pelicans.pdf#page=131",
    },
}


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _season_name(year):
    return f"{year}-{(year + 1) % 100:02d}"


def _read(path):
    return pd.read_csv(path, dtype={"game_id": str, "season_id": str, "home_team_id": str, "away_team_id": str}, low_memory=False)


def _request(kind, year):
    """Fetch public documented endpoints with bounded timeout, no model work."""
    if kind == "team_logs":
        from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog
        endpoint = LeagueGameLog(season=_season_name(year), season_type_all_star="Regular Season",
                                 player_or_team_abbreviation="T", league_id="00", direction="ASC", sorter="DATE", timeout=15)
    else:
        from nba_api.stats.endpoints.scheduleleaguev2 import ScheduleLeagueV2
        endpoint = ScheduleLeagueV2(season=_season_name(year), league_id="00", timeout=15)
    return endpoint.get_response().encode("utf-8"), endpoint.parameters


def _cache(output, kind, year):
    directory = output / "data" / kind / _season_name(year)
    path, manifest_path = directory / "response.json", directory / "manifest.json"
    if directory.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["sha256"] != _digest(path) or manifest["season"] != _season_name(year) or manifest["url"] != SOURCES[kind]:
            raise ValueError(f"Historical source cache mismatch: {directory}")
        return json.loads(path.read_text()), manifest
    error = None
    for attempt in range(2):
        try:
            payload, parameters = _request(kind, year)
            document = json.loads(payload)
            if kind == "team_logs":
                _log_rows(document)
            elif "leagueSchedule" not in document:
                raise ValueError("Historical schedule lacks leagueSchedule")
            break
        except Exception as exc:
            error = exc
            if attempt == 0:
                time.sleep(1)
    else:
        raise RuntimeError(f"Historical {kind} download failed for {year}: {error}") from error
    manifest = {"kind": kind, "season": _season_name(year), "url": SOURCES[kind],
                "parameters": parameters, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                "sha256": hashlib.sha256(payload).hexdigest()}
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=f".{year}-") as staging:
        staged = Path(staging)
        (staged / "response.json").write_bytes(payload)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        staged.rename(directory)
    return document, manifest


def _normalize_london(rows):
    """Fix only an ambiguous double-away marker using verified designations."""
    for game_id, evidence in NEUTRAL_GAMES.items():
        pair = [row for row in rows if row["GAME_ID"] == game_id]
        if not pair:
            continue
        home = [row for row in pair if str(row["TEAM_ID"]) == evidence["home_id"]]
        if len(pair) != 2 or len(home) != 1:
            raise ValueError(f"London game {game_id} does not reconcile with official teams")
        if all(" @ " in row["MATCHUP"] for row in pair):
            home[0]["MATCHUP"] = home[0]["MATCHUP"].replace(" @ ", " vs. ")
    return rows


def exclude_documented_cancellations(rows):
    """Exclude one verified unplayed game, never an arbitrary missing outcome."""
    canceled = [row for row in rows if row["GAME_ID"] == "0021201214"]
    if not canceled:
        return rows, []
    if (len(canceled) != 2 or {str(row["TEAM_ID"]) for row in canceled} != {"1610612738", "1610612754"}
            or any(str(row["GAME_DATE"])[:10] != "2013-04-16" or row.get("WL") is not None
                   or row.get("MIN") != 0 or row.get("PTS") != 0 for row in canceled)):
        raise ValueError("Documented cancellation rows disagree with the verified unplayed record")
    exclusions = [{**row, "exclusion_reason": "officially_canceled_not_rescheduled_unplayed",
                   "source_url": "https://pr.nba.com/pacers-celtics-game-canceled/"} for row in canceled]
    return [row for row in rows if row["GAME_ID"] != "0021201214"], exclusions


def validate_ledger(games, *, years=YEARS):
    if games.game_id.duplicated().any():
        raise ValueError("Historical game IDs must be unique")
    if set(games.season_id.astype(str)) != {f"2{y}" for y in years}:
        raise ValueError("Historical ledger has missing or extra seasons")
    records = []
    for year in years:
        frame = games.loc[games.season_id.astype(str) == f"2{year}"]
        if len(frame) != EXPECTED[year]:
            raise ValueError(f"{year}: Expected {EXPECTED[year]} games, found {len(frame)}")
        if not frame.game_id.str.startswith(f"002{year % 100:02d}").all():
            raise ValueError("Non-regular or wrong-season historical game ID")
        dates = pd.to_datetime(frame.game_date, errors="raise")
        if dates.isna().any() or dates.min() < pd.Timestamp(year=year, month=7, day=1) or dates.max() >= pd.Timestamp(year=year+1, month=7, day=1):
            raise ValueError("Historical dates fall outside the requested season")
        appearances = Counter([*frame.home_team_id.astype(str), *frame.away_team_id.astype(str)])
        expected_distribution = Counter({82: 28, 81: 2}) if year == 2012 else Counter({66 if year == 2011 else 82: 30})
        if len(appearances) != 30 or Counter(appearances.values()) != expected_distribution:
            raise ValueError(f"Historical team game counts disagree for {year}")
        if (frame.home_points == frame.away_points).any() or not ((frame.home_points > frame.away_points).astype(int) == frame.home_win).all():
            raise ValueError("Historical scores and target labels disagree")
        records.append({"season_id": f"2{year}", "season": _season_name(year), "games": len(frame),
                        "teams": len(appearances), "minimum_team_games": min(appearances.values()),
                        "maximum_team_games": max(appearances.values()), "first_date": frame.game_date.min(),
                        "last_date": frame.game_date.max()})
    return pd.DataFrame(records)


def _flag(value):
    if value in (False, 0, "0", "false", "False"):
        return False
    if value in (True, 1, "1", "true", "True"):
        return True
    raise ValueError("Historical venue record has no usable official isNeutral flag")


def attach_venue_metadata(games, schedules):
    records = {}
    for season, document in schedules.items():
        for group in document["leagueSchedule"].get("gameDates", []):
            for game in group.get("games", []):
                game_id = str(game["gameId"])
                if not game_id.startswith("002" + str(season)[-2:]):
                    continue
                if game_id in records:
                    raise ValueError(f"Duplicate historical venue ID {game_id}")
                records[game_id] = game
    result = games.copy()
    venues, cities, states, api_flags, final_flags, origins = [], [], [], [], [], []
    for row in result.itertuples(index=False):
        game = records.get(row.game_id)
        if game is None:
            raise ValueError(f"Missing historical venue metadata for {row.game_id}")
        date = pd.Timestamp(game.get("gameDateEst") or game.get("gameDate")).date().isoformat()
        if date != row.game_date:
            raise ValueError(f"Historical venue date disagreement for {row.game_id}")
        if str(game["homeTeam"]["teamId"]) != str(row.home_team_id) or str(game["awayTeam"]["teamId"]) != str(row.away_team_id):
            raise ValueError(f"Historical venue home/away disagreement for {row.game_id}")
        official = _flag(game.get("isNeutral"))
        evidence = NEUTRAL_GAMES.get(row.game_id)
        if evidence:
            if evidence["date"] != row.game_date or evidence["home_id"] != str(row.home_team_id) or evidence["away_id"] != str(row.away_team_id):
                raise ValueError(f"Curated London designation disagrees for {row.game_id}")
            if "london" not in str(game.get("arenaCity", "")).lower():
                raise ValueError(f"Expected London venue absent for {row.game_id}")
        api_flags.append(official)
        final_flags.append(int(official or bool(evidence)))
        origins.append("curated_official_London_game" if evidence else "official_schedule_isNeutral")
        venues.append(game.get("arenaName", ""))
        cities.append(game.get("arenaCity", ""))
        states.append(game.get("arenaState", ""))
    result["venue_name"], result["venue_city"] = venues, cities
    result["venue_state"] = states
    result["api_is_neutral"], result["neutral_site"] = api_flags, final_flags
    result["neutral_classification_source"] = origins
    return result


def audit_venue_inventory(games):
    """Require review of every venue city; no geocoding or location imputation."""
    rows = []
    for (city, state), group in games.groupby(["venue_city", "venue_state"], dropna=False):
        canonical = re.sub(r"[\W_]+", "", str(city).casefold())
        if canonical == "london":
            if not set(group.game_id).issubset(NEUTRAL_GAMES):
                raise ValueError("Unreviewed London game in historical venue city inventory")
            classification = "source_backed_London_showcase"
        elif canonical == "newjersey" and str(state) == "NJ":
            classification = "United_States_source_reported_region_not_municipality"
        elif canonical in DOMESTIC_VENUE_CITIES:
            classification = "United_States_or_Canada_domestic_city"
        else:
            raise ValueError(f"Unreviewed historical venue city {city!r}, state {state!r}; game IDs {group.game_id.head().tolist()}")
        rows.append({"venue_city": city, "venue_state": state, "games": len(group),
                     "neutral_games": group.neutral_site.sum(), "geographic_review": classification,
                     "game_ids_if_London": "|".join(group.game_id) if canonical == "london" else ""})
    return pd.DataFrame(rows)


def audit_schedule_only_records(games, schedules):
    observed = set(games.game_id)
    rows = []
    for season, document in schedules.items():
        for date in document["leagueSchedule"].get("gameDates", []):
            for game in date.get("games", []):
                game_id = str(game["gameId"])
                if game_id.startswith("002" + season[-2:]) and game_id not in observed:
                    rows.append({"game_id": game_id, "season_id": season,
                                 "scheduled_date": game.get("gameDateEst", ""),
                                 "schedule_status": game.get("gameStatusText", ""),
                                 "classification": "schedule_only_not_in_observed_ledger_not_scored"})
    return pd.DataFrame(rows, columns=["game_id", "season_id", "scheduled_date", "schedule_status", "classification"])


def make_historical_splits(features):
    season = features.season_id.astype(str)
    splits = []
    for year in TARGET_YEARS:
        target = f"2{year}"
        train, test = np.flatnonzero(season < target), np.flatnonzero(season == target)
        if not len(test) or not len(train):
            raise ValueError(f"Historical split lacks training/test games for {target}")
        if pd.to_datetime(features.iloc[train].game_date).max() >= pd.to_datetime(features.iloc[test].game_date).min():
            raise ValueError("Historical split violates chronological cutoff")
        splits.append(ExperimentSplit("P4", target, train, test))
    return splits


def prepare(output=DEFAULT_OUTPUT, *, years=YEARS):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    def acquire_year(year):
        logs, log_manifest = _cache(output, "team_logs", year)
        schedule, schedule_manifest = _cache(output, "schedule", year)
        rows, exclusions = exclude_documented_cancellations(_log_rows(logs))
        ledger = pair_team_games(_normalize_london(rows))
        print(f"Historical {_season_name(year)}: {len(ledger)} paired games, schedule metadata received", flush=True)
        return year, ledger, schedule, [log_manifest, schedule_manifest], exclusions
    with ThreadPoolExecutor(max_workers=2) as workers:
        acquired = list(workers.map(acquire_year, years))
    games = pd.DataFrame([row for _, ledger, _, _, _ in acquired for row in ledger]).sort_values(["game_date", "game_id"]).reset_index(drop=True)
    coverage = validate_ledger(games, years=years)
    schedules = {f"2{year}": schedule for year, _, schedule, _, _ in acquired}
    games = attach_venue_metadata(games, schedules)
    if tuple(years) == YEARS and not set(NEUTRAL_GAMES).issubset(set(games.game_id)):
        raise ValueError("Historical cohort is missing a source-backed London game")
    city_inventory = audit_venue_inventory(games)
    schedule_only = audit_schedule_only_records(games, schedules)
    exclusions = [row for _, _, _, _, records in acquired for row in records]
    city_inventory.to_csv(output / "venue_city_inventory.csv", index=False)
    schedule_only.to_csv(output / "schedule_only_records.csv", index=False)
    pd.DataFrame(exclusions).to_csv(output / "excluded_team_rows.csv", index=False)
    coverage = coverage.merge(games.groupby("season_id").agg(
        venue_matches=("venue_name", "size"), venue_names_present=("venue_name", lambda x: x.ne("").sum()),
        api_neutral_games=("api_is_neutral", "sum"), neutral_games=("neutral_site", "sum"),
        curated_London_games=("neutral_classification_source", lambda x: x.eq("curated_official_London_game").sum()),
    ).reset_index(), on="season_id", validate="one_to_one")
    features = build_features(games)
    games.to_csv(output / "games.csv.gz", index=False)
    features.to_csv(output / "features.csv.gz", index=False)
    coverage.to_csv(output / "source_coverage.csv", index=False)
    pd.DataFrame([manifest for _, _, _, manifests, _ in acquired for manifest in manifests]).to_csv(output / "data_provenance.csv", index=False)
    (output / "design.json").write_text(json.dumps(DESIGN, indent=2) + "\n")
    if tuple(years) == YEARS:
        parts = []
        for split in make_historical_splits(features):
            for role, indices in (("train", split.train_indices), ("test", split.test_indices)):
                part = features.iloc[indices][["game_id", "season_id", "game_date"]].copy()
                part["target_season_id"], part["role"] = split.season_id, role
                parts.append(part)
        pd.concat(parts, ignore_index=True).to_csv(output / "splits.csv.gz", index=False)
    print(coverage.to_string(index=False), flush=True)
    return games, coverage


def freeze(output=DEFAULT_OUTPUT, *, design_commit):
    output = Path(output)
    revision = subprocess.check_output(["git", "rev-parse", design_commit], text=True).strip()
    # The design must actually exist at the supplied, already recorded commit.
    addendum = "docs/follow-up-methods.md"
    committed = subprocess.check_output(["git", "show", f"{revision}:{addendum}"])
    if hashlib.sha256(committed).hexdigest() != _digest(addendum):
        raise ValueError("Historical design addendum differs from the supplied design commit")
    features = _read(output / "features.csv.gz")
    games = _read(output / "games.csv.gz")
    validate_ledger(games)
    coverage = _read(output / "source_coverage.csv")
    if coverage.venue_matches.sum() != 12059 or coverage.curated_London_games.sum() != 4:
        raise ValueError("Historical source/neutral coverage checks are incomplete")
    if sum(len(s.test_indices) for s in make_historical_splits(features)) != 5909:
        raise ValueError("Historical target manifest count disagrees")
    inputs = ["games.csv.gz", "features.csv.gz", "source_coverage.csv", "data_provenance.csv", "splits.csv.gz", "design.json",
              "venue_city_inventory.csv", "schedule_only_records.csv", "excluded_team_rows.csv"]
    frozen = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "design_commit": revision,
              "design_addendum_sha256": _digest(addendum), "design": DESIGN,
              "input_sha256": {name: _digest(output / name) for name in inputs},
              "code_sha256": {name: _digest(Path(__file__).with_name(name)) for name in (
                  "historical.py", "features.py", "experiments.py", "inference.py", "games.py")},
              "lockfile_sha256": _digest("uv.lock"),
              "coverage_decision": "All ledger IDs/date/home/away reconcile to official historical schedules. Four London games have API isNeutral=false and are separately classified as curated neutral showcases from official game records. Preserve domestic temporary home bases. Every source-reported city label is reviewed, including region-level New Jersey; arena names may be later commercial names, not independently verified historical arena identities. No city, arena-coordinate, or travel imputation. Observed games are unique team-log games; schedule-only records are not scored. Exclude only officially canceled unplayed game 0021201214. No travel/player extensions are part of this replication."}
    (output / "freeze.json").write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def _verify_freeze(output):
    path = output / "freeze.json"
    if not path.exists():
        raise ValueError("Historical scoring requires its own recorded freeze")
    frozen = json.loads(path.read_text())
    for name, expected in frozen["input_sha256"].items():
        if _digest(output / name) != expected:
            raise ValueError(f"Historical frozen input changed: {name}")
    for name, expected in frozen["code_sha256"].items():
        if _digest(Path(__file__).with_name(name)) != expected:
            raise ValueError(f"Historical frozen source changed: {name}")
    if _digest("uv.lock") != frozen["lockfile_sha256"]:
        raise ValueError("Historical frozen runtime changed")
    return frozen


def score(output=DEFAULT_OUTPUT):
    output = Path(output)
    frozen = _verify_freeze(output)
    features = _read(output / "features.csv.gz")
    predictions, configurations = [], []
    for split in make_historical_splits(features):
        train, target = features.iloc[split.train_indices], features.iloc[split.test_indices]
        choices = {model: select_configuration(train, model) for model in ("logistic", "boosted")}
        for model, configuration in choices.items():
            configurations.append({"season_id": split.season_id, "model": model, "configuration": json.dumps(configuration, sort_keys=True)})
        for experiment, recipes, models in (("protocol", ("strict",), ("home_rate", "elo", "logistic", "boosted")),
                                            ("factorial", DESIGN["recipes"], ("logistic", "boosted"))):
            for recipe in recipes:
                for model in models:
                    probability, metadata = fit_predict(train, target, model, feature_columns(recipe), choices.get(model))
                    rows = target[["game_id", "season_id", "game_date", "home_win"]].copy()
                    for name, value in {"experiment": experiment, "protocol": "P4", "recipe": recipe, "model": model,
                                        "seed": 42, "cohort": DESIGN["cohort"], "probability": probability,
                                        "design_commit": frozen["design_commit"], **metadata}.items():
                        rows[name] = value
                    predictions.append(rows)
        pd.concat(predictions, ignore_index=True).to_csv(output / "predictions.csv.gz", index=False)
        pd.DataFrame(configurations).to_csv(output / "configurations.csv", index=False)
        print(f"Historical {split.season_id}: scored {len(target)} games under frozen recipes", flush=True)
    return pd.concat(predictions, ignore_index=True)


def analyze(output=DEFAULT_OUTPUT):
    output = Path(output)
    _verify_freeze(output)
    predictions = _read(output / "predictions.csv.gz")
    tables = analyze_predictions(predictions, simulation_reps=0)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv", index=False)
    hypotheses = tables["hypotheses"].copy()
    hypotheses["replication_role"] = hypotheses.hypothesis.map({"H1": "primary", "H3": "secondary"})
    hypotheses.to_csv(output / "replication_hypotheses.csv", index=False)
    return tables


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "score", "analyze"))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--pilot", action="store_true", help="prepare and verify 2004–05 only, without model fits")
    parser.add_argument("--design-commit", default="0b12c24")
    options = parser.parse_args(argv)
    if options.stage == "prepare":
        prepare(options.output, years=(2004,) if options.pilot else YEARS)
    elif options.stage == "freeze":
        freeze(options.output, design_commit=options.design_commit)
    elif options.stage == "score":
        score(options.output)
    else:
        analyze(options.output)


if __name__ == "__main__":
    main()
