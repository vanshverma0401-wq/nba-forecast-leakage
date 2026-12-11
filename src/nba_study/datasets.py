"""Acquire and join the versioned inputs for the NBA study."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import requests

from nba_study.ingest import (
    ARCHIVE_HEADERS, ARCHIVE_URL, DownloadError, LOG_URL, prepare_season, write_games,
)
from nba_study.neutral import NEUTRAL_HOME_IDS


YEARS = tuple(range(2014, 2026))
GEONAMES_URL = "https://download.geonames.org/export/dump/cities15000.zip"
EXPECTED = {year: {2019: 1059, 2020: 1080}.get(year, 1230) for year in YEARS}
INTERNATIONAL = {"mexico city", "london", "paris", "berlin", "las vegas"}


def season_name(year):
    return f"{year}-{(year + 1) % 100:02d}"


def _get_season(year, data_dir):
    season = season_name(year)
    errors = []
    for source in ("nba_stats", "nba_schedule", "nba_stats"):
        try:
            result = prepare_season(season, data_dir, expected_games=EXPECTED[year],
                                    source=source, attempts=1)
            write_games(result.games, data_dir / "processed" / source / f"{season}.csv")
            print(f"{season}: {len(result.games)} games ({source})", flush=True)
            return
        except (DownloadError, ValueError, OSError) as exc:
            errors.append(f"{source}: {exc}")
    raise RuntimeError(f"{season}: {' | '.join(errors)}")


def _record(path, payload, url, **metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.with_suffix(".manifest.json").write_text(json.dumps({
        "url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "sha256": hashlib.sha256(payload).hexdigest(), **metadata,
    }, indent=2) + "\n", encoding="utf-8")


def _get_venue(year, data_dir):
    directory = data_dir / "interim" / "venue_schedule"
    path = directory / f"{year}.json"
    url = ARCHIVE_URL.format(year=year)
    try:
        payload = path.read_bytes() if path.exists() else requests.get(
            url, headers=ARCHIVE_HEADERS, timeout=(5, 12),
        )
        if isinstance(payload, requests.Response):
            payload.raise_for_status()
            payload = payload.content
        if not path.with_suffix(".manifest.json").exists():
            _record(path, payload, url, request_headers=ARCHIVE_HEADERS)
    except (requests.RequestException, OSError) as exc:
        print(f"Venue archive {year} unavailable: {exc}", flush=True)


def _get_player(year, data_dir):
    from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog

    season = season_name(year)
    path = data_dir / "raw" / "nba_players" / season / "response.json"
    try:
        if path.exists():
            if not path.with_suffix(".manifest.json").exists():
                old = json.loads((path.parent / "manifest.json").read_text())
                if old["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
                    raise ValueError("downloaded player payload failed checksum")
                path.with_suffix(".manifest.json").write_text(json.dumps({
                    **old, "url": LOG_URL, "retrieved_at_utc": old["retrieval_utc"],
                }, indent=2) + "\n", encoding="utf-8")
            return
        response = LeagueGameLog(
            season=season, season_type_all_star="Regular Season",
            player_or_team_abbreviation="P", timeout=15,
        )
        _record(path, response.get_response().encode(), LOG_URL, parameters=response.parameters)
    except (requests.RequestException, OSError, ValueError, KeyError) as exc:
        print(f"Player logs {season} unavailable: {exc}", flush=True)


def _get_boxscore(game_id, data_dir):
    from nba_api.stats.endpoints.boxscoresummaryv3 import BoxScoreSummaryV3

    path = data_dir / "interim" / "official_boxscores" / f"{game_id}.json"
    if path.with_suffix(".manifest.json").exists():
        return
    try:
        if path.exists():
            raw = path.read_bytes()
        else:
            raw = BoxScoreSummaryV3(game_id=game_id, timeout=12).get_response().encode()
        _record(path, raw, "https://stats.nba.com/stats/boxscoresummaryv3", game_id=game_id)
    except (requests.RequestException, OSError, ValueError, KeyError) as exc:
        print(f"Box score {game_id} unavailable: {exc}", flush=True)


def acquire(data_dir, *, supplementary=False):
    """Acquire team game logs first and optional public supplementary inputs."""
    with ThreadPoolExecutor(max_workers=3) as workers:
        list(workers.map(lambda year: _get_season(year, data_dir), YEARS))
        if supplementary:
            list(workers.map(lambda year: _get_venue(year, data_dir), YEARS))
            list(workers.map(lambda year: _get_player(year, data_dir), YEARS))
            list(workers.map(lambda game: _get_boxscore(game, data_dir), NEUTRAL_HOME_IDS))
    cities = data_dir / "interim" / "venue_schedule" / "geonames-cities15000.zip"
    if supplementary and not cities.with_suffix(".manifest.json").exists():
        try:
            if cities.exists():
                payload = cities.read_bytes()
            else:
                response = requests.get(GEONAMES_URL, timeout=(5, 25))
                response.raise_for_status()
                payload = response.content
            _record(cities, payload, GEONAMES_URL)
        except (requests.RequestException, OSError) as exc:
            print(f"Venue coordinates unavailable: {exc}", flush=True)


def load_games(data_dir):
    frames, provenance = [], []
    for year in YEARS:
        season = season_name(year)
        for source in ("nba_stats", "nba_schedule"):
            manifest_path = data_dir / "raw" / source / season / "manifest.json"
            if manifest_path.exists():
                result = prepare_season(season, data_dir, expected_games=EXPECTED[year], source=source)
                frame = pd.DataFrame(result.games)
                manifest = json.loads(manifest_path.read_text())
                provenance.append({
                    "season": season, "source": source, "games": len(frame),
                    "first_game": frame.game_date.min(), "last_game": frame.game_date.max(),
                    "sha256": manifest["sha256"], "url": manifest["url"],
                })
                frames.append(frame)
                break
        else:
            raise FileNotFoundError(f"No verified raw game data for {season}; run nba-draft acquire")
    games = pd.concat(frames, ignore_index=True).sort_values(["game_date", "game_id"])
    if games["game_id"].duplicated().any():
        raise ValueError("Duplicate game IDs across seasons")
    return games.reset_index(drop=True), pd.DataFrame(provenance)


def _city(name, state):
    city = str(name or "").split(",")[0].strip().casefold()
    state = str(state or "").strip().upper()
    if city in {"paris", "london", "berlin", "mexico city", "toronto"}:
        return city, {"paris": "FR", "london": "GB", "berlin": "DE", "mexico city": "MX", "toronto": "CA"}[city]
    if city in {"lake buena vista", "bay lake"}:
        return "orlando", "FL"
    if city == "new york":
        return "new york city", "NY"
    return city, state


def _venues(data_dir, games):
    venues = {}
    identity = {
        r.game_id: (r.game_date, r.home_team_id, r.away_team_id)
        for r in games.itertuples(index=False)
    }
    for path in sorted((data_dir / "interim" / "venue_schedule").glob("????.json")):
        for month in json.loads(path.read_bytes())["lscd"]:
            for game in month["mscd"]["g"]:
                gid = game["gid"]
                fields = game["gdte"], str(game["h"]["tid"]), str(game["v"]["tid"])
                if identity.get(gid) == fields and game.get("an") and game.get("ac"):
                    venues[gid] = (game["an"], *_city(game["ac"], game.get("as")))
    for path in sorted((data_dir / "interim" / "official_boxscores").glob("*.json")):
        if path.stem not in identity:
            continue
        box = json.loads(path.read_bytes())["boxScoreSummary"]
        arena = box.get("arena", {})
        if arena.get("arenaName") and arena.get("arenaCity"):
            venues[path.stem] = (arena["arenaName"], *_city(arena["arenaCity"], arena.get("arenaState")))
    return venues


def _city_coordinates(path):
    if not path.is_file():
        return {}
    candidates = {}
    with ZipFile(path) as archive, archive.open("cities15000.txt") as rows:
        for line in rows:
            parts = line.decode("utf-8").split("\t")
            names = {parts[1].casefold(), parts[2].casefold()}
            state = parts[10] if parts[8] == "US" else parts[8]
            population = int(parts[14])
            for name in names:
                key = name, state
                if population > candidates.get(key, (-1,))[0]:
                    candidates[key] = population, float(parts[4]), float(parts[5])
    return {key: value[1:] for key, value in candidates.items()}


def _distance(a, b):
    if a is None or b is None:
        return np.nan
    lat1, lon1 = np.radians(a)
    lat2, lon2 = np.radians(b)
    scalar = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return float(12742*np.arcsin(np.sqrt(np.clip(scalar, 0, 1))))


def enrich_venues(games, data_dir):
    """Join verified archive tuples and attach an exploratory city travel proxy."""
    result = games.copy()
    venues = _venues(data_dir, result)
    coords = _city_coordinates(data_dir / "interim" / "venue_schedule" / "geonames-cities15000.zip")
    previous_location, previous_season = {}, {}
    travel = {"home": [], "away": []}
    neutral, venue_names, coordinates = [], [], []
    for row in result.itertuples(index=False):
        venue, city, state = venues.get(row.game_id, ("", "", ""))
        location = coords.get((city, state))
        in_bubble = row.season_id == "22019" and "2020-07-30" <= row.game_date <= "2020-08-14"
        old_global = row.season_id == "22014" and row.game_date in {"2014-11-12", "2015-01-15"} and (
            {row.home_team, row.away_team} in ({"HOU", "MIN"}, {"NYK", "MIL"})
        )
        neutral.append(True if (in_bubble or old_global or row.game_id in NEUTRAL_HOME_IDS
                                or city in INTERNATIONAL) else (False if venue else None))
        venue_names.append(venue or None)
        coordinates.append(location is not None)
        for side in ("home", "away"):
            team = getattr(row, f"{side}_team_id")
            earlier_location = previous_location.get(team) if previous_season.get(team) == row.season_id else None
            travel[side].append(_distance(earlier_location, location))
            previous_location[team], previous_season[team] = location, row.season_id
    result["neutral_site"] = pd.array(neutral, dtype="boolean")
    result["venue_name"] = venue_names
    result["venue_coordinate_available"] = coordinates
    for side, values in travel.items():
        result[f"{side}_travel_km"] = values
    return result


def enrich_players(games, data_dir):
    """Read public historical participation and construct prior-game proxies."""
    participation = {}
    for year in YEARS:
        path = data_dir / "raw" / "nba_players" / season_name(year) / "response.json"
        if not path.is_file():
            continue
        raw = path.read_bytes()
        meta_path = path.with_suffix(".manifest.json")
        if not meta_path.exists():
            meta_path = path.parent / "manifest.json"
        if hashlib.sha256(raw).hexdigest() != json.loads(meta_path.read_text())["sha256"]:
            raise ValueError(f"Player data checksum mismatch: {path}")
        result_set = next(item for item in json.loads(raw)["resultSets"] if item["name"] == "LeagueGameLog")
        header = result_set["headers"]
        game_col, team_col, player_col, min_col = (
            header.index(name) for name in ("GAME_ID", "TEAM_ID", "PLAYER_ID", "MIN")
        )
        for record in result_set["rowSet"]:
            mins = record[min_col]
            if mins is None:
                continue
            if isinstance(mins, str) and ":" in mins:
                whole, second = mins.split(":")[:2]
                mins = float(whole) + float(second)/60
            mins = float(mins)
            if mins > 0:
                key = str(record[game_col]), str(record[team_col])
                participation.setdefault(key, {})[str(record[player_col])] = mins
    result = games.copy()
    previous = {}
    values = {f"{side}_{field}": [] for side in ("home", "away") for field in (
        "previous_players", "current_players", "previous_top8_minutes", "current_top8_minutes",
    )}
    for row in result.itertuples(index=False):
        for side in ("home", "away"):
            team = getattr(row, f"{side}_team_id")
            current = participation.get((row.game_id, team))
            prior = previous.get((row.season_id, team))
            for period, details in (("current", current), ("previous", prior)):
                values[f"{side}_{period}_players"].append(len(details) if details else np.nan)
                values[f"{side}_{period}_top8_minutes"].append(
                    sum(sorted(details.values(), reverse=True)[:8]) if details else np.nan
                )
            previous[row.season_id, team] = current
    for column, entries in values.items():
        result[column] = entries
    return result
