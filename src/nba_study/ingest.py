"""Download and validate a season, then write one game per CSV row."""

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import sleep as wait

import requests

from nba_study.games import pair_team_games
from nba_study.neutral import normalize_neutral_matchups


PILOT_SEASON = "2018-19"
PILOT_GAMES = 1_230
LOG_URL = "https://stats.nba.com/stats/leaguegamelog"
ARCHIVE_URL = "https://data.nba.com/data/10s/v2015/json/mobile_teams/nba/{year}/league/00_full_schedule.json"
ARCHIVE_HEADERS = {"Accept": "application/json", "User-Agent": "nba-evaluation-study/0.1"}


class DownloadError(RuntimeError):
    """The upstream source could not be reached successfully."""


@dataclass(frozen=True)
class SeasonResult:
    games: list[dict]
    raw_path: Path
    manifest_path: Path
    cache_hit: bool


def _season_year(season):
    if re.fullmatch(r"20\d{2}-\d{2}", season):
        year = int(season[:4])
        if int(season[-2:]) == (year + 1) % 100:
            return year
    raise ValueError(f"invalid season {season!r}; expected a season like 2018-19")


def _source_details(source, season):
    year = _season_year(season)
    if source == "nba_stats":
        return LOG_URL, {
            "LeagueID": "00", "Season": season, "SeasonType": "Regular Season",
            "PlayerOrTeam": "T", "Counter": 0, "Direction": "ASC", "Sorter": "DATE",
            "DateFrom": "", "DateTo": "",
        }, {"nba-api": version("nba-api")}
    if source == "nba_schedule":
        return ARCHIVE_URL.format(year=year), {}, {"requests": version("requests")}
    raise ValueError(f"unknown source {source!r}")


def _fetch_payload(source, season, url):
    try:
        if source == "nba_stats":
            from nba_api.stats.endpoints.leaguegamelog import LeagueGameLog

            log = LeagueGameLog(
                season=season, season_type_all_star="Regular Season", league_id="00",
                player_or_team_abbreviation="T", direction="ASC", sorter="DATE", timeout=12,
            )
            return log.get_response().encode("utf-8")
        response = requests.get(url, headers=ARCHIVE_HEADERS, timeout=(5, 12))
        response.raise_for_status()
        return response.content
    except requests.RequestException as error:
        raise DownloadError(f"{source}: {error}") from error


def _retry(fetch, attempts, sleep):
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    for attempt in range(attempts):
        try:
            return fetch()
        except DownloadError as error:
            if attempt + 1 == attempts:
                raise DownloadError(f"download failed after {attempts} attempts: {error}") from error
            sleep(2 ** attempt)


def _log_rows(document):
    logs = [item for item in document["resultSets"] if item["name"] == "LeagueGameLog"]
    if len(logs) != 1:
        raise ValueError("expected exactly one LeagueGameLog result set")
    headers = logs[0]["headers"]
    if len(set(headers)) != len(headers):
        raise ValueError("duplicate LeagueGameLog column names")
    return [dict(zip(headers, row, strict=True)) for row in logs[0]["rowSet"]]


def _schedule_rows(document, year):
    rows = []
    regular_prefix = f"002{year % 100:02d}"
    for month in document["lscd"]:
        for game in month["mscd"]["g"]:
            game_id = game["gid"]
            if not game_id.startswith(regular_prefix):
                continue
            if str(game["st"]) != "3":
                raise ValueError(f"game {game_id} is not final")
            home, away = game["h"], game["v"]
            home_points, away_points = int(home["s"]), int(away["s"])
            common = {"GAME_ID": game_id, "GAME_DATE": game["gdte"], "SEASON_ID": f"2{year}"}
            for team, opponent, separator, won in (
                (home, away, " vs. ", home_points > away_points),
                (away, home, " @ ", away_points > home_points),
            ):
                rows.append({
                    **common, "TEAM_ID": team["tid"], "TEAM_ABBREVIATION": team["ta"],
                    "MATCHUP": f"{team['ta']}{separator}{opponent['ta']}",
                    "WL": "W" if won else "L", "PTS": team["s"],
                })
    return rows


def _validate(payload, source, season, expected_games):
    year = _season_year(season)
    try:
        document = json.loads(payload)
        rows = (normalize_neutral_matchups(_log_rows(document)) if source == "nba_stats"
                else _schedule_rows(document, year))
        games = pair_team_games(rows)
    except (KeyError, ValueError, TypeError, AttributeError) as error:
        raise ValueError(f"invalid {source} payload for {season}: {error}") from error
    if any(game["season_id"] != f"2{year}" for game in games):
        raise ValueError(f"{source} contains games outside the requested regular season {season}")
    if len(games) != expected_games:
        raise ValueError(f"{season}: expected {expected_games} games, found {len(games)}")
    if season == PILOT_SEASON and expected_games == PILOT_GAMES:
        appearances = Counter(row["TEAM_ID"] for row in rows)
        if len(appearances) != 30 or set(appearances.values()) != {82}:
            raise ValueError("2018-19 should have 30 teams with 82 games each")
    return rows, games


def prepare_season(season, data_dir, *, expected_games, source="nba_stats", fetch=None,
                   attempts=3, sleep=wait):
    """Validate the entire season before publishing an immutable local cache."""
    if expected_games < 1:
        raise ValueError("expected_games must be positive")
    url, parameters, software = _source_details(source, season)
    cache = data_dir / "raw" / source / season
    raw_path = cache / "response.json"
    manifest_path = cache / "manifest.json"

    def read_cache():
        try:
            raw = raw_path.read_bytes()
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"unreadable cache at {cache}: {error}") from error
        if not isinstance(manifest, dict):
            raise ValueError(f"expected a JSON object in cache manifest {manifest_path}")
        if manifest.get("sha256") != hashlib.sha256(raw).hexdigest():
            raise ValueError(f"checksum mismatch in {raw_path}")
        if (manifest.get("source"), manifest.get("season"), manifest.get("url"), manifest.get("parameters")) != (
            source, season, url, parameters,
        ):
            raise ValueError(f"source details do not match the cache manifest at {manifest_path}")
        rows, games = _validate(raw, source, season, expected_games)
        if (manifest.get("team_row_count"), manifest.get("game_count")) != (len(rows), len(games)):
            raise ValueError(f"row counts do not match the cache manifest at {manifest_path}")
        return SeasonResult(games, raw_path, manifest_path, cache_hit=True)

    if cache.exists():
        return read_cache()

    raw = _retry(fetch or (lambda: _fetch_payload(source, season, url)), attempts, sleep)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    rows, games = _validate(raw, source, season, expected_games)
    manifest = {
        "season": season, "source": source, "url": url, "parameters": parameters,
        "retrieved_at_utc": retrieved_at, "software": software,
        "sha256": hashlib.sha256(raw).hexdigest(), "team_row_count": len(rows),
        "game_count": len(games),
    }
    if source == "nba_schedule":
        manifest["request_headers"] = ARCHIVE_HEADERS
    cache.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache.parent, prefix=f".{season}-") as staging:
        staged = Path(staging)
        (staged / raw_path.name).write_bytes(raw)
        (staged / manifest_path.name).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        try:
            staged.rename(cache)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not cache.is_dir():
                raise
            return read_cache()
    return SeasonResult(games, raw_path, manifest_path, cache_hit=False)


def write_games(games, path):
    """Replace the derived game table only after writing a complete CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", newline="", delete=False)
    staged = Path(temporary.name)
    try:
        with temporary:
            writer = csv.DictWriter(temporary, fieldnames=list(games[0]))
            writer.writeheader()
            writer.writerows(games)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("season", nargs="?", default=PILOT_SEASON)
    parser.add_argument("--source", choices=("nba_stats", "nba_schedule"), default="nba_stats")
    parser.add_argument("--expected-games", type=int)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--attempts", type=int, default=3)
    options = parser.parse_args(argv)
    if options.season != PILOT_SEASON and options.expected_games is None:
        parser.error("specify a verified --expected-games for seasons other than 2018-19")
    expected = PILOT_GAMES if options.expected_games is None else options.expected_games
    try:
        result = prepare_season(options.season, options.data_dir, source=options.source,
                                expected_games=expected, attempts=options.attempts)
        path = options.data_dir / "processed" / options.source / f"{options.season}.csv"
        write_games(result.games, path)
    except (DownloadError, ValueError, OSError) as error:
        parser.exit(1, f"nba-study: {error}\n")

    first, last = result.games[0], result.games[-1]
    print(f"{options.season} | {'verified cache' if result.cache_hit else 'downloaded'} | {options.source}")
    print(f"{2 * len(result.games):,} team records normalized into {len(result.games):,} games "
          f"({first['game_date']} to {last['game_date']}).")
    print(f"Provenance: {result.manifest_path}\nGame table: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
