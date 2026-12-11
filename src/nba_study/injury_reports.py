"""Capture official NBA injury reports and audit their forecast-time eligibility."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from nba_api.stats.static.teams import get_teams

from .draft import OUTPUT, _read_output
from .pregame_live import PILOT_DIR, _request, _verified_pilot, fixture_inventory
from .pregame_replay import GAME_COLUMNS


EASTERN = ZoneInfo("America/New_York")
NBA_ARCHIVE = "https://ak-static.cms.nba.com/referee/injury"
TEAM_CODES = {team["full_name"]: team["abbreviation"] for team in get_teams()}
TEAM_CODES.update({"LA Clippers": "LAC", "Los Angeles Clippers": "LAC"})
MATCHUP = re.compile(r"[A-Z]{3}@[A-Z]{3}")
DATE = re.compile(r"\d{2}/\d{2}/\d{4}")
HEADER = re.compile(r"Injury Report:\s*(\d{2}/\d{2}/\d{2}\s+\d{1,2}:\d{2}\s+[AP]M)")
STATUSES = {"Out", "Doubtful", "Questionable", "Probable", "Available"}


def require_report_before_cutoff(issued, modified, cutoff):
    for timestamp in (issued, modified, cutoff):
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Report and cutoff timestamps need explicit timezones")
    if not issued <= modified < cutoff:
        raise ValueError("The printed report and archive modification must be before the cutoff")


def parse_report_rows(rows):
    """Read date, matchup and team context through page and continuation rows."""
    games = {}
    game_date = matchup = team = None
    for date, game, name, player, status, note in rows:
        if DATE.fullmatch(date):
            game_date = datetime.strptime(date, "%m/%d/%Y").date().isoformat()
            matchup = team = None
        if MATCHUP.fullmatch(game):
            if game_date is None:
                raise ValueError("Matchup has no report game date")
            matchup = game
            team = None
            games.setdefault((game_date, matchup), {})
        if matchup is None:
            continue
        if name:
            team = TEAM_CODES.get(name)
            if team not in matchup.split("@"):
                raise ValueError(f"Report team {name!r} does not match {matchup}")
        if team is None:
            continue
        entries = games[game_date, matchup]
        if "NOT YET SUBMITTED" in f"{status} {note}":
            if team in entries:
                raise ValueError(f"Conflicting submission rows for {matchup} {team}")
            entries[team] = None
        elif "ALL AVAILABLE" in f"{status} {note}":
            if team in entries:
                raise ValueError(f"Conflicting submission rows for {matchup} {team}")
            entries[team] = []
        elif status in STATUSES:
            if not player or (team in entries and entries[team] is None):
                raise ValueError(f"Missing player or conflicting submission for {matchup} {team}")
            player_rows = entries.setdefault(team, [])
            if any(previous == player for previous, _ in player_rows):
                raise ValueError(f"Duplicate player row for {matchup} {team}: {player}")
            player_rows.append((player, status))
        elif player and status:
            raise ValueError(f"Unrecognized player status for {matchup} {team}: {status}")
    return games


def extract_report(content):
    """Extract the official PDF's table by column position and check each header."""
    from pypdf import PdfReader

    cuts = [110, 248, 417, 580, 660]
    headers, rows = set(), []
    for page in PdfReader(BytesIO(content)).pages:
        page_rows = defaultdict(list)

        def visit(fragment, _cm, tm, _font, _size):
            if fragment.strip():
                page_rows[round(tm[5], 1)].append((tm[4], fragment.strip()))

        raw = page.extract_text(visitor_text=visit)
        header = HEADER.search(" ".join(raw.split()))
        if header is None:
            raise ValueError("NBA PDF page has no printed injury report timestamp")
        headers.add(datetime.strptime(header[1], "%m/%d/%y %I:%M %p").replace(tzinfo=EASTERN))
        for _, words in sorted(page_rows.items()):
            columns = [[] for _ in range(6)]
            for x, word in sorted(words):
                columns[sum(x >= cut for cut in cuts)].append(word)
            date, matchup, team, player, status, note = [" ".join(c) for c in columns]
            if re.fullmatch(r"\d{2}/\d{2}/\d{4}", date):
                rows.append((date, "", "", "", "", ""))
            game = MATCHUP.search(matchup)
            if game or status in STATUSES or team in TEAM_CODES or "SUBMITTED" in note:
                rows.append(("", game[0] if game else "", team, player, status, note))
    if len(headers) != 1:
        raise ValueError("NBA PDF pages have differing printed timestamps")
    return headers.pop(), parse_report_rows(rows)


def fetch_report(slot, directory):
    name = slot.strftime("Injury-Report_%Y-%m-%d_%I_%M%p.pdf")
    url = f"{NBA_ARCHIVE}/{name}"
    path = directory / name
    manifest_path = path.with_suffix(".json")
    if path.exists() and manifest_path.exists():
        metadata = json.loads(manifest_path.read_text())
        content = path.read_bytes()
        if metadata["url"] != url or sha256(content).hexdigest() != metadata["sha256"]:
            raise ValueError(f"Cached official report failed verification: {name}")
    else:
        response = requests.get(url, timeout=25)
        response.raise_for_status()
        content = response.content
        if not content.startswith(b"%PDF"):
            raise ValueError(f"Archive response is not a PDF: {name}")
        metadata = {
            "url": url,
            "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
            "last_modified_utc": parsedate_to_datetime(response.headers["Last-Modified"]).isoformat(),
            "sha256": sha256(content).hexdigest(),
        }
        path.write_bytes(content)
        manifest_path.write_text(json.dumps(metadata, indent=2) + "\n")
    issued, games = extract_report(content)
    if issued != slot:
        raise ValueError(f"Printed timestamp disagrees with the requested archive slot: {name}")
    return {"issued_utc": issued.astimezone(timezone.utc).isoformat(), **metadata}, games


def _historical_candidates(outcomes, inventory, cohort):
    fixtures = inventory.merge(outcomes[list(GAME_COLUMNS)], on=list(GAME_COLUMNS), validate="one_to_one")
    if len(fixtures) != len(outcomes) or (fixtures.status != 3).any() or fixtures.postponed.any():
        raise ValueError(f"Official schedule does not confirm the {cohort} dates and teams")
    appearances = defaultdict(set)
    for game in inventory.loc[~inventory.postponed].itertuples(index=False):
        appearances[game.game_date].update((game.home_team_id, game.away_team_id))
    candidates = []
    for game in fixtures.itertuples(index=False):
        previous = datetime.fromisoformat(game.game_date).date() - timedelta(days=1)
        cutoff = datetime.combine(previous, time(21, 9, 17), EASTERN)
        has_previous_appearance = bool(
            {game.home_team_id, game.away_team_id} & appearances[previous.isoformat()]
        )
        reason = "preceding_date_game" if has_previous_appearance else "pending"
        candidates.append((game, cohort, cutoff, reason))
    return candidates


def capture_enrollment(output_dir, *, input_dir=OUTPUT, pilot_dir=PILOT_DIR):
    output_dir = Path(output_dir)
    raw = output_dir / "official_reports"
    raw.mkdir(parents=True, exist_ok=True)
    metadata, locked, _ = _verified_pilot(pilot_dir, input_dir)
    schedule_path = output_dir / "schedule_2025.json"
    if not schedule_path.exists():
        _, content, _, _ = _request("schedule", 2025)
        schedule_path.write_bytes(content)
    schedule_2025 = fixture_inventory(json.loads(schedule_path.read_bytes()), 2025)
    schedule_2026 = fixture_inventory(json.loads((pilot_dir / "schedule_initial.json").read_bytes()), 2026)
    past = _read_output(input_dir / "games.csv.gz")
    train = past.loc[past.game_date.between("2026-01-01", "2026-04-12")]
    replay = _read_output(pilot_dir / "available_current_history.csv")
    pilot_cutoff = datetime.fromisoformat(metadata["forecast_utc"]).astimezone(EASTERN)
    candidates = (_historical_candidates(train, schedule_2025, "train")
                  + _historical_candidates(replay, schedule_2026, "replay")
                  + [(game, "pilot", pilot_cutoff, "pending") for game in locked.itertuples(index=False)])
    slots = sorted({cutoff.replace(minute=0, second=0, microsecond=0)
                    for _, _, cutoff, reason in candidates if reason == "pending"})
    sources, reports, failures = {}, {}, {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {slot: pool.submit(fetch_report, slot, raw) for slot in slots}
        for slot, future in tasks.items():
            try:
                sources[slot], reports[slot] = future.result()
            except (requests.RequestException, ValueError, KeyError) as error:
                failures[slot] = f"{type(error).__name__}: {error}"

    rows, recorded_players = [], []
    for game, cohort, cutoff, reason in candidates:
        slot = cutoff.replace(minute=0, second=0, microsecond=0)
        matchup = f"{game.away_code}@{game.home_code}"
        tipoff = pd.Timestamp(game.tipoff_utc)
        row = {"game_id": game.game_id, "game_date": game.game_date, "cohort": cohort,
               "matchup": matchup, "tipoff_utc": tipoff.isoformat(),
               "cutoff_utc": cutoff.astimezone(timezone.utc).isoformat(), "eligibility": reason,
               "home_out": None, "away_out": None}
        if reason == "pending":
            if cutoff >= tipoff:
                raise ValueError(f"Forecast cutoff is not pre-tipoff: {game.game_id}")
            if slot in failures:
                row.update(eligibility="report_unavailable_or_invalid", report_error=failures[slot])
            else:
                source = sources[slot]
                row.update(report_issued_utc=source["issued_utc"], report_last_modified_utc=source["last_modified_utc"],
                           report_retrieved_utc=source["retrieved_at_utc"], report_url=source["url"],
                           report_sha256=source["sha256"])
                try:
                    require_report_before_cutoff(datetime.fromisoformat(source["issued_utc"]),
                                                 datetime.fromisoformat(source["last_modified_utc"]), cutoff)
                except ValueError:
                    row["eligibility"] = "report_after_cutoff"
                else:
                    blocks = reports[slot].get((game.game_date, matchup), {})
                    for side, code in (("home", game.home_code), ("away", game.away_code)):
                        players = blocks.get(code)
                        row[f"{side}_submission"] = ("missing" if code not in blocks else
                                                     "not_submitted" if players is None else "submitted")
                        if players is not None:
                            row[f"{side}_out"] = sum(state == "Out" for _, state in players)
                            recorded_players.extend(
                                {"game_id": game.game_id, "cohort": cohort, "team": code,
                                 "player_as_printed": player, "status": state, "report_sha256": source["sha256"]}
                                for player, state in players
                            )
                    row["eligibility"] = ("eligible" if None not in (row["home_out"], row["away_out"])
                                          else "incomplete_team_submission")
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "enrollment.csv", index=False)
    pd.DataFrame(recorded_players).to_csv(output_dir / "reported_players.csv", index=False)
    provenance = {"official_reports": list(sources.values()), "schedule_2025_sha256": sha256(schedule_path.read_bytes()).hexdigest(),
                  "failures_by_slot": {slot.isoformat(): error for slot, error in failures.items()},
                  "counts": result.groupby("cohort").eligibility.value_counts().unstack(fill_value=0).to_dict("index")}
    (output_dir / "source_audit.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance["counts"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    capture_enrollment(args.output_dir)


if __name__ == "__main__":
    main()
