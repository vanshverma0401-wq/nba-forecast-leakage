import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from nba_study.ingest import DownloadError, prepare_season


def league_log_payload():
    return json.dumps({"resultSets": [{
        "name": "LeagueGameLog",
        "headers": ["SEASON_ID", "GAME_ID", "GAME_DATE", "TEAM_ID", "TEAM_ABBREVIATION", "MATCHUP", "WL", "PTS"],
        "rowSet": [
            ["22018", "0021800001", "2018-10-16", 1, "BOS", "BOS vs. PHI", "W", 105],
            ["22018", "0021800001", "2018-10-16", 2, "PHI", "PHI @ BOS", "L", 87],
        ],
    }]}).encode()


class SeasonIngestionTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.data_dir = Path(self.directory.name)

    def prepare(self, fetch, **kwargs):
        return prepare_season("2018-19", self.data_dir, expected_games=1, fetch=fetch, **kwargs)

    def test_validated_payload_is_cached_with_provenance(self):
        first = self.prepare(lambda: league_log_payload())
        second = self.prepare(lambda: self.fail("a valid cache should avoid a network request"))
        self.assertEqual(first.games, second.games)
        self.assertFalse(first.cache_hit)
        self.assertTrue(second.cache_hit)
        manifest = json.loads(second.manifest_path.read_text())
        self.assertEqual(manifest["season"], "2018-19")
        self.assertEqual(manifest["game_count"], 1)
        self.assertEqual(manifest["team_row_count"], 2)
        self.assertEqual(len(manifest["sha256"]), 64)
        self.assertEqual(second.raw_path.read_bytes(), league_log_payload())

    def test_corrupt_cache_is_rejected_without_overwrite(self):
        first = self.prepare(lambda: league_log_payload())
        first.raw_path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.prepare(lambda: self.fail("corrupt cache must remain available for inspection"))

    def test_invalid_counts_never_publish_a_cache(self):
        with self.assertRaisesRegex(ValueError, "expected 2 games, found 1"):
            prepare_season("2018-19", self.data_dir, expected_games=2, fetch=league_log_payload)
        self.assertFalse((self.data_dir / "raw" / "nba_stats" / "2018-19").exists())

    def test_transient_failure_retries_a_bounded_number_of_times(self):
        attempts = []

        def unavailable():
            attempts.append(1)
            raise DownloadError("read timed out")

        with self.assertRaisesRegex(DownloadError, "2 attempts.*read timed out"):
            self.prepare(unavailable, attempts=2, sleep=lambda seconds: None)
        self.assertEqual(len(attempts), 2)

    def test_schedule_archive_keeps_only_final_regular_season_games(self):
        game = {
            "gid": "0021800001", "gdte": "2018-10-16", "st": "3",
            "h": {"tid": 1, "ta": "BOS", "s": "105"},
            "v": {"tid": 2, "ta": "PHI", "s": "87"},
        }
        archive = json.dumps({"lscd": [{"mscd": {"g": [
            game, {**game, "gid": "0041800001"},
        ]}}]}).encode()
        result = self.prepare(lambda: archive, source="nba_schedule")
        self.assertEqual([item["game_id"] for item in result.games], ["0021800001"])
        self.assertEqual(result.games[0]["home_win"], 1)
        self.assertIn("nba_schedule", result.raw_path.parts)
        self.assertEqual(json.loads(result.manifest_path.read_text())["source"], "nba_schedule")

        game["st"] = "1"
        unfinished = json.dumps({"lscd": [{"mscd": {"g": [game]}}]}).encode()
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not final"):
                prepare_season("2018-19", Path(directory), expected_games=1,
                               fetch=lambda: unfinished, source="nba_schedule")


if __name__ == "__main__":
    unittest.main()
