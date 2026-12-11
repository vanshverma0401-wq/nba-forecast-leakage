"""Synthetic checks for turning NBA team logs into one row per game."""

import copy
import unittest

from nba_study.games import pair_team_games


def example_rows():
    return [
        {
            "GAME_ID": "0021400001",
            "SEASON_ID": "22014",
            "GAME_DATE": "2014-10-28",
            "TEAM_ID": 1610612738,
            "TEAM_ABBREVIATION": "BOS",
            "MATCHUP": "BOS vs. NYK",
            "WL": "W",
            "PTS": 104,
        },
        {
            "GAME_ID": "0021400001",
            "SEASON_ID": "22014",
            "GAME_DATE": "2014-10-28",
            "TEAM_ID": 1610612752,
            "TEAM_ABBREVIATION": "NYK",
            "MATCHUP": "NYK @ BOS",
            "WL": "L",
            "PTS": 96,
        },
    ]


class PairTeamGamesTests(unittest.TestCase):
    def test_pairs_home_and_away_and_preserves_string_identifiers(self):
        result = pair_team_games(reversed(example_rows()))
        self.assertEqual(result, [{
            "game_id": "0021400001",
            "season_id": "22014",
            "game_date": "2014-10-28",
            "home_team_id": "1610612738",
            "away_team_id": "1610612752",
            "home_team": "BOS",
            "away_team": "NYK",
            "home_points": 104,
            "away_points": 96,
            "home_win": 1,
        }])

    def test_accepts_csv_strings_and_away_wins(self):
        rows = [{key: str(value) for key, value in row.items()}
                for row in example_rows()]
        rows[0]["PTS"], rows[0]["WL"] = "90", "L"
        rows[1]["PTS"], rows[1]["WL"] = "101", "W"
        game = pair_team_games(rows)[0]
        self.assertEqual(game["home_win"], 0)
        self.assertEqual(game["home_points"], 90)
        self.assertEqual(game["game_id"], "0021400001")

    def test_orders_games_by_date_then_game_id(self):
        first = example_rows()
        second = copy.deepcopy(first)
        third = copy.deepcopy(first)
        for row in second:
            row["GAME_ID"] = "0021400002"
        for row in third:
            row["GAME_ID"] = "0021400003"
            row["GAME_DATE"] = "2014-10-29"
        rows = third + list(reversed(second)) + first
        games = pair_team_games(iter(rows))
        self.assertEqual([game["game_id"] for game in games],
                         ["0021400001", "0021400002", "0021400003"])

    def test_does_not_mutate_source_rows_or_infer_a_venue(self):
        rows = example_rows()
        original = copy.deepcopy(rows)
        games = pair_team_games(rows)
        self.assertEqual(rows, original)
        self.assertNotIn("neutral_site", games[0])
        self.assertNotIn("venue", games[0])

    def test_empty_input_has_no_games(self):
        self.assertEqual(pair_team_games([]), [])

    def test_rejects_missing_or_extra_team_records(self):
        for rows in (example_rows()[:1], example_rows() + example_rows()[:1]):
            with self.subTest(count=len(rows)):
                with self.assertRaisesRegex(ValueError, "0021400001.*exactly two"):
                    pair_team_games(rows)

    def test_rejects_repeated_team_id(self):
        rows = example_rows()
        rows[1]["TEAM_ID"] = rows[0]["TEAM_ID"]
        with self.assertRaisesRegex(ValueError, "distinct teams"):
            pair_team_games(rows)

    def test_requires_one_designated_home_and_one_away(self):
        rows = example_rows()
        rows[1]["MATCHUP"] = "NYK vs. BOS"
        with self.assertRaisesRegex(ValueError, "one home.*one away"):
            pair_team_games(rows)

    def test_requires_reciprocal_matchups_and_team_abbreviations(self):
        for field, value in (("MATCHUP", "NYK @ LAL"),
                             ("TEAM_ABBREVIATION", "LAL")):
            rows = example_rows()
            rows[1][field] = value
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "MATCHUP"):
                    pair_team_games(rows)

    def test_rejects_malformed_matchups(self):
        rows = example_rows()
        rows[0]["MATCHUP"] = "BOS vs NYK"
        with self.assertRaisesRegex(ValueError, "MATCHUP"):
            pair_team_games(rows)

    def test_requires_consistent_game_date_and_season(self):
        for field, value in (("GAME_DATE", "2014-10-29"),
                             ("SEASON_ID", "22015")):
            rows = example_rows()
            rows[1][field] = value
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, field):
                    pair_team_games(rows)

    def test_rejects_invalid_dates(self):
        for value in ("2014-02-30", "not-a-date", ""):
            rows = example_rows()
            rows[0]["GAME_DATE"] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "GAME_DATE"):
                    pair_team_games(rows)

    def test_requires_nonnegative_integer_points(self):
        for value in (None, "", "nan", -1, 102.5, True):
            rows = example_rows()
            rows[0]["PTS"] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "PTS"):
                    pair_team_games(rows)

    def test_requires_scores_and_win_loss_labels_to_agree(self):
        for value in ("W", "D", None):
            rows = example_rows()
            rows[1]["WL"] = value
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "WL"):
                    pair_team_games(rows)

    def test_rejects_tied_scores(self):
        rows = example_rows()
        rows[1]["PTS"] = rows[0]["PTS"]
        with self.assertRaisesRegex(ValueError, "tied"):
            pair_team_games(rows)

    def test_reports_missing_required_columns(self):
        for column in example_rows()[0]:
            rows = example_rows()
            del rows[0][column]
            with self.subTest(column=column):
                with self.assertRaisesRegex(ValueError, column):
                    pair_team_games(rows)

    def test_rejects_empty_or_nonintegral_identifiers(self):
        for column in ("GAME_ID", "SEASON_ID", "TEAM_ID"):
            for value in (None, "", 1.5, True):
                rows = example_rows()
                rows[0][column] = value
                with self.subTest(column=column, value=value):
                    with self.assertRaisesRegex(ValueError, column):
                        pair_team_games(rows)


if __name__ == "__main__":
    unittest.main()
