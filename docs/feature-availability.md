# Feature availability and comparison rules

A feature's cutoff is the information available before the NBA game date in that record. Historical outcomes come from strictly earlier dates. The current matchup and schedule are already specified at tipoff. The time boundary is checked on the input ledger before making forecasts.

| Inputs | Source and availability | Check |
| --- | --- | --- |
| Target and current scores | NBA Stats team logs. Final scores and the derived winner are outcomes. | Changing a game's score or winner leaves its strict features unchanged. |
| Pregame Elo and recent form | Updates from completed earlier games. Elo regresses by 25% toward the league mean each offseason. | The update occurs after the forecast. Truncating or altering future games leaves the pregame prefix unchanged. |
| Strict season win rate and mean margin | Earlier games in the same season plus the shared fixed prior. | Both statistics on a hand-checked season prefix use the earlier tally and the same prior. |
| Deliberate diagnostic aggregates | The same formulas include the current game, later games, or both, according to the recipe. | A planted current or later outcome changes the appropriate recipes. |
| Rest and workload | Earlier official game dates and the current scheduled game. | Back-to-back and four-in-six examples have explicit date boundaries. |
| Venue status and travel proxy | Official archive and box score venue records. Coordinates describe the venue city in the draft. | Match game ID, date, and teams. Distance uses the current venue city and the immediately preceding venue city from the same season. Missing pairs remain visible. |
| Player participation | NBA Stats positive-minute player records from the preceding game. The comparison intentionally uses current-game participation in its second arm. | The historical arm reads the previous team's appearance list before the current list updates it. Compare both arms on identical game IDs. |

The within-recipe imputer, scaler, and model fit on allowed training rows. Evaluation dates, training IDs, and model configurations remain available in the result manifests. For reproducibility, the source and fixture checks run without contacting the NBA in CI.
