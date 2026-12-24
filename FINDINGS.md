# NFL Offensive Performance Analytics - Key Findings

**Scope:** 2021-2024 regular seasons - 2,345 season-player records - 600+ players - 32 teams - nflverse data.

## 2024 Leaders
| Category | Leader | Team | Value |
|---|---|---|---|
| Passing yards | Joe Burrow | CIN | 4,918 |
| Rushing yards | Saquon Barkley | PHI | 2,005 |
| Receiving yards | Ja'Marr Chase | CIN | 1,708 |
| Passing EPA (>=200 att) | Lamar Jackson | BAL | 174.2 |
| Receiving EPA (>=50 tgt) | Amon-Ra St. Brown | DET | 96.4 |

## Insights
1. **Volume vs efficiency diverge.** The raw-yardage leaders are not the EPA leaders - e.g. Lamar Jackson led passing EPA, rewarding down-and-distance value over total yards.
2. **Elite dual-threat backs.** Saquon Barkley reached a 2,000-yard rushing season (2,005), one of only a handful in NFL history.
3. **Targets drive receiving production** (r = 0.95 with yards, among players with 20 or more in a season), but efficiency metrics (EPA, catch %) separate truly valuable receivers from high-volume ones.
4. **The league is pass-first.** Total passing yards run ~2x rushing yards league-wide and stay stable 2021-2024.

## Talking points (interview)
- "I pulled ~22.6K player-week records from nflverse across four seasons, cleaned and aggregated them to season-player level, and engineered efficiency metrics (catch %, YPC, completion %, EPA)."
- "I deliberately paired **volume** charts with **efficiency** charts (EPA, yards per carry) so the dashboard answers *who produced the most* and *who was most efficient* - two different questions."
- "The biggest data-wrangling step was aggregating weekly box scores to season totals while keeping additive advanced metrics (EPA) correct and recomputing rate stats from totals."

*Built by Che-Wei Lee - Python, pandas, Plotly - Data: nflverse.*
