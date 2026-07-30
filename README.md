# NFL Offensive Performance Analytics (2021–2024)

> Four seasons of NFL offense turned into interactive Plotly + Power BI dashboards that separate volume from efficiency.

**🌐 Live dashboard: <https://jarvislee511.github.io/nfl-offensive-analytics/>**

`Python` · `pandas` · `Plotly` · `Power BI` · sports analytics · data aggregation

**Che-Wei Lee** — M.S. in Data Analytics Engineering, Northeastern University

## Highlights

- Pulled **22,579 player-week records** (2021–2024) from **nflverse**, kept the **21,588 regular-season** rows, and rolled them up to **2,345 season-player rows** — 600+ players, 32 teams.
- Engineered **efficiency metrics (EPA, catch %, completion %)** showing the top "yardage" players are often *not* the most efficient.
- Built **two dashboards** — an interactive **Plotly** version and a redesigned, portfolio-grade **Power BI** version.
- Deliberately **paired every volume chart with an efficiency chart**, so the dashboard answers two questions: *who produced the most* and *who was most efficient*.

**Scope:** 2021–2024 regular seasons · 21,588 regular-season player-week records → 2,345 season-player rows · 600+ players · 32 teams.

---

## Dashboards

### Interactive Plotly dashboard
**[Open it live →](https://jarvislee511.github.io/nfl-offensive-analytics/)** Six linked views with season and position filters. The page is built by `python dashboard_interactive.py`, which writes **`docs/index.html`** (what GitHub Pages serves) — open that file directly for an offline copy.

![Plotly dashboard preview](images/plotly_dashboard_preview.png)

### Power BI dashboard
A portfolio-grade redesign of the original course dashboard — explicit DAX measures, a custom navy/red theme, KPI cards, Top-N leaders, efficiency scatters, and season/position slicers. Template: **`NFL_Offensive_Dashboard.pbit`** (build steps in `PowerBI_Redesign_Spec.md`).

![Power BI dashboard](images/powerbi_dashboard.png)

---

## Key Findings

**2024 leaders**

| Category | Leader | Team | Value |
|---|---|---|---|
| Passing yards | Joe Burrow | CIN | 4,918 |
| Rushing yards | Saquon Barkley | PHI | 2,005 |
| Receiving yards | Ja'Marr Chase | CIN | 1,708 |
| Passing EPA (≥200 att) | Lamar Jackson | BAL | 174.2 |
| Receiving EPA (≥50 tgt) | Amon-Ra St. Brown | DET | 96.4 |

1. **Volume vs. efficiency diverge.** The raw-yardage leaders are not the EPA leaders — Lamar Jackson led passing EPA by rewarding down-and-distance value over total yards.
2. **Elite dual-threat backs.** Saquon Barkley reached a 2,000-yard rushing season (2,005), one of only a handful in NFL history.
3. **Target share drives receiving production**, but efficiency metrics (EPA, catch %) separate truly valuable receivers from high-volume ones.
4. **The league is pass-first.** League-wide passing yards run ~2× rushing yards and stay stable across 2021–2024.

Full notes: [`FINDINGS.md`](FINDINGS.md).

---

## Repository Structure

```
nfl-offensive-analytics/
├── README.md                        ← this file
├── NFL_Offensive_Analytics.ipynb    ← main analysis notebook (clean → aggregate → metrics)
├── dashboard.py                     ← builds the static multi-chart HTML dashboard
├── dashboard_interactive.py         ← builds the interactive Plotly dashboard
├── docs/index.html                  ← the published dashboard (GitHub Pages serves this)
├── NFL_Offensive_Dashboard.pbit     ← Power BI template
├── PowerBI_Theme.json               ← custom Power BI theme
├── PowerBI_Redesign_Spec.md         ← step-by-step Power BI build spec
├── FINDINGS.md                      ← key findings & interview talking points
├── data/                            ← nflverse data (weekly + season-player aggregates)
└── images/                          ← dashboard screenshots
```

### Data dictionary (`data/`)

| File | Description |
|---|---|
| `player_stats_2021.csv` … `player_stats_2024.csv` | Per-season weekly player box scores (nflverse) |
| `player_stats_2021_2024.csv` | All four seasons of weekly records combined (~22.6K rows) |
| `season_player_offense.csv` | Season-player aggregates with engineered metrics (2,345 rows) — the main analysis table |

---

## How to Run

**Requirements:** Python 3.x with `pandas` and `plotly`.

```bash
pip install pandas plotly
python dashboard_interactive.py   # regenerates docs/index.html
```

The scripts read `season_player_offense.csv` / `player_stats_2021_2024.csv` from `data/` (resolved relative to the repo, so a fresh clone runs as-is). The Power BI dashboard is built from `data/season_player_offense.csv` following `PowerBI_Redesign_Spec.md`.

---

## Method & Notes

- **Source:** [nflverse](https://github.com/nflverse) public play-by-play / player-stats releases.
- **Aggregation:** weekly box scores rolled up to season totals, keeping additive advanced metrics (EPA) correct and recomputing rate stats (catch %, completion %, YPC, YPA) from totals.
- **Metric pairing:** every volume visual is deliberately paired with an efficiency visual so the dashboard answers two distinct questions — *who produced the most* and *who was most efficient*.
- **Limitations:** regular season only; offensive skill positions (QB/RB/WR/TE); EPA leaders are filtered by minimum attempts/targets to avoid small-sample noise.

---

## Tools

| Stage | Tools |
|---|---|
| Data | nflverse |
| Processing | Python, pandas |
| Visualization | Plotly (interactive HTML), Power BI |
