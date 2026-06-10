# Power BI Redesign Spec — NFL Offensive Performance Dashboard

Goal: turn the original course dashboard (16 players, default styling, auto-generated titles)
into a **portfolio-grade** dashboard — richer data, clean layout, professional styling.

Use this as a step-by-step checklist inside **Power BI Desktop**. All the data you need is in the
`data/` folder next to this file (already cleaned).

---

## 1. Load the richer data
1. **Get Data → Text/CSV** → `data/season_player_offense.csv` (2,345 season-player rows, 2021–2024).
2. Optionally also load `data/player_stats_2021_2024.csv` (22,579 weekly rows) for week-level drill-down.
3. In **Power Query**, confirm types: `season`, `games`, counting stats = Whole Number; `ypc`,
   `catch_pct`, `comp_pct`, `ypa`, `*_epa`, `fantasy_points_ppr` = Decimal. Rename `recent_team` → `Team`,
   `player_display_name` → `Player`.

## 2. Create explicit measures (don't drag raw columns)
```DAX
Passing Yards   = SUM(season_player_offense[passing_yards])
Rushing Yards   = SUM(season_player_offense[rushing_yards])
Receiving Yards = SUM(season_player_offense[receiving_yards])
Total TDs       = SUM([passing_tds]) + SUM([rushing_tds]) + SUM([receiving_tds])
Catch %         = DIVIDE(SUM([receptions]), SUM([targets]))
Players         = DISTINCTCOUNT(season_player_offense[player_id])
```
Explicit measures keep visual titles clean (no “Sum of …”) and make formatting consistent.

## 3. Theme & styling (the biggest visual win)
- **View → Themes → Customize current theme.** Set palette:
  - Navy `#0B2545` (primary), Red `#C8102E` (accent), Teal `#1B998B`, Gold `#E8A33D`, grid `#EEF1F5`.
  - Font: **Segoe UI**; text 10–12 pt, titles 14–16 pt, semibold.
- Page background light grey `#F4F6F9`; each visual on a **white card** with rounded corners + soft shadow
  (Format visual → Effects → Background white, Visual border on, rounded 10 px, Shadow on).
- **Turn OFF** gridlines you don't need; keep generous padding.

## 4. Fix the titles (your current #1 problem)
Power BI auto-names titles like “接球次數 的球員 依據 球員 球員名稱”. For every visual:
**Format → General → Title → Text**, set manually, e.g.:
- “2024 Receiving Yards Leaders”, “Passing EPA vs Completion %”, “League Yards by Season”.
Keep titles short, English, left-aligned, navy.

## 5. Layout (single page, 12-col grid)
```
┌───────────── Header band (navy): title + subtitle ─────────────┐
│  KPI: Players | KPI: Teams | KPI: Total TDs | KPI: Pass Yds     │  ← 4 card visuals
├───────────────────────────────┬────────────────────────────────┤
│ Bar: Top 10 Receiving Yards   │ Scatter: Targets vs Rec Yards   │
│   (by Player, color Team)     │   (size = Rec TDs, color = Pos) │
├───────────────────────────────┼────────────────────────────────┤
│ Bar: Top 10 Rushing Yards     │ Bar: Top 10 Passing Yards (QB)  │
├───────────────────────────────┴────────────────────────────────┤
│ Line: League Passing vs Rushing Yards by Season (2021–2024)     │
└─────────────────────────────────────────────────────────────────┘
```
Add a **slicer** for `Season` (2021–2024) and `Position` (QB/RB/WR/TE) in the header — instant interactivity.

## 6. Recommended visuals (replace the random defaults)
| Visual | Type | Fields |
|---|---|---|
| KPI cards | Card | Players, Teams, Total TDs, Passing Yards |
| Receiving leaders | Clustered bar (Top N=10) | Player ✕ Receiving Yards |
| Rushing leaders | Clustered bar (Top N=10) | Player ✕ Rushing Yards |
| Passing leaders | Clustered bar (Top N=10, QB filter) | Player ✕ Passing Yards |
| Receiving efficiency | Scatter | X Targets, Y Receiving Yards, size Rec TDs, legend Position |
| QB efficiency | Scatter | X Catch%/Comp%, Y Passing EPA, legend Player |
| League trend | Line | Axis Season, values Passing/Rushing Yards |
Use **Top N filter** (Filters pane → Top 10 by the measure) so bars stay readable.

## 7. Polish checklist
- [ ] Consistent number formats (yards as whole #, % with 1 decimal).
- [ ] Data labels on bars (outside end), off on scatter.
- [ ] One accent color per metric family (pass=navy, rush=red, receive=teal).
- [ ] Tooltips show Player, Team, key metric.
- [ ] Title band + your name/credit in a footer text box.
- [ ] Export a PNG of the finished page for the resume/portfolio.

---

### Talking point for interviews
“The original was a class exercise on ~16 players. I rebuilt it on a 2,300-row, four-season nflverse
dataset, added explicit DAX measures and a custom theme, paired volume visuals with efficiency
visuals (EPA, target share), and made it slice by season and position.”

*Companion to the Python build (`NFL_Offensive_Analytics.ipynb`, `NFL_Dashboard.html`) by Che-Wei Lee.*
