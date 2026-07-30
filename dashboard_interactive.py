"""Build the interactive dashboard served at
https://jarvislee511.github.io/nfl-offensive-analytics/

Output: docs/index.html (self-contained apart from the plotly.js and font CDNs).
Run:    python dashboard_interactive.py

The page is a diptych: every row pairs a volume chart with the matching
efficiency chart, because the one finding worth making here is that they
disagree. Every KPI is computed below rather than typed into the template.
"""
import json
import os
import re
from pathlib import Path

import pandas as pd

# Defaults to the repo root so a fresh clone just works; NFLWORK overrides it.
work = os.environ.get("NFLWORK", str(Path(__file__).resolve().parent))
ddir = os.path.join(work, "data")

agg = pd.read_csv(os.path.join(ddir, "season_player_offense.csv"))
agg = agg[agg.position.isin(["QB", "RB", "WR", "TE"])].copy()
# keep meaningful volume to trim size/noise
keep = (agg.attempts >= 30) | (agg.carries >= 20) | (agg.targets >= 15)
agg = agg[keep]

cols = {"player_display_name": "name", "recent_team": "team", "position": "pos",
        "season": "yr", "passing_yards": "py", "rushing_yards": "ry",
        "receiving_yards": "recy", "targets": "tgt", "receiving_tds": "rtd",
        "receiving_epa": "repa", "passing_epa": "pepa", "comp_pct": "cpct",
        "attempts": "att", "carries": "car", "rushing_epa": "rEPA"}
cols = {k: v for k, v in cols.items() if k in agg.columns}
d = agg[list(cols)].rename(columns=cols)
for c in ("py", "ry", "recy", "tgt", "rtd", "att", "car"):
    if c in d:
        d[c] = d[c].fillna(0).astype(int)
for c in ("repa", "pepa", "cpct", "rEPA"):
    if c in d:
        d[c] = d[c].fillna(0).round(1)
records = d.to_dict(orient="records")

trend = (agg.groupby("season")
         .agg(passing=("passing_yards", "sum"), rushing=("rushing_yards", "sum"))
         .reset_index())
TREND = {"seasons": [int(x) for x in trend.season],
         "passing": [int(x) for x in trend.passing],
         "rushing": [int(x) for x in trend.rushing]}

# KPIs are computed, not hardcoded. The weekly pull is 22,579 rows, but 991 of
# those are postseason; the season aggregates are regular-season only, so that is
# the number the page reports.
weekly = pd.read_csv(os.path.join(ddir, "player_stats_2021_2024.csv"), low_memory=False)
LATEST = int(agg.season.max())
KP = {"records": f"{int((weekly.season_type == 'REG').sum()):,}",
      "seasons": int(agg.season.nunique()),
      "players": int(agg[agg.season == LATEST].player_display_name.nunique()),
      "teams": int(agg.recent_team.nunique()),
      "latest": LATEST,
      "span": f"{int(agg.season.min())}–{LATEST}"}

html = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>NFL Offensive Performance __SPAN__ — volume against efficiency</title>
<meta name="description" content="Four regular seasons of NFL offence from nflverse, with every
volume leaderboard set beside the efficiency measure for the same group — because the two
disagree about who was good.">
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><rect width=%22100%22 height=%22100%22 fill=%22%23D41C16%22/><rect x=%2242%22 y=%2214%22 width=%2216%22 height=%2272%22 fill=%22%23FAF9F8%22/></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;700&display=swap" rel="stylesheet">
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
<style>
/* Hallmark · macrostructure: Split Studio · knobs: pairing=volume|efficiency (the page's actual
 *   argument, so the diptych carries meaning rather than decoration), direction=alternating per row,
 *   gutter=drawn-hairline (Vignelli's visible grid), chip=none (nothing to click through to)
 *   · theme: vignelli-swiss-helvetica · nav: none (single scrolling document) · footer: Ft1
 * Hallmark · pre-emit critique: P5 H5 E4 S4 R5 V5
 * Hallmark · contrast: pass (40-41) — computed, not eyeballed.
 * Hallmark · slop: pass (42-45) · honest: pass (46 — every figure computed in the build script)
 *   · chrome: pass (47) · tokens: pass (48) · responsive: pass (49) · mobile: pass (34, 49, 50-57)
 *
 * Three documented departures from the recipe, all forced by the universal gates:
 *   - Vignelli specifies #000 / #FFF. Gate 7 forbids pure black or white as a base, so the ground
 *     and ink are near-values tinted a trace toward the accent (gate 22 wants non-zero chroma).
 *   - The accent red is #D41C16, not Vignelli's #E2231A: the original scores 4.45 on this ground,
 *     which fails 4.5:1 both as text on the page and as near-white text on the bar. #D41C16 clears
 *     both at 5.02.
 *   - The recipe's cool gray #8A8A8A scores 3.28 — fine for chart marks, not for label text, so
 *     label text uses #6B6968 (5.19) and #8A8A8A is confined to chart geometry.
 *
 * One accent, and positions are faceted rather than colour-coded: four category colours would be
 * three more than the recipe allows, and "hierarchy by size, not colour" is the whole point.
 */
:root {
  --color-ground:      #FAF9F8;
  --color-panel:       #F2F0EE;
  --color-ink:         #121110;
  --color-accent:      #D41C16;
  --color-accent-ink:  #FAF9F8;   /* 5.02 on the accent */
  --color-label:       #6B6968;   /* 5.19 on ground — label text */
  --color-mark:        #8A8A8A;   /* chart geometry only, 3.28 */
  --color-rule:        #DEDBD8;

  /* Helvetica first for machines that have it; Archivo is the loaded stand-in.
     CJK fallback declared so any Chinese renders in 微軟正黑體, not PMingLiU. */
  --font-body: "Helvetica Neue", Helvetica, "Archivo", "Microsoft JhengHei", "微軟正黑體", sans-serif;

  /* Vignelli's scale, on an 8px baseline grid */
  --text-2xs: 0.6875rem; --text-xs: 0.75rem;  --text-s: 0.875rem;
  --text-m:   1rem;      --text-l:  1.5rem;   --text-xl: 2rem;
  --text-2xl: 3rem;      --text-3xl: 4.5rem;

  --space-2xs: 0.5rem; --space-xs: 1rem;  --space-s: 1.5rem;
  --space-m:   2rem;   --space-l:  3rem;  --space-xl: 4rem;  --space-2xl: 6rem;

  --rule: 1px;
  --measure: 62ch;
  --shell: 78rem;
}
*, *::before, *::after { box-sizing: border-box; }
* { margin: 0; padding: 0; }
html, body { overflow-x: clip; }
body {
  background: var(--color-ground);
  color: var(--color-ink);
  font-family: var(--font-body);
  font-size: var(--text-m);
  line-height: 1.5;
  font-variant-numeric: tabular-nums;
  -webkit-font-smoothing: antialiased;
}
h1, h2, h3 { font-weight: 700; line-height: 1.04; overflow-wrap: anywhere; min-width: 0; }
.shell { max-width: var(--shell); margin-inline: auto; padding-inline: var(--space-s); }

/* --- masthead: the accent bar carries the title, Swiss-signage style --- */
.masthead { padding-block: var(--space-l) var(--space-m); }
.masthead__bar {
  background: var(--color-accent);
  color: var(--color-accent-ink);
  padding: var(--space-s);
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: var(--space-2xs) var(--space-s);
}
.masthead__bar h1 { font-size: var(--text-xl); letter-spacing: -0.02em; }
.masthead__bar .span {
  font-size: var(--text-xs);
  font-weight: 500;
  letter-spacing: 0.14em;
  text-transform: uppercase;
}
.thesis {
  max-width: var(--measure);
  font-size: var(--text-l);
  line-height: 1.28;
  letter-spacing: -0.01em;
  margin-block-start: var(--space-m);
}
.thesis + p { max-width: var(--measure); color: var(--color-label); margin-block-start: var(--space-xs); font-size: var(--text-s); }

/* --- the figures row: a strict tabular set, sized not coloured --- */
.facts {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: var(--rule);
  background: var(--color-rule);
  margin-block-start: var(--space-m);
}
.fact { background: var(--color-ground); padding: var(--space-xs) var(--space-s) var(--space-s); }
.fact dt {
  font-size: var(--text-2xs);
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--color-label);
}
.fact dd { font-size: var(--text-xl); font-weight: 700; letter-spacing: -0.02em; margin-block-start: var(--space-2xs); }

/* --- diptych rows --- */
.row { padding-block: var(--space-xl); border-block-start: var(--rule) solid var(--color-rule); }
.row__index {
  font-size: var(--text-3xl);
  font-weight: 700;
  line-height: 0.82;
  letter-spacing: -0.04em;
  color: var(--color-rule);
}
/* Index numeral and heading stack in one column — gate 54 */
.row__title { font-size: var(--text-2xl); letter-spacing: -0.03em; margin-block-start: var(--space-2xs); }
.row__lede {
  max-width: var(--measure);
  font-size: var(--text-s);
  color: var(--color-label);
  margin-block-start: var(--space-xs);
}
.row__pair {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: var(--space-m);
  margin-block-start: var(--space-m);
}
.row--flip .row__pair { direction: rtl; }      /* alternates the diptych */
.row--flip .row__pair > * { direction: ltr; }
.half__label {
  font-size: var(--text-2xs);
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--color-label);
  padding-block-end: var(--space-2xs);
  border-block-end: 2px solid var(--color-ink);
}
.half__note { font-size: var(--text-xs); color: var(--color-label); margin-block-start: var(--space-2xs); }
.chart { width: 100%; height: 20rem; margin-block-start: var(--space-2xs); }

/* --- controls: a real form row, not a floating pill --- */
.controls {
  display: flex;
  flex-wrap: wrap;
  align-items: end;
  gap: var(--space-s);
  margin-block-start: var(--space-m);
  padding-block: var(--space-xs);
  border-block: var(--rule) solid var(--color-rule);
}
.field { display: flex; flex-direction: column; gap: var(--space-2xs); }
.field label {
  font-size: var(--text-2xs);
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  color: var(--color-label);
}
.field select {
  appearance: none;
  height: 2.75rem;                       /* one shared control height — gate 39 */
  min-width: 9rem;
  padding: 0 var(--space-s);
  background: var(--color-ground);
  color: var(--color-ink);
  font-family: inherit;
  font-size: var(--text-s);
  font-weight: 500;
  border: var(--rule) solid var(--color-ink);   /* width never changes between states */
  border-radius: 0;
  outline: 2px solid transparent;               /* reserved so focus adds no geometry */
  cursor: pointer;
}
.field select:hover { background: var(--color-panel); }
.field select:focus-visible { outline: 2px solid var(--color-accent); outline-offset: 1px; }
.field select:disabled { opacity: 0.55; cursor: not-allowed; }
.field__help { min-height: 1lh; font-size: var(--text-2xs); color: var(--color-label); }

footer {
  border-block-start: 2px solid var(--color-ink);
  margin-block-start: var(--space-xl);
  padding-block: var(--space-s) var(--space-xl);
  font-size: var(--text-xs);
  color: var(--color-label);
  max-width: var(--measure);
}
a { color: var(--color-accent); text-decoration-thickness: 1px; text-underline-offset: 2px; }
a:hover { text-decoration-thickness: 2px; }
a:focus-visible { outline: 2px solid var(--color-accent); outline-offset: 2px; }
a:active { color: var(--color-ink); }

@media (max-width: 60rem) {
  .facts { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 48rem) {
  .row__pair, .row--flip .row__pair { grid-template-columns: minmax(0, 1fr); direction: ltr; }
  :root { --text-3xl: 3rem; --text-2xl: 2rem; --text-xl: 1.5rem; --text-l: 1.25rem; }
  .row { padding-block: var(--space-l); }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
}
</style></head><body>
<div class="shell">

<header class="masthead">
  <div class="masthead__bar">
    <h1>NFL Offensive Performance</h1>
    <span class="span">__SPAN__ regular seasons &middot; nflverse</span>
  </div>
  <p class="thesis">The yardage leaders and the efficiency leaders are not the same players. Every
     row below shows both, for the same group, side by side.</p>
  <p>Volume answers who was used the most. Efficiency answers who did the most with it. A dashboard
     that shows only the first one flatters the players with the most attempts.</p>

  <dl class="facts">
    <div class="fact"><dt>Seasons</dt><dd>__SEASONS__</dd></div>
    <div class="fact"><dt>Regular-season player-weeks</dt><dd>__RECORD_COUNT__</dd></div>
    <div class="fact"><dt>__LATEST__ players charted</dt><dd>__PLAYERS__</dd></div>
    <div class="fact"><dt>Teams</dt><dd>__TEAMS__</dd></div>
  </dl>

  <div class="controls">
    <div class="field">
      <label for="selYear">Season</label>
      <select id="selYear"></select>
      <span class="field__help"></span>
    </div>
    <div class="field">
      <label for="selPos">Receiver position</label>
      <select id="selPos">
        <option value="ALL">All</option><option value="WR">WR</option>
        <option value="RB">RB</option><option value="TE">TE</option>
      </select>
      <span class="field__help" id="posHelp"></span>
    </div>
  </div>
</header>

<section class="row">
  <p class="row__index">01</p>
  <h2 class="row__title">Passing</h2>
  <p class="row__lede">Total yards rewards volume and a healthy season. EPA asks whether those yards
     moved the game — down, distance and field position included.</p>
  <div class="row__pair">
    <div>
      <p class="half__label">Volume &mdash; passing yards</p>
      <div id="cPassVol" class="chart"></div>
      <p class="half__note">Top 10 quarterbacks by total passing yards.</p>
    </div>
    <div>
      <p class="half__label">Efficiency &mdash; passing EPA</p>
      <div id="cPassEff" class="chart"></div>
      <p class="half__note">Same season, 200+ attempts. Bars in red where the ranking disagrees with
         the volume list.</p>
    </div>
  </div>
</section>

<section class="row row--flip">
  <p class="row__index">02</p>
  <h2 class="row__title">Rushing</h2>
  <p class="row__lede">Carries are a coaching decision as much as a talent signal, so yards per carry
     is the check on the yardage table.</p>
  <div class="row__pair">
    <div>
      <p class="half__label">Volume &mdash; rushing yards</p>
      <div id="cRushVol" class="chart"></div>
      <p class="half__note">Top 10 running backs by total rushing yards.</p>
    </div>
    <div>
      <p class="half__label">Efficiency &mdash; yards per carry</p>
      <div id="cRushEff" class="chart"></div>
      <p class="half__note">Same players, so the two bars are directly comparable. 100+ carries.</p>
    </div>
  </div>
</section>

<section class="row">
  <p class="row__index">03</p>
  <h2 class="row__title">Receiving</h2>
  <p class="row__lede">Targets are opportunity. The scatter separates receivers who earned their
     yardage from receivers who were simply thrown at often.</p>
  <div class="row__pair">
    <div>
      <p class="half__label">Volume &mdash; receiving yards</p>
      <div id="cRecvVol" class="chart"></div>
      <p class="half__note">Top 10 by total receiving yards for the selected position.</p>
    </div>
    <div>
      <p class="half__label">Efficiency &mdash; targets against yards</p>
      <div id="cRecvEff" class="chart"></div>
      <p class="half__note">40+ targets. Above the line is more yardage than the target count implies.</p>
    </div>
  </div>
</section>

<section class="row row--flip">
  <p class="row__index">04</p>
  <h2 class="row__title">The league</h2>
  <p class="row__lede">Both halves of the same four seasons: how the balance of the offence sat, and
     how far apart the two rankings actually fall.</p>
  <div class="row__pair">
    <div>
      <p class="half__label">Pass and run, by season</p>
      <div id="cTrend" class="chart"></div>
      <p class="half__note">League totals across the __SEASONS__ regular seasons in the dataset.</p>
    </div>
    <div>
      <p class="half__label">Where the two lists disagree</p>
      <div id="cDisagree" class="chart"></div>
      <p class="half__note">Each qualifying quarterback's rank by yards against rank by EPA. The line
         is where the two rankings agree; red marks a gap of five places or more.</p>
    </div>
  </div>
</section>

<footer>
  Data: <a href="https://github.com/nflverse">nflverse</a> public player-stats releases, regular
  season only. Aggregated from __RECORD_COUNT__ player-weeks; rate statistics are recomputed from
  totals rather than averaged. Built by Che-Wei (Jarvis) Lee &middot;
  <a href="https://github.com/JarvisLee511/nfl-offensive-analytics">source</a>.
</footer>

</div>
<script>
const DATA = __RECORDS__;
const TREND = __TREND__;

/* One accent. Positions are faceted by control, not encoded in colour: four
   category colours would be three more than this recipe allows. */
const token = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
const INK = token("--color-ink"), ACCENT = token("--color-accent"),
      MARK = token("--color-mark"), RULE = token("--color-rule"),
      LABEL = token("--color-label"), FONT = token("--font-body");

const base = () => ({
  paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
  font: { family: FONT, size: 11, color: LABEL },
  margin: { l: 116, r: 52, t: 8, b: 32 },
  showlegend: false,
  hoverlabel: { bgcolor: "#FAF9F8", bordercolor: INK, font: { family: FONT, color: INK, size: 12 } },
  xaxis: { gridcolor: RULE, zeroline: false, showline: false, ticks: "outside", tickcolor: RULE, ticklen: 4 },
  yaxis: { gridcolor: RULE, zeroline: false, showline: false, ticks: "", automargin: true },
});
const CFG = { displayModeBar: false, responsive: true };

const yearsAvailable = [...new Set(DATA.map((r) => r.yr))].sort((a, b) => b - a);
const selYear = document.getElementById("selYear");
selYear.innerHTML = yearsAvailable.map((y) => `<option value="${y}">${y}</option>`).join("");

const topBy = (yr, metric, test, n = 10) =>
  DATA.filter((r) => r.yr == yr && test(r) && r[metric] != null)
      .sort((a, b) => b[metric] - a[metric]).slice(0, n);

function bars(div, rows, metric, { highlight = new Set(), fmt = (v) => v.toLocaleString() } = {}) {
  const r = [...rows].reverse();
  Plotly.react(div, [{
    type: "bar", orientation: "h",
    x: r.map((d) => d[metric]),
    y: r.map((d) => `${d.name} (${d.team})`),
    marker: { color: r.map((d) => (highlight.has(d.name) ? ACCENT : INK)) },
    text: r.map((d) => fmt(d[metric])), textposition: "outside",
    textfont: { family: FONT, size: 11, color: LABEL }, cliponaxis: false,
    hovertemplate: "<b>%{y}</b><br>%{x}<extra></extra>",
  }], base(), CFG);
}

function render() {
  const yr = selYear.value;
  const pos = document.getElementById("selPos").value;
  const isQB = (r) => r.pos == "QB";
  const isRB = (r) => r.pos == "RB";
  const recTest = pos == "ALL" ? (r) => ["WR", "RB", "TE"].includes(r.pos) : (r) => r.pos == pos;
  document.getElementById("posHelp").textContent =
    pos == "ALL" ? "WR, RB and TE together" : `${pos} only`;

  // --- 01 passing: volume, then the EPA list with the newcomers marked
  const passVol = topBy(yr, "py", isQB);
  const passEff = topBy(yr, "pepa", (r) => isQB(r) && r.att >= 200);
  const volNames = new Set(passVol.map((d) => d.name));
  bars("cPassVol", passVol, "py");
  bars("cPassEff", passEff, "pepa", {
    highlight: new Set(passEff.filter((d) => !volNames.has(d.name)).map((d) => d.name)),
    fmt: (v) => v.toFixed(1),
  });

  // --- 02 rushing: the same ten players, yards then yards per carry
  const rushVol = topBy(yr, "ry", isRB);
  const withYpc = rushVol.filter((d) => d.car >= 100)
    .map((d) => ({ ...d, ypc: d.ry / d.car }))
    .sort((a, b) => b.ypc - a.ypc);
  const bestYpc = withYpc.length ? withYpc[0].name : null;
  bars("cRushVol", rushVol, "ry");
  bars("cRushEff", withYpc, "ypc", {
    highlight: new Set([bestYpc]), fmt: (v) => v.toFixed(2),
  });

  // --- 03 receiving: volume, then targets against yards
  bars("cRecvVol", topBy(yr, "recy", recTest), "recy");
  const rs = DATA.filter((r) => r.yr == yr && r.tgt >= 40 && recTest(r));
  const fit = (() => {                       // least squares through the cloud
    const n = rs.length; if (!n) return null;
    const sx = rs.reduce((a, d) => a + d.tgt, 0), sy = rs.reduce((a, d) => a + d.recy, 0);
    const sxx = rs.reduce((a, d) => a + d.tgt * d.tgt, 0);
    const sxy = rs.reduce((a, d) => a + d.tgt * d.recy, 0);
    const m = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    return { m, b: (sy - m * sx) / n };
  })();
  const xs = rs.map((d) => d.tgt);
  const traces = [{
    type: "scatter", mode: "markers",
    x: xs, y: rs.map((d) => d.recy),
    customdata: rs.map((d) => `${d.name} (${d.team})`),
    marker: {
      size: 7,
      color: rs.map((d) => (fit && d.recy > fit.m * d.tgt + fit.b ? ACCENT : MARK)),
      line: { width: 0 },
    },
    hovertemplate: "<b>%{customdata}</b><br>%{x} targets, %{y} yards<extra></extra>",
  }];
  if (fit) {
    const x0 = Math.min(...xs), x1 = Math.max(...xs);
    traces.push({
      type: "scatter", mode: "lines", x: [x0, x1],
      y: [fit.m * x0 + fit.b, fit.m * x1 + fit.b],
      line: { color: INK, width: 1, dash: "dot" }, hoverinfo: "skip",
    });
  }
  Plotly.react("cRecvEff", traces, {
    ...base(), margin: { l: 56, r: 28, t: 8, b: 40 },
    xaxis: { ...base().xaxis, title: { text: "targets", font: { size: 10 } } },
    yaxis: { ...base().yaxis, title: { text: "receiving yards", font: { size: 10 } }, ticks: "outside", tickcolor: RULE, ticklen: 4 },
  }, CFG);

  // --- 04b rank against rank
  const byYards = topBy(yr, "py", (r) => isQB(r) && r.att >= 200, 40);
  const byEpa = [...byYards].sort((a, b) => b.pepa - a.pepa);
  const epaRank = new Map(byEpa.map((d, i) => [d.name, i + 1]));
  const pts = byYards.map((d, i) => ({ name: `${d.name} (${d.team})`, yards: i + 1, epa: epaRank.get(d.name) }));
  const lim = pts.length + 0.5;
  Plotly.react("cDisagree", [
    { type: "scatter", mode: "lines", x: [0.5, lim], y: [0.5, lim],
      line: { color: RULE, width: 1 }, hoverinfo: "skip" },
    { type: "scatter", mode: "markers",
      x: pts.map((p) => p.yards), y: pts.map((p) => p.epa),
      customdata: pts.map((p) => p.name),
      marker: {
        size: 7,
        color: pts.map((p) => (Math.abs(p.yards - p.epa) >= 5 ? ACCENT : MARK)),
        line: { width: 0 },
      },
      hovertemplate: "<b>%{customdata}</b><br>yards rank %{x}, EPA rank %{y}<extra></extra>" },
  ], {
    ...base(), margin: { l: 56, r: 28, t: 8, b: 40 },
    xaxis: { ...base().xaxis, title: { text: "rank by yards", font: { size: 10 } }, range: [0.5, lim] },
    yaxis: { ...base().yaxis, title: { text: "rank by EPA", font: { size: 10 } }, range: [lim, 0.5], ticks: "outside", tickcolor: RULE, ticklen: 4 },
  }, CFG);
}

// league trend — static across seasons, so drawn once
Plotly.react("cTrend", [
  { type: "scatter", mode: "lines+markers", x: TREND.seasons, y: TREND.passing,
    name: "passing", line: { color: INK, width: 2 }, marker: { size: 5, color: INK },
    hovertemplate: "%{x}: %{y:,} passing yards<extra></extra>" },
  { type: "scatter", mode: "lines+markers", x: TREND.seasons, y: TREND.rushing,
    name: "rushing", line: { color: ACCENT, width: 2 }, marker: { size: 5, color: ACCENT },
    hovertemplate: "%{x}: %{y:,} rushing yards<extra></extra>" },
], {
  ...base(), margin: { l: 64, r: 72, t: 8, b: 32 },
  // Numeric, not category: on a category axis an annotation's x is a category
  // INDEX, so x=2024 asks for the 2024th category and stretches the range.
  xaxis: { ...base().xaxis, dtick: 1, tickformat: "d" },
  yaxis: { ...base().yaxis, ticks: "outside", tickcolor: RULE, ticklen: 4 },
  annotations: [
    { x: TREND.seasons.at(-1), y: TREND.passing.at(-1), text: "passing", showarrow: false,
      xanchor: "left", xshift: 8, font: { family: FONT, size: 11, color: INK } },
    { x: TREND.seasons.at(-1), y: TREND.rushing.at(-1), text: "rushing", showarrow: false,
      xanchor: "left", xshift: 8, font: { family: FONT, size: 11, color: ACCENT } },
  ],
}, CFG);

selYear.addEventListener("change", render);
document.getElementById("selPos").addEventListener("change", render);
render();
</script></body></html>"""

html = (html
        .replace("__RECORDS__", json.dumps(records))
        .replace("__TREND__", json.dumps(TREND))
        .replace("__RECORD_COUNT__", KP["records"])
        .replace("__SEASONS__", str(KP["seasons"]))
        .replace("__PLAYERS__", str(KP["players"]))
        .replace("__TEAMS__", str(KP["teams"]))
        .replace("__LATEST__", str(KP["latest"]))
        .replace("__SPAN__", KP["span"]))
# Placeholders are __UPPER_SNAKE__; a bare "__" test would also catch every BEM
# class name in the stylesheet, which is why this matches the pattern instead.
_left = re.findall(r"__[A-Z][A-Z_]*__", html)
assert not _left, f"unfilled template placeholders: {sorted(set(_left))}"

# The fourth-down report is the front page now (src/report.py); this dashboard is
# the other half of the project and lives one click away.
outdir = Path(work) / "docs"
outdir.mkdir(exist_ok=True)
out = outdir / "dashboard.html"
out.write_text(html, encoding="utf-8")
print(f"WROTE {out} ({out.stat().st_size / 1024:.0f} KB) | {len(records)} season-player rows"
      f" | {KP['records']} regular-season player-weeks")
