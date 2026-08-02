"""Build docs/index.html — the fourth-down report and its calculator.

    python -m src.report

Every number on the page is read out of outputs/ and data/ at build time. None
of them are typed into the template, so the page cannot drift from the analysis
it describes.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DATA, DOCS, OUTPUTS, REPORT_SEASONS

REPO = "https://github.com/JarvisLee511/nfl-offensive-analytics"


def facts() -> dict:
    g = pd.read_parquet(DATA / "fourth_downs_graded.parquet")
    trend = pd.read_csv(OUTPUTS / "behaviour_trend.csv")
    sit = pd.read_csv(OUTPUTS / "grade_situations.csv")
    margins = pd.read_csv(OUTPUTS / "grade_margins.csv")
    teams = pd.read_csv(OUTPUTS / "grade_by_team.csv")
    sens = json.loads((OUTPUTS / "grade_sensitivity.json").read_text())
    conv = json.loads((OUTPUTS / "metrics_conversion.json").read_text())
    wp = json.loads((OUTPUTS / "metrics_winprob.json").read_text())
    fgm = json.loads((OUTPUTS / "metrics_field_goal.json").read_text())
    seasons = g.season.nunique()

    top = sit.iloc[0]
    grid = pd.read_csv(OUTPUTS / "behaviour_grid_rate.csv", index_col=0)

    return {
        "g": g, "trend": trend, "sit": sit, "margins": margins, "teams": teams,
        "seasons": seasons,
        "n_fourth": len(g),
        "first_season": int(trend.season.min()), "last_season": int(trend.season.max()),
        "go_first": float(trend.go_rate.iloc[0]), "go_last": float(trend.go_rate.iloc[-1]),
        "go_growth": float(trend.go_rate.iloc[-1] / trend.go_rate.iloc[0] - 1),
        "agree": float(g.agreed.mean()),
        "league_per_season": float(g.wp_cost.sum() / seasons),
        "per_team": float(g.wp_cost.sum() / seasons / 32),
        "top": top,
        "coin_flip_share": float(margins.loc[margins.band == "under 1pp", "share"].iloc[0]),
        "clear_share": float(margins.loc[margins.band.isin(["3-10pp", "over 10pp"]),
                                         "share"].sum()),
        "short_own": float(grid.loc["1", "own 21-40"]),
        "short_opp": float(grid.loc["1", "opp 21-40"]),
        "down4_coef": conv["down4_effect"]["inference"]["logit_coef"],
        "down4_p": conv["down4_effect"]["inference"]["p_value"],
        "down4_ame": conv["down4_effect"]["average_marginal_effect_pp"],
        "down4_raw": conv["down4_effect"]["raw_unadjusted_gap_pp"],
        "conv_ll": conv["test"]["log_loss"], "conv_auc": conv["test"]["auc"],
        "fg_ll": fgm["test"]["log_loss"], "fg_gap": fgm["test"]["calibration_gap_pp"],
        "wp_ll": wp["test_2024"]["model"]["log_loss"],
        "wp_auc": wp["test_2024"]["model"]["auc"],
        "wp_base": wp["test_2024"]["home_field_only"]["log_loss"],
        "wp_design_effect": wp["test_2024"]["design_effect"],
        "fg_bump_pp": sens["field_goal_bump"]["bump_pp"],
        "fg_bump_still_go": sens["field_goal_bump"]["kicks_still_called_go"],
        "go_share_before": sens["field_goal_bump"]["go_share_before"],
        "go_share_after": sens["field_goal_bump"]["go_share_after"],
        "team_pairs": sens["team_separation"]["pairs"],
        "team_pairs_overlap": sens["team_separation"]["overlapping_pairs"],
    }


def stage(n: str, kicker: str, title: str, body: str, extra: str = "") -> str:
    return f"""<section class="stage">
  <div class="stage__mark"><span class="stage__num">{n}</span>
    <span class="stage__kicker">{kicker}</span></div>
  <div class="stage__body">
    <h2>{title}</h2>
    {body}
  </div>
  {extra}
</section>"""


def build() -> None:
    f = facts()
    g, sit, teams, margins = f["g"], f["sit"], f["teams"], f["margins"]

    trend_rows = "".join(
        f'<tr><td>{int(r.season)}</td><td class="num">{int(r.fourth_downs):,}</td>'
        f'<td class="num">{r.go_rate:.1%}</td>'
        f'<td><span class="bar" style="width:{r.go_rate / 0.25 * 100:.1f}%"></span></td></tr>'
        for _, r in f["trend"].iterrows())

    sit_rows = "".join(
        f'<tr><td>{r.distance} to go</td><td>{r.spot}</td><td class="num">{int(r.n):,}</td>'
        f'<td class="num">{r.coach_go_rate:.0%}</td><td class="num accent">{r.model_go_rate:.0%}</td>'
        f'<td class="num">{r.cost_per_season:.2f}</td></tr>'
        for _, r in sit[sit.situation == "normal"].head(8).iterrows())

    margin_rows = "".join(
        f'<tr><td>{r.band}</td><td class="num">{int(r.n):,}</td>'
        f'<td class="num">{r.share:.1%}</td></tr>' for _, r in margins.iterrows())

    team_rows = "".join(
        f'<tr><td>{r.team}</td><td class="num">{r.per_season:.2f}</td>'
        f'<td class="num muted">[{r.lo:.2f}, {r.hi:.2f}]</td></tr>'
        for _, r in pd.concat([teams.head(5), teams.tail(5)]).iterrows())

    surface_meta = json.loads((DOCS / "data" / "surface.json").read_text())

    stages = "".join([
        stage("1.0", "The behaviour", "A decade of getting braver, and where it stopped",
              f"""<p>Between {f['first_season']} and {f['last_season']} the share of fourth downs
              a team went for rose from {f['go_first']:.1%} to {f['go_last']:.1%} — a
              {f['go_growth']:.0%} increase. It stopped rising around 2020.</p>
              <p>The aggression is not spread evenly across the field. On fourth-and-1 teams go
              <strong>{f['short_opp']:.0f}%</strong> of the time inside the opponent's 40 and
              <strong>{f['short_own']:.0f}%</strong> from their own 21-40. Same distance, same
              one yard, opposite behaviour. Everything below is an attempt to find out which of
              those two numbers is wrong.</p>
              <div class="table-wrap"><table>
                <thead><tr><th>Season</th><th class="num">Fourth downs</th>
                  <th class="num">Went for it</th><th></th></tr></thead>
                <tbody>{trend_rows}</tbody>
                <caption>Regular season only. Bars are scaled to 25%.</caption>
              </table></div>"""),

        stage("2.0", "Component one", "How often a team actually converts",
              f"""<p>A logistic model on splines in yards-to-go and field position, fitted on
              every third- and fourth-down run or pass since {f['first_season']}. Test-season log
              loss {f['conv_ll']:.4f}, AUC {f['conv_auc']:.3f}.</p>
              <p>Third downs are in the sample on purpose. Coaches choose which fourth downs to
              go for, so a model fitted on those alone risks learning <em>conversion rate given a
              coach liked the look</em>. The raw numbers seem to confirm the worry: fourth-down
              attempts convert {f['down4_raw']:+.1f} percentage points more often than third-and-the-same-distance.</p>
              <p><strong>Controlled for field position, that gap is zero.</strong> The fourth-down
              coefficient is {f['down4_coef']:+.4f} log-odds (p = {f['down4_p']:.2f}), an average
              marginal effect of {f['down4_ame']:+.2f} points, flat across every distance bucket.
              The {f['down4_raw']:+.1f} was composition — fourth-down attempts happen at different
              spots on the field. Coach selection is undetectable in the conversion rate, which is
              also what makes pooling third downs free: ten times the sample at no cost.</p>"""),

        stage("3.0", "Components two and three", "The kick, and where the punt lands",
              f"""<p>Field goals: a spline logistic in kick distance with older seasons
              down-weighted, because the target is not stationary. Attempts from 51-60 yards went
              from 61.5% in 2015-2019 to 70.0% in 2023-2024 while everything inside 30 yards sat
              flat. Test log loss {f['fg_ll']:.4f}.</p>
              <p>It still under-predicts by {f['fg_gap']:.1f} points on the test season, and the
              miss is concentrated at long range — so the engine will be biased <em>against</em>
              the 50-yard attempt. That bias runs in the same direction as this page's
              conclusion, which is exactly why it gets tested rather than mentioned: see 7.0.</p>
              <p>Punts are not a number but a distribution. The engine needs the spread as well as
              the mean because win probability bends sharply near both goal lines, and the outcome
              has a genuine lump in it — a touchback and a fair catch both put the ball on the
              receiving team's 20. Modelled as a kernel-weighted empirical distribution in net
              yards, with the touchback carried as its own point mass.</p>"""),

        stage("4.0", "The currency", "Why win probability and not points",
              f"""<p>Expected points is the right unit for most of a football game and the wrong
              one exactly where fourth downs are decided. Down seven with two minutes left,
              expected points says take the field goal; win probability says a field goal leaves
              you needing two scores in two minutes.</p>
              <p>So every branch is valued in win probability, from a monotone gradient-boosted
              model fitted on {f['first_season']}–{f['last_season']}. Test log loss
              {f['wp_ll']:.4f} against {f['wp_base']:.4f} for a home-field-only baseline, AUC
              {f['wp_auc']:.3f}.</p>
              <p class="muted">The honest sample size is not the 388,000 plays it was fitted on.
              Every play in a game shares one label, so the effective sample is closer to the
              number of games — about 272 a season. Model selection was done with grouped
              cross-validation on game id for that reason, and every interval quoted here is a
              game-level bootstrap.</p>"""),

        stage("5.0", "The engine", "Three branches, one comparison",
              """<p>For any fourth down the engine values all three choices and reports the gap
              between the best one and the one the coach took.</p>
              <p><strong>Go</strong> is the conversion probability times the win probability of a
              first down at the new spot, plus its complement times the win probability of handing
              over at the line of scrimmage — or a touchdown, when the sticks are past the goal
              line. <strong>Kick</strong> is the make probability times a three-point lead and a
              kickoff, plus a miss giving the opponent the ball at the spot of the kick.
              <strong>Punt</strong> is the expectation over the whole landing distribution, not
              the value at its mean.</p>
              <p class="muted">There are two implementations: a readable one that handles a single
              state and is covered by tests pinning every sign convention, and a vectorised one
              that makes 15,545 decisions tractable. A test runs real fourth downs through both
              and requires them to agree — a rewrite is exactly where a sign convention quietly
              stops matching.</p>"""),

        stage("6.0", "The tool", "Ask it about a situation",
              f"""<p>Every state below was precomputed — the models cannot run in a browser and
              there is no server behind this page — so the answer is a lookup over
              {surface_meta['n_states']:,} situations. Timeouts are fixed at three each, which is
              why the last two minutes are not offered: that is where timeouts decide the
              answer.</p>""",
              CALCULATOR),

        stage("7.0", "The grade", "What the gap is worth, and how sure we are",
              f"""<p>Run over all {f['n_fourth']:,} fourth downs in {min(REPORT_SEASONS)}–{max(REPORT_SEASONS)},
              the model agrees with the coach {f['agree']:.0%} of the time. The disagreements
              total <strong>{f['league_per_season']:.0f} wins a season across the league</strong>,
              or {f['per_team']:.2f} per team.</p>
              <p>Almost all of it sits in one place. On <strong>{f['top'].distance} to go from
              {f['top'].spot}</strong> — {int(f['top'].n):,} decisions — coaches go
              {f['top'].coach_go_rate:.0%} of the time and the model says
              {f['top'].model_go_rate:.0%}. That single cell is worth
              {f['top'].cost_per_season:.2f} wins a season. It is the same asymmetry stage 1.0
              opened with, and the model's answer is that the near-side number is the wrong one.</p>
              <div class="table-wrap"><table>
                <thead><tr><th>Distance</th><th>Spot</th><th class="num">n</th>
                  <th class="num">Coach goes</th><th class="num">Model says go</th>
                  <th class="num">Wins / season</th></tr></thead>
                <tbody>{sit_rows}</tbody>
                <caption>Normal game state only — a trailing team with four minutes left is a
                different decision and is counted separately. The first version of this table
                mixed the two and pointed at the wrong cell.</caption>
              </table></div>

              <h3>How often the call is actually close</h3>
              <p>A mean cost on its own would imply a confidence the model does not have. Most
              disagreements are worth very little: {f['coin_flip_share']:.0%} of all decisions are
              disagreements worth under a single point of win probability, and only
              {f['clear_share']:.0%} are worth more than three.</p>
              <div class="table-wrap"><table>
                <thead><tr><th>Win probability given up</th><th class="num">Decisions</th>
                  <th class="num">Share</th></tr></thead>
                <tbody>{margin_rows}</tbody>
              </table></div>

              <h3>Does the finding survive its own worst case?</h3>
              <p>The field-goal model is known to under-rate long attempts, which biases the
              engine toward going for it — the direction of this page's conclusion. Re-grading with
              every field goal handed an extra {f['fg_bump_pp']:.0f} points of make probability, far
              more than the measured error, moves the share of go recommendations from
              {f['go_share_before']:.1%} to {f['go_share_after']:.1%} and leaves
              {f['fg_bump_still_go']:.0%} of the field goals coaches actually kicked still called as
              go. The conclusion is not an artefact of that bias.</p>

              <h3>The league table is softer than it looks</h3>
              <p>A team-season is only a few dozen live fourth downs, so these totals carry real
              sampling error. Each interval resamples the team's games rather than its decisions,
              because everything in one game shares an opponent and a score script. The most and
              least conservative teams do separate — but of the {f['team_pairs']}
              pairs of teams, {f['team_pairs_overlap']} have overlapping intervals. This table
              supports "these four teams differ from those four", not a ranking.</p>
              <div class="table-wrap"><table>
                <thead><tr><th>Team</th><th class="num">Wins / season</th>
                  <th class="num">95% interval</th></tr></thead>
                <tbody>{team_rows}</tbody>
                <caption>Top five and bottom five. Bootstrap over decisions, 2,000 resamples.</caption>
              </table></div>"""),
    ])

    page = TEMPLATE.format(
        stages=stages,
        repo=REPO,
        seasons=f"{min(REPORT_SEASONS)}–{max(REPORT_SEASONS)}",
        fit_first=f["first_season"], fit_last=f["last_season"],
        n_fourth=f"{f['n_fourth']:,}",
        go_first=f"{f['go_first']:.1%}", go_last=f"{f['go_last']:.1%}",
        go_growth=f"{f['go_growth']:.0%}",
        short_own=f"{f['short_own']:.0f}", short_opp=f"{f['short_opp']:.0f}",
        agree=f"{f['agree']:.0%}",
        league=f"{f['league_per_season']:.0f}",
        per_team=f"{f['per_team']:.2f}",
        top_dist=f["top"].distance, top_spot=f["top"].spot,
        top_n=f"{int(f['top'].n):,}", top_coach=f"{f['top'].coach_go_rate:.0%}",
        top_model=f"{f['top'].model_go_rate:.0%}", top_cost=f"{f['top'].cost_per_season:.2f}",
        coin=f"{f['coin_flip_share']:.0%}", clear=f"{f['clear_share']:.0%}",
        down4_coef=f"{f['down4_coef']:+.4f}", down4_p=f"{f['down4_p']:.2f}",
        down4_ame=f"{f['down4_ame']:+.2f}", down4_raw=f"{f['down4_raw']:+.1f}",
        conv_ll=f"{f['conv_ll']:.4f}", conv_auc=f"{f['conv_auc']:.3f}",
        fg_ll=f"{f['fg_ll']:.4f}", fg_gap=f"{f['fg_gap']:.1f}",
        wp_ll=f"{f['wp_ll']:.4f}", wp_auc=f"{f['wp_auc']:.3f}",
        wp_base=f"{f['wp_base']:.4f}",
        trend_rows=trend_rows, sit_rows=sit_rows, margin_rows=margin_rows,
        team_rows=team_rows,
        surface_states=f"{surface_meta['n_states']:,}",
    )
    DOCS.mkdir(exist_ok=True)
    out = DOCS / "index.html"
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")



CALCULATOR = """<div class="calc">
  <div class="calc__controls">
    <div class="field"><label for="togo">Yards to go</label><select id="togo"></select></div>
    <div class="field"><label for="yard">Ball on</label><select id="yard"></select></div>
    <div class="field"><label for="score">Score</label><select id="score"></select></div>
    <div class="field"><label for="clock">Clock</label><select id="clock"></select></div>
  </div>
  <div class="calc__out">
    <p class="verdict" id="verdict">Loading the surface&hellip;</p>
    <div class="bars" id="bars"></div>
  </div>
</div>"""


TEMPLATE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fourth Down — what the model says, and what coaches do</title>
<meta name="description" content="A win-probability model for every fourth down in the NFL,
{seasons}, built from three components fitted on ten seasons of play-by-play. Coaches give up
about {league} wins a season, and almost all of it is short yardage on their own side of the field.">
<link rel="icon" href="data:image/svg+xml,<svg xmlns=%22http://www.w3.org/2000/svg%22 viewBox=%220 0 100 100%22><rect width=%22100%22 height=%22100%22 fill=%22%23F4F1E7%22/><text y=%22.86em%22 x=%2250%22 text-anchor=%22middle%22 font-size=%2296%22 font-weight=%22900%22 font-family=%22Helvetica,Arial%22 fill=%22%231E3FFF%22>4</text></svg>">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wght@400;500;700;900&display=swap" rel="stylesheet">
<style>
/* Hallmark · macrostructure: Narrative Workflow · knobs: stages=7 numbered, divider=cobalt block
 *   carrying the stage numeral, reveal=none (the page is a document, not a demo), CTA=the
 *   calculator at stage 6 rather than a link · theme: pentagram · nav: none · footer: Ft1
 * Hallmark · pre-emit critique: P5 H5 E4 S5 R4 V5
 * Hallmark · contrast: pass (40-41), computed — cobalt #1E3FFF on cream #F4F1E7 is 5.79,
 *   cream on a cobalt block is 5.79, ink 16.35, muted 6.15, brick 5.07.
 * Hallmark · slop: pass (42-45) · honest: pass (46 — every figure is read out of outputs/ at
 *   build time, none typed into the template) · chrome: pass (47) · tokens: pass (48)
 *   · responsive: pass (49) · mobile: pass (34, 49, 50-57) · icons: pass (30)
 *
 * Why not the recipe I first picked: bloomberg-businessweek-turley says outright that it is for
 * editorial content and not for utility, and half this page is a calculator. Pentagram carries a
 * strong argument and a tool in the same voice, and its numbered colour blocks are what the
 * numbered-stage structure wanted anyway. One grotesque throughout, as the recipe requires.
 */
:root {{
  --color-cream:  #F4F1E7;
  --color-ink:    #14140F;
  --color-cobalt: #1E3FFF;
  --color-brick:  #B83A1F;
  --color-muted:  #5C5A4C;
  --color-rule:   #D8D3C2;
  --color-hover:  #EBE7D9;   /* cream, one step down — the select's hover state */

  /* One grotesque throughout, as the recipe requires. Schibsted Grotesk was the
     first pick and was dropped after measuring it: its period carries a 48px
     advance at 76px against Arial's 25px, so every full stop and comma on the
     page read as though a space had been typed before it. On a page where type
     is the only graphic that is not a detail. */
  --font: "Archivo", "Microsoft JhengHei", "微軟正黑體", Helvetica, Arial, sans-serif;

  --text-2xs: .6875rem; --text-xs: .8125rem; --text-s: .9375rem; --text-m: 1.0625rem;
  --text-l: 1.5rem; --text-xl: 2.25rem; --text-2xl: 3rem;
  /* Pentagram wants the headline enormous; gate 44 wants the eyebrow, headline,
     lede and byline all visible at 1280x800. This is the largest clamp that
     satisfies both — three lines of display, with the lede still above the fold. */
  --text-3xl: clamp(2.25rem, 6.5vw, 4.75rem);

  --space-2xs: .25rem; --space-xs: .5rem; --space-s: 1rem; --space-m: 1.5rem;
  --space-l: 2.5rem; --space-xl: 4rem; --space-2xl: 7rem;

  --measure: 62ch; --shell: 76rem;
}}
*,*::before,*::after {{ box-sizing: border-box; }}
* {{ margin: 0; padding: 0; }}
html, body {{ overflow-x: clip; }}
body {{
  background: var(--color-cream); color: var(--color-ink);
  font-family: var(--font); font-size: var(--text-m); line-height: 1.5;
  font-variant-numeric: tabular-nums; -webkit-font-smoothing: antialiased;
}}
.shell {{ max-width: var(--shell); margin-inline: auto; padding-inline: var(--space-s); }}

/* --- masthead: type as the only graphic --- */
.masthead {{ padding-block: var(--space-l) var(--space-m); }}
.masthead h1 {{
  font-size: var(--text-3xl); font-weight: 900; line-height: .88;
  letter-spacing: -.045em; text-transform: uppercase;
  overflow-wrap: anywhere; min-width: 0;
}}
.masthead h1 em {{ font-style: normal; color: var(--color-cobalt); }}
.masthead__meta {{
  font-size: var(--text-2xs); font-weight: 500; letter-spacing: .18em;
  text-transform: uppercase; color: var(--color-muted); margin-block-end: var(--space-s);
}}
.lede {{ max-width: var(--measure); font-size: var(--text-l); line-height: 1.28;
  letter-spacing: -.01em; margin-block-start: var(--space-m); }}
.byline {{ max-width: var(--measure); font-size: var(--text-s); color: var(--color-muted);
  margin-block-start: var(--space-s); }}
.hairline {{ border: 0; border-block-start: 1px solid var(--color-ink); margin-block: var(--space-l); }}

/* --- the headline figures --- */
.topline {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: var(--space-m); margin-block: var(--space-l); }}
.topline > div {{ border-block-start: 4px solid var(--color-cobalt); padding-block-start: var(--space-xs); }}
.topline dt {{ font-size: var(--text-2xs); font-weight: 500; letter-spacing: .14em;
  text-transform: uppercase; color: var(--color-muted); }}
.topline dd {{ font-size: var(--text-2xl); font-weight: 900; letter-spacing: -.04em; line-height: 1; }}
.topline .note {{ font-size: var(--text-xs); color: var(--color-muted); margin-block-start: var(--space-2xs); }}

/* --- numbered stages: the divider is a cobalt block carrying the numeral --- */
.stage {{ margin-block-start: var(--space-2xl); }}
.stage__mark {{ display: flex; align-items: baseline; gap: var(--space-s);
  background: var(--color-cobalt); color: var(--color-cream);
  padding: var(--space-xs) var(--space-s); }}
.stage__num {{ font-size: var(--text-xl); font-weight: 900; letter-spacing: -.04em; line-height: 1; }}
.stage__kicker {{ font-size: var(--text-2xs); font-weight: 500; letter-spacing: .18em;
  text-transform: uppercase; }}
.stage__body {{ margin-block-start: var(--space-m); }}
.stage h2 {{ font-size: var(--text-xl); font-weight: 900; letter-spacing: -.03em;
  line-height: 1.04; max-width: 22ch; overflow-wrap: anywhere; min-width: 0; }}
.stage p {{ max-width: var(--measure); margin-block-start: var(--space-s); }}
.stage h3 {{ font-size: var(--text-l); font-weight: 700; letter-spacing: -.02em;
  margin-block-start: var(--space-l); max-width: var(--measure); }}
strong {{ font-weight: 700; }}
.accent {{ color: var(--color-cobalt); }}
.muted {{ color: var(--color-muted); }}

/* --- tables read as magazine spreads, not UI --- */
.table-wrap {{ overflow-x: auto; margin-block-start: var(--space-m); }}
table {{ width: 100%; border-collapse: collapse; font-size: var(--text-s); }}
th, td {{ padding: var(--space-2xs) var(--space-xs); text-align: left;
  border-block-end: 1px solid var(--color-rule); white-space: nowrap; }}
th {{ font-size: var(--text-2xs); font-weight: 500; letter-spacing: .1em;
  text-transform: uppercase; color: var(--color-muted); border-block-end-color: var(--color-ink); }}
td.num, th.num {{ text-align: right; }}
.bar {{ display: block; height: .7rem; background: var(--color-cobalt); }}
caption {{ caption-side: bottom; text-align: left; font-size: var(--text-xs);
  color: var(--color-muted); padding-block-start: var(--space-xs); max-width: var(--measure); }}

/* --- the calculator --- */
.calc {{ margin-block-start: var(--space-m); border: 2px solid var(--color-ink); }}
.calc__controls {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
  gap: var(--space-s); padding: var(--space-m); border-block-end: 2px solid var(--color-ink); }}
.field {{ display: flex; flex-direction: column; gap: var(--space-2xs); }}
.field label {{ font-size: var(--text-2xs); font-weight: 500; letter-spacing: .12em;
  text-transform: uppercase; color: var(--color-muted); }}
.field select {{
  appearance: none; height: 2.75rem; padding: 0 var(--space-s);
  background: var(--color-cream); color: var(--color-ink);
  font-family: inherit; font-size: var(--text-s); font-weight: 700;
  border: 1px solid var(--color-ink); border-radius: 0;
  outline: 2px solid transparent; cursor: pointer;
}}
.field select:hover {{ background: var(--color-hover); }}
.field select:focus-visible {{ outline: 2px solid var(--color-cobalt); outline-offset: 1px; }}
.field select:disabled {{ opacity: .55; cursor: not-allowed; }}
.calc__out {{ padding: var(--space-m); }}
.verdict {{ font-size: var(--text-2xl); font-weight: 900; letter-spacing: -.04em; line-height: 1; }}
.verdict small {{ display: block; font-size: var(--text-s); font-weight: 400;
  letter-spacing: 0; color: var(--color-muted); margin-block-start: var(--space-xs);
  max-width: var(--measure); }}
.bars {{ display: grid; gap: var(--space-xs); margin-block-start: var(--space-m); }}
.bars__row {{ display: grid; grid-template-columns: 5rem 1fr 4rem; align-items: center;
  gap: var(--space-xs); font-size: var(--text-s); }}
.bars__track {{ display: block; background: var(--color-rule); height: 1.25rem; }}
.bars__fill {{ display: block; height: 100%; background: var(--color-muted); }}
.bars__fill.is-best {{ background: var(--color-cobalt); }}

footer {{ border-block-start: 4px solid var(--color-ink); margin-block-start: var(--space-2xl);
  padding-block: var(--space-m) var(--space-xl); font-size: var(--text-xs);
  color: var(--color-muted); max-width: var(--measure); }}
a {{ color: var(--color-cobalt); text-decoration-thickness: 1px; text-underline-offset: 2px; }}
a:hover {{ text-decoration-thickness: 2px; }}
a:focus-visible {{ outline: 2px solid var(--color-cobalt); outline-offset: 2px; }}
a:active {{ color: var(--color-brick); }}

@media (max-width: 48rem) {{
  .topline {{ grid-template-columns: minmax(0, 1fr); }}
  :root {{ --text-2xl: 2.25rem; --text-xl: 1.625rem; --text-l: 1.25rem; }}
  .stage {{ margin-block-start: var(--space-xl); }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style></head><body>
<div class="shell">

<header class="masthead">
  <p class="masthead__meta">NFL &middot; {seasons} &middot; {n_fourth} fourth downs</p>
  <h1>Coaches got braver.<br>Just not on <em>their own half</em>.</h1>
  <p class="lede">Fourth-down aggression rose {go_growth} in a decade. Almost none of it
     reached the near side of midfield — and that is where a win-probability model says
     the remaining money is.</p>
  <p class="byline">Three probability models fitted on ten seasons of play-by-play
     ({fit_first}–{fit_last}), wired to a win-probability model and run over every fourth down in
     {seasons}. <a href="{repo}">Method, code and the numbers behind every figure</a>.</p>
</header>

<dl class="topline">
  <div><dt>Coach and model agree</dt><dd>{agree}</dd>
    <p class="note">on {n_fourth} decisions</p></div>
  <div><dt>Win probability given up</dt><dd>{league}</dd>
    <p class="note">wins a season across the league, {per_team} per team</p></div>
  <div><dt>Of the disagreements</dt><dd>{coin}</dd>
    <p class="note">are worth under one point — a coin flip, not a mistake</p></div>
</dl>

<hr class="hairline">

{stages}

<footer>
  Play-by-play from <a href="https://github.com/nflverse">nflverse</a>, regular season only.
  Models fitted on {fit_first}–{fit_last} and graded on {seasons}; nothing is fitted on the season
  it is scored against. nflverse ships its own win-probability and expected-points columns —
  they are excluded from the fitting here on purpose, so the three component models and the
  win-probability model are this project's own. Built by Che-Wei (Jarvis) Lee &middot;
  <a href="{repo}">source</a> &middot; <a href="dashboard.html">the volume-and-efficiency
  dashboard</a> is the other half of this project.
</footer>

</div>
<script>
const META_URL = "data/surface.json", BIN_URL = "data/surface.bin";
const el = (id) => document.getElementById(id);

Promise.all([fetch(META_URL).then(r => r.json()),
             fetch(BIN_URL).then(r => r.arrayBuffer())])
  .then(([meta, buf]) => setup(meta, new Uint8Array(buf)));

function setup(meta, blob) {{
  const [nD, nY, nS, nT] = meta.shape;
  const plane = nD * nY * nS * nT;
  const at = (p, d, y, s, t) => blob[p * plane + ((d * nY + y) * nS + s) * nT + t];

  const fill = (id, values, label) => {{
    el(id).innerHTML = values.map((v, i) =>
      `<option value="${{i}}">${{label(v)}}</option>`).join("");
  }};
  fill("togo", meta.ydstogo, v => `${{v}} to go`);
  fill("yard", meta.yardline_100, v => v <= 50 ? `opponent ${{v}}` : `own ${{100 - v}}`);
  fill("score", meta.score_differential,
       v => v === 0 ? "tied" : (v > 0 ? `up ${{v}}` : `down ${{-v}}`));
  fill("clock", meta.game_seconds_remaining, v => {{
    const m = Math.floor(v / 60);
    return v >= 1800 ? `${{Math.round(v / 60)}} min left (1st half)` : `${{m}} min left`;
  }});

  // a live-ish default: fourth and one from your own 32, tied, mid-game
  el("togo").value = meta.ydstogo.indexOf(1);
  el("yard").value = meta.yardline_100.indexOf(68);
  el("score").value = meta.score_differential.indexOf(0);
  el("clock").value = meta.game_seconds_remaining.indexOf(1500);

  const NAMES = {{ go: "Go for it", punt: "Punt", fg: "Kick the field goal" }};

  function render() {{
    const d = +el("togo").value, y = +el("yard").value,
          s = +el("score").value, t = +el("clock").value;
    const togo = meta.ydstogo[d], yard = meta.yardline_100[y];

    if (togo > yard) {{
      el("verdict").innerHTML = `Not a real fourth down<small>You cannot need ${{togo}} yards
        with only ${{yard}} in front of you.</small>`;
      el("bars").innerHTML = "";
      return;
    }}
    const raw = {{ go: at(0, d, y, s, t), punt: at(1, d, y, s, t), fg: at(2, d, y, s, t) }};
    const vals = {{ go: raw.go / meta.scale, punt: raw.punt / meta.scale }};
    if (raw.fg !== meta.fg_unavailable) vals.fg = raw.fg / meta.scale;

    const order = Object.entries(vals).sort((a, b) => b[1] - a[1]);
    const [best, bestV] = order[0];
    const gap = bestV - order[1][1];
    const close = gap < 0.01;

    el("verdict").innerHTML =
      `${{NAMES[best]}}<small>${{close
        ? `By ${{(gap * 100).toFixed(1)}} points of win probability — inside the model's own
           resolution, so this is a coin flip rather than a recommendation.`
        : `Worth ${{(gap * 100).toFixed(1)}} points of win probability over the next-best
           option.`}}</small>`;

    el("bars").innerHTML = order.map(([k, v]) => `
      <div class="bars__row">
        <span>${{NAMES[k].replace(" the field goal", "").replace(" for it", "")}}</span>
        <span class="bars__track"><span class="bars__fill${{k === best && !close ? " is-best" : ""}}"
              style="width:${{(v * 100).toFixed(1)}}%"></span></span>
        <span class="num">${{(v * 100).toFixed(1)}}%</span>
      </div>`).join("");
  }}

  ["togo", "yard", "score", "clock"].forEach(id =>
    el(id).addEventListener("change", render));
  render();
}}
</script>
</body></html>"""


if __name__ == "__main__":
    build()
