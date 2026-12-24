"""What coaches actually do on fourth down, before any model has an opinion.

This is the descriptive half of the analysis and it sets up the question the
decision model answers. Two facts come out of it:

  - Fourth-down aggression rose 61% between 2015 and 2024, and then stopped
    rising around 2020. A four-season window cannot see this at all, which is
    why the trend is read over ten.
  - Both halves of the field moved — 20% to 29% in the opponent's half, 6% to 11%
    in a team's own — and they are still far apart. On fourth-and-1 teams go
    82-84% of the time inside the opponent's 40 and 39% from their own 21-40:
    same distance, wildly different behaviour.

The second fact is the one worth modelling: short yardage from a team's own 21-40
is where the largest single disagreement between the model and the coaches sits.

    python -m src.behaviour
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA, OUTPUTS, REPORT_SEASONS

DIST_BINS = [0, 1, 2, 3, 5, 10, 99]
DIST_LABELS = ["1", "2", "3", "4-5", "6-10", "11+"]
# Named from the ball-carrier's perspective: yardline_100 counts down to the
# opponent's end zone, so a low number is deep in their half.
ZONE_BINS = [0, 20, 40, 60, 80, 100]
ZONE_LABELS = ["opp 1-20", "opp 21-40", "mid 41-60", "own 21-40", "own 1-20"]


def load() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "fourth_downs.parquet")
    d["go"] = (d["choice"] == "go").astype(int)
    d["dist"] = pd.cut(d["ydstogo"], DIST_BINS, labels=DIST_LABELS)
    d["zone"] = pd.cut(d["yardline_100"], ZONE_BINS, labels=ZONE_LABELS)
    return d


def trend(pbp_fourth_downs: pd.DataFrame) -> pd.DataFrame:
    """Go-for-it rate by season. Needs the full fitting window, not just the
    reporting window, or the trend is invisible."""
    return (pbp_fourth_downs.groupby("season")
            .agg(fourth_downs=("go", "size"), go_rate=("go", "mean"))
            .reset_index())


def trend_by_half(pbp_fourth_downs: pd.DataFrame) -> pd.DataFrame:
    """The same trend split at midfield.

    The tempting reading of the field-position grid is that a team's own half
    never moved. It did, and by more in relative terms, so the split is computed
    here rather than inferred from a grid that has no years in it.
    """
    half = np.where(pbp_fourth_downs["yardline_100"] > 50, "own", "opp")
    return (pbp_fourth_downs.assign(half=half).groupby(["season", "half"])
            .agg(fourth_downs=("go", "size"), go_rate=("go", "mean"))
            .reset_index())


def grid(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Go rate and sample size by distance and field position."""
    rate = d.pivot_table(index="dist", columns="zone", values="go",
                         aggfunc="mean", observed=True)
    n = d.pivot_table(index="dist", columns="zone", values="go",
                      aggfunc="size", observed=True)
    return rate, n


def by_team(d: pd.DataFrame) -> pd.DataFrame:
    """Team go rates, restricted to the situations where going is a live option.

    Ranking teams on all fourth downs mostly ranks them on how often they
    happened to face fourth-and-14 from their own 8, which is not a decision.
    """
    live = d[(d["ydstogo"] <= 3) & (d["yardline_100"] <= 70)]
    out = (live.groupby("posteam")
           .agg(live_fourth_downs=("go", "size"), go_rate=("go", "mean"))
           .reset_index()
           .sort_values("go_rate", ascending=False))
    return out


def main() -> None:
    from src.data import load_pbp

    d = load()
    print(f"fourth downs {min(REPORT_SEASONS)}-{max(REPORT_SEASONS)}: {len(d):,}")
    print(d["choice"].value_counts().to_string(), "\n")

    # the trend needs the full fitting window
    pbp = load_pbp()
    f4 = pbp[(pbp["down"] == 4) & pbp["play_type"].isin(["run", "pass", "punt", "field_goal"])].copy()
    f4 = f4[f4["yardline_100"].between(1, 99) & f4["ydstogo"].between(1, 30)]
    f4["go"] = f4["play_type"].isin(["run", "pass"]).astype(int)
    t = trend(f4)
    t.to_csv(OUTPUTS / "behaviour_trend.csv", index=False)
    print("go-for-it rate by season")
    for _, r in t.iterrows():
        print(f"  {int(r.season)}  {int(r.fourth_downs):5,d}  {r.go_rate:5.1%}")
    print(f"  2015 -> 2024: {t.go_rate.iloc[0]:.1%} -> {t.go_rate.iloc[-1]:.1%} "
          f"({t.go_rate.iloc[-1] / t.go_rate.iloc[0] - 1:+.0%} relative)")
    h = trend_by_half(f4)
    h.to_csv(OUTPUTS / "behaviour_trend_by_half.csv", index=False)
    for half, name in (("opp", "opponent's half"), ("own", "own half")):
        r = h[h.half == half].go_rate
        print(f"  {name}: {r.iloc[0]:.1%} -> {r.iloc[-1]:.1%}")
    print()

    rate, n = grid(d)
    rate.to_csv(OUTPUTS / "behaviour_grid_rate.csv")
    n.to_csv(OUTPUTS / "behaviour_grid_n.csv")
    print("go rate % by distance and field position")
    print((rate * 100).round(0).to_string(na_rep="-"), "\n")

    teams = by_team(d)
    teams.to_csv(OUTPUTS / "behaviour_by_team.csv", index=False)
    print("most and least aggressive on live fourth downs (<=3 to go, inside the 70)")
    print(teams.head(5).to_string(index=False))
    print("  …")
    print(teams.tail(5).to_string(index=False))


if __name__ == "__main__":
    main()
