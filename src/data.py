"""Fetch nflverse play-by-play and derive the tables the models train on.

The raw play-by-play is ~20 MB per season and is not committed; what lands in
the repo is the derived set, which is small enough to read in a browser tab.

    python -m src.data            # fetch anything missing, then build
    python -m src.data --rebuild  # rebuild the derived tables from cached raw
"""
from __future__ import annotations

import argparse
import urllib.request

import pandas as pd

from src.config import (
    DATA,
    DATA_RAW,
    FIT_SEASONS,
    PBP_COLS,
    PBP_URL,
    REPORT_SEASONS,
)


def fetch(seasons=FIT_SEASONS) -> None:
    for season in seasons:
        dest = DATA_RAW / f"pbp_{season}.parquet"
        if dest.exists():
            continue
        url = PBP_URL.format(season=season)
        print(f"  downloading {season} …", end="", flush=True)
        urllib.request.urlretrieve(url, dest)
        print(f" {dest.stat().st_size / 1_048_576:.1f} MB")


def load_pbp(seasons=FIT_SEASONS) -> pd.DataFrame:
    """Regular-season plays only, with the columns the analysis uses."""
    frames = []
    for season in seasons:
        path = DATA_RAW / f"pbp_{season}.parquet"
        available = pd.read_parquet(path, columns=None).columns
        cols = [c for c in PBP_COLS if c in available]
        d = pd.read_parquet(path, columns=cols)
        frames.append(d[d["season_type"] == "REG"])
    return pd.concat(frames, ignore_index=True)


def _game_winner(pbp: pd.DataFrame) -> pd.DataFrame:
    """Did the team with the ball go on to win? The label for the win-probability
    model. Ties are dropped rather than counted as half a win: there are very few
    of them and a 0.5 label is not a Bernoulli outcome."""
    games = (pbp.groupby("game_id")
             .agg(home_team=("home_team", "first"), away_team=("away_team", "first"),
                  home_final=("home_score", "max"), away_final=("away_score", "max"))
             .reset_index())
    games = games[games["home_final"] != games["away_final"]]
    games["winner"] = games["home_team"].where(
        games["home_final"] > games["away_final"], games["away_team"])
    return games[["game_id", "winner"]]


def build_conversion_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Run/pass plays on third and fourth down — the sample the conversion model
    learns from.

    Third downs are included deliberately. Fourth-down attempts are chosen by
    coaches, so fitting on them alone risks learning "conversion rate given a
    coach liked the look", not "conversion rate". Third-and-X is far less
    selected. `down` is carried as a feature so the data decides how much the two
    actually differ instead of the modeller assuming it.
    """
    d = pbp[pbp["down"].isin([3, 4]) & pbp["play_type"].isin(["run", "pass"])].copy()
    d = d[d["ydstogo"].between(1, 30) & d["yardline_100"].between(1, 99)]
    d["converted"] = d["first_down"].fillna(0).astype(int)
    # a touchdown on the play is a conversion even when first_down is not flagged
    d.loc[d["touchdown"].fillna(0).astype(int) == 1, "converted"] = 1
    keep = ["season", "week", "game_id", "posteam", "defteam", "down", "ydstogo",
            "yardline_100", "score_differential", "game_seconds_remaining",
            "qtr", "play_type", "converted", "roof", "yards_gained"]
    return d[[c for c in keep if c in d.columns]].reset_index(drop=True)


def build_fg_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Every field-goal attempt, with the kick distance and whether it was good."""
    d = pbp[pbp["play_type"] == "field_goal"].copy()
    d = d[d["field_goal_result"].notna()]
    d["kick_distance"] = d["kick_distance"].fillna(d["yardline_100"] + 17)
    d = d[d["kick_distance"].between(18, 75)]
    d["made"] = (d["field_goal_result"] == "made").astype(int)
    keep = ["season", "week", "game_id", "posteam", "yardline_100", "kick_distance",
            "made", "field_goal_result", "roof", "temp", "wind"]
    return d[[c for c in keep if c in d.columns]].reset_index(drop=True)


def build_punt_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Every punt, with where the opponent ended up taking over.

    The next play in the same game gives the resulting field position directly,
    which avoids having to reconstruct returns, touchbacks and penalties from the
    description text.
    """
    pbp = pbp.sort_values(["game_id", "qtr", "drive"], kind="stable").reset_index(drop=True)
    is_punt = pbp["play_type"] == "punt"
    nxt = pbp.shift(-1)
    d = pbp[is_punt].copy()
    n = nxt[is_punt]
    # only keep punts where the very next play is the other team with the ball
    same_game = n["game_id"] == d["game_id"]
    changed = n["posteam"] != d["posteam"]
    ok = same_game & changed & n["yardline_100"].notna()
    d = d[ok].copy()
    # the receiving team's yardline_100 is measured from THEIR goal line, so the
    # punting team's net is 100 minus it
    d["opp_yardline_100"] = n.loc[ok, "yardline_100"].to_numpy()
    d["net_yards"] = d["opp_yardline_100"] - (100 - d["yardline_100"])
    d["blocked"] = d["punt_blocked"].fillna(0).astype(int)
    keep = ["season", "week", "game_id", "posteam", "yardline_100",
            "opp_yardline_100", "net_yards", "blocked", "touchback", "roof"]
    return d[[c for c in keep if c in d.columns]].reset_index(drop=True)


def build_wp_table(pbp: pd.DataFrame) -> pd.DataFrame:
    """Every play with a defined game state, labelled with whether the team in
    possession won. This is what the win-probability model learns from."""
    winners = _game_winner(pbp)
    d = pbp.merge(winners, on="game_id", how="inner")
    d = d[d["posteam"].notna() & d["down"].notna()
          & d["game_seconds_remaining"].notna()
          & d["score_differential"].notna()
          & d["yardline_100"].between(1, 99)]
    d["posteam_won"] = (d["posteam"] == d["winner"]).astype(int)
    d["is_home"] = (d["posteam"] == d["home_team"]).astype(int)
    keep = ["season", "week", "game_id", "posteam", "down", "ydstogo", "yardline_100",
            "score_differential", "game_seconds_remaining", "half_seconds_remaining",
            "qtr", "posteam_timeouts_remaining", "defteam_timeouts_remaining",
            "is_home", "posteam_won"]
    return d[[c for c in keep if c in d.columns]].reset_index(drop=True)


def build_fourth_downs(pbp: pd.DataFrame, seasons=REPORT_SEASONS) -> pd.DataFrame:
    """Every fourth-down decision in the reporting window — the set that gets
    graded against the model."""
    d = pbp[(pbp["season"].isin(seasons)) & (pbp["down"] == 4)
            & pbp["play_type"].isin(["run", "pass", "punt", "field_goal"])].copy()
    d = d[d["yardline_100"].between(1, 99) & d["ydstogo"].between(1, 30)]
    d["choice"] = d["play_type"].map(
        {"run": "go", "pass": "go", "punt": "punt", "field_goal": "fg"})
    d["converted"] = d["first_down"].fillna(0).astype(int)
    d.loc[d["touchdown"].fillna(0).astype(int) == 1, "converted"] = 1
    keep = ["season", "week", "game_id", "posteam", "defteam", "qtr", "ydstogo",
            "yardline_100", "score_differential", "game_seconds_remaining",
            "half_seconds_remaining", "posteam_timeouts_remaining",
            "defteam_timeouts_remaining", "choice", "play_type", "converted",
            "field_goal_result", "kick_distance", "wp", "wpa", "ep", "epa", "roof"]
    out = d[[c for c in keep if c in d.columns]].copy()
    out["is_home"] = (d["posteam"] == d["home_team"]).astype(int)
    return out.reset_index(drop=True)


def build_all() -> None:
    print("loading play-by-play …")
    pbp = load_pbp()
    print(f"  {len(pbp):,} regular-season plays, {pbp.season.min()}-{pbp.season.max()}")

    tables = {
        "conversion_plays": build_conversion_table(pbp),
        "field_goals": build_fg_table(pbp),
        "punts": build_punt_table(pbp),
        "win_prob_plays": build_wp_table(pbp),
        "fourth_downs": build_fourth_downs(pbp),
    }
    for name, t in tables.items():
        path = DATA / f"{name}.parquet"
        t.to_parquet(path, index=False)
        print(f"  {name:18s} {len(t):>8,} rows  {path.stat().st_size / 1024:>7,.0f} KB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rebuild", action="store_true",
                    help="skip the download check and rebuild from cached raw files")
    args = ap.parse_args()
    if not args.rebuild:
        fetch()
    build_all()


if __name__ == "__main__":
    main()
