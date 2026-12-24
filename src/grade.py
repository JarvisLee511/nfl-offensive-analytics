"""Score every fourth-down decision in the reporting window against the model.

    python -m src.grade

`src/decision.py` is the reference implementation: one state at a time, readable,
and covered by tests that pin every sign convention. It is also too slow to run
over 15,545 decisions, because valuing a punt means asking the win-probability
model about every point in the landing distribution — around a hundred states per
decision, 1.6 million in total.

So the work here is vectorised: build every hypothetical state for every decision
as one frame, call the model once, and reassemble. `tests/test_grade.py` checks
the two implementations agree, which is what makes the fast path trustworthy.

Two kinds of uncertainty get reported and they are not the same thing:

  model uncertainty    how sure the model is that going is better than kicking,
                       given that its component probabilities are estimates.
                       Bootstrapped over a grid of situations.
  sampling uncertainty how sure we are about a team's season total, given that a
                       season is only a few dozen live fourth downs. Bootstrapped
                       over games, not decisions — see `by_team`.

A page that reports one and calls it the other is overclaiming.
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

from src.config import DATA, OUTPUTS, TEAM_BOOTSTRAP_DRAWS
from src.decision import (
    FG_SNAP_BACK,
    KICKOFF_TOUCHBACK_YARDLINE,
    MISSED_FG_TOUCHBACK_YARDLINE,
    SECONDS,
    TOUCHDOWN_POINTS,
    FIELD_GOAL_POINTS,
)
from src.models.conversion import load_model as load_conversion
from src.models.kicking import PUNT_GRID, load_models as load_kicking
from src.models.winprob import load_model as load_winprob

# Beyond this the kick is off the end of the field-goal model's data and the
# attempt is not a real option anyway.
MAX_FG_KICK_DISTANCE = 68
# Punt outcomes below this probability contribute nothing and cost a model call.
PUNT_PMF_FLOOR = 1e-4


class Engine:
    """The three component models, wired to the win-probability model."""

    def __init__(self) -> None:
        self.conversion = load_conversion()
        self.fg, self.punt = load_kicking()
        self.wp = load_winprob()

    # -- state construction --------------------------------------------------
    @staticmethod
    def _states(base: pd.DataFrame, *, yardline_100, score_differential, seconds_used,
                flipped: bool, down=1, ydstogo=10) -> pd.DataFrame:
        """Build a frame of hypothetical states from the fourth-down rows.

        `flipped` says the other team now has the ball, which swaps timeouts and
        home field. Everything is already expressed in the new offence's frame by
        the caller.
        """
        out = pd.DataFrame({
            "yardline_100": np.clip(yardline_100, 1, 99),
            "ydstogo": ydstogo,
            "down": down,
            "score_differential": score_differential,
            "game_seconds_remaining": np.maximum(
                base["game_seconds_remaining"].to_numpy() - seconds_used, 0),
        })
        if flipped:
            out["posteam_timeouts_remaining"] = base["defteam_timeouts_remaining"].to_numpy()
            out["defteam_timeouts_remaining"] = base["posteam_timeouts_remaining"].to_numpy()
            out["is_home"] = 1 - base["is_home"].to_numpy()
        else:
            out["posteam_timeouts_remaining"] = base["posteam_timeouts_remaining"].to_numpy()
            out["defteam_timeouts_remaining"] = base["defteam_timeouts_remaining"].to_numpy()
            out["is_home"] = base["is_home"].to_numpy()
        return out

    def _wp(self, states: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.wp.predict(states), dtype=float).ravel()

    # -- the three branches --------------------------------------------------
    def value_go(self, d: pd.DataFrame, p_convert: np.ndarray) -> np.ndarray:
        y, togo = d["yardline_100"].to_numpy(), d["ydstogo"].to_numpy()
        gained_to = y - togo
        scores = gained_to <= 0                       # reaching the sticks is a touchdown

        # success, when it is a first down
        first = self._states(d, yardline_100=np.where(scores, 1, gained_to),
                             score_differential=d["score_differential"].to_numpy(),
                             seconds_used=SECONDS["go"], flipped=False,
                             ydstogo=np.minimum(10, np.maximum(gained_to, 1)))
        wp_first = self._wp(first)

        # success, when it is a touchdown: they receive the kickoff
        td = self._states(d, yardline_100=100 - KICKOFF_TOUCHBACK_YARDLINE,
                          score_differential=-(d["score_differential"].to_numpy()
                                               + TOUCHDOWN_POINTS),
                          seconds_used=SECONDS["go"], flipped=True)
        wp_td = 1 - self._wp(td)

        success = np.where(scores, wp_td, wp_first)

        # failure: they take over at the line of scrimmage
        fail = self._states(d, yardline_100=100 - y,
                            score_differential=-d["score_differential"].to_numpy(),
                            seconds_used=SECONDS["go"], flipped=True)
        failure = 1 - self._wp(fail)
        return p_convert * success + (1 - p_convert) * failure

    def value_fg(self, d: pd.DataFrame, p_make: np.ndarray) -> np.ndarray:
        y = d["yardline_100"].to_numpy()
        made = self._states(d, yardline_100=100 - KICKOFF_TOUCHBACK_YARDLINE,
                            score_differential=-(d["score_differential"].to_numpy()
                                                 + FIELD_GOAL_POINTS),
                            seconds_used=SECONDS["fg"], flipped=True)
        wp_made = 1 - self._wp(made)

        # a miss gives them the ball at the spot of the kick, or their own 20
        opp = np.minimum(100 - (y + FG_SNAP_BACK), 100 - MISSED_FG_TOUCHBACK_YARDLINE)
        miss = self._states(d, yardline_100=opp,
                            score_differential=-d["score_differential"].to_numpy(),
                            seconds_used=SECONDS["fg"], flipped=True)
        wp_miss = 1 - self._wp(miss)
        return p_make * wp_made + (1 - p_make) * wp_miss

    def value_punt(self, d: pd.DataFrame) -> np.ndarray:
        """One batched model call over the whole landing distribution.

        The expectation is taken over the distribution rather than at its mean
        because win probability bends sharply near both goal lines.
        """
        # pmf() returns mass over PUNT_GRID (the opponent's yardline_100, 1..99),
        # so the support is the grid itself. Lines of scrimmage repeat heavily
        # across 15,545 decisions, so the distributions are cached rather than
        # rebuilt per row.
        cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        rows, spots, weights = [], [], []
        for i, y in enumerate(d["yardline_100"].to_numpy()):
            line = int(round(y))
            if line not in cache:
                mass = np.asarray(self.punt.pmf(line), dtype=float)
                keep = mass > PUNT_PMF_FLOOR
                cache[line] = (PUNT_GRID[keep].astype(float),
                               mass[keep] / mass[keep].sum())
            support, mass = cache[line]
            rows.append(np.full(support.size, i))
            spots.append(support)
            weights.append(mass)
        idx = np.concatenate(rows)
        spots = np.concatenate(spots)
        weights = np.concatenate(weights)

        expanded = d.iloc[idx]
        states = self._states(expanded, yardline_100=spots,
                              score_differential=-expanded["score_differential"].to_numpy(),
                              seconds_used=SECONDS["punt"], flipped=True)
        vals = 1 - self._wp(states)
        out = np.zeros(len(d))
        np.add.at(out, idx, vals * weights)
        return out

    # -- the decision --------------------------------------------------------
    def evaluate(self, d: pd.DataFrame) -> pd.DataFrame:
        y, togo = d["yardline_100"].to_numpy(), d["ydstogo"].to_numpy()
        indoor = d["roof"].isin(["dome", "closed", "open"]).to_numpy().astype(float)

        p_convert = np.asarray(self.conversion.predict(
            ydstogo=togo, yardline_100=y, down=np.full(len(d), 4)), dtype=float).ravel()

        kick_distance = y + 18
        fg_possible = kick_distance <= MAX_FG_KICK_DISTANCE
        p_make = np.zeros(len(d))
        if fg_possible.any():
            p_make[fg_possible] = np.asarray(self.fg.predict(
                kick_distance=kick_distance[fg_possible],
                indoor=indoor[fg_possible]), dtype=float).ravel()

        v_go = self.value_go(d, p_convert)
        v_fg = np.where(fg_possible, self.value_fg(d, p_make), -np.inf)
        v_punt = self.value_punt(d)

        vals = np.vstack([v_go, v_punt, v_fg])
        names = np.array(["go", "punt", "fg"])
        best_i = np.argmax(vals, axis=0)
        best_val = vals[best_i, np.arange(len(d))]
        chosen_i = d["choice"].map({"go": 0, "punt": 1, "fg": 2}).to_numpy()
        chosen_val = vals[chosen_i, np.arange(len(d))]

        return d.assign(
            p_convert=p_convert,
            p_make_fg=np.where(fg_possible, p_make, np.nan),
            wp_go=v_go, wp_punt=v_punt,
            wp_fg=np.where(fg_possible, v_fg, np.nan),
            recommended=names[best_i],
            wp_best=best_val,
            wp_chosen=chosen_val,
            wp_cost=best_val - chosen_val,
            agreed=names[best_i] == d["choice"].to_numpy(),
        )


def main() -> None:
    d = pd.read_parquet(DATA / "fourth_downs.parquet")
    print(f"grading {len(d):,} fourth downs, {d.season.min()}-{d.season.max()} …")
    eng = Engine()
    graded = eng.evaluate(d)

    graded.to_parquet(DATA / "fourth_downs_graded.parquet", index=False)
    print(f"  agreement with the coach: {graded.agreed.mean():.1%}")
    print(f"  mean win probability given up: {graded.wp_cost.mean():.3%}")
    print()
    print("  what the model recommends vs what happened")
    print(pd.crosstab(graded["choice"], graded["recommended"]).to_string())

    # A season's worth of win probability is a season's worth of wins.
    team = by_team(graded)
    team.to_csv(OUTPUTS / "grade_by_team.csv", index=False)
    print("\n  most win probability given up, per season")
    print(team.head(5).to_string(index=False))

    sens = sensitivity(eng, d, graded, team)
    (OUTPUTS / "grade_sensitivity.json").write_text(
        json.dumps(sens, indent=2), encoding="utf-8")
    print(f"\n  field goals handed +{FG_SENSITIVITY_BUMP:.0%} make probability: "
          f"{sens['field_goal_bump']['kicks_still_called_go']:.1%} of the kicks "
          f"coaches took are still called go")
    print(f"  team intervals: {sens['team_separation']['overlapping_pairs']} of "
          f"{sens['team_separation']['pairs']} pairs overlap")

    by_choice = (graded.groupby("choice")
                 .agg(n=("wp_cost", "size"), agreed=("agreed", "mean"),
                      mean_cost=("wp_cost", "mean"))
                 .reset_index())
    by_choice.to_csv(OUTPUTS / "grade_by_choice.csv", index=False)
    print("\n  by what the coach actually did")
    print(by_choice.to_string(index=False))

    situations(graded).to_csv(OUTPUTS / "grade_situations.csv", index=False)
    margins(graded).to_csv(OUTPUTS / "grade_margins.csv", index=False)


def by_team(graded: pd.DataFrame, *, draws: int = TEAM_BOOTSTRAP_DRAWS,
            seed: int = 7) -> pd.DataFrame:
    """Win probability given up per team per season, with a game-level interval.

    The interval resamples *games*, not decisions. Every fourth down in a game
    shares the same opponent, weather, score script and coaching staff, so
    treating a team's ~130 decisions as 130 independent draws would report an
    interval narrower than the data supports. Resampling the ~65 games a team
    contributes is the honest unit, and it is the same reasoning that made model
    selection use grouped cross-validation on game id.
    """
    seasons = graded.season.nunique()
    per_game = (graded.groupby(["posteam", "game_id"], observed=True)
                .agg(cost=("wp_cost", "sum"), n=("wp_cost", "size"))
                .reset_index())

    rng = np.random.default_rng(seed)
    rows = []
    for team, block in per_game.groupby("posteam", observed=True):
        cost = block.cost.to_numpy()
        picks = rng.integers(0, len(cost), size=(draws, len(cost)))
        totals = cost[picks].sum(axis=1) / seasons
        lo, hi = np.percentile(totals, [2.5, 97.5])
        rows.append({"team": team, "n": int(block.n.sum()),
                     "per_season": cost.sum() / seasons, "lo": lo, "hi": hi})

    return (pd.DataFrame(rows)
            .sort_values("per_season", ascending=False)
            .reset_index(drop=True))


# Far more than the field-goal model's measured calibration gap — the point is to
# overcorrect and see whether the conclusion survives anyway.
FG_SENSITIVITY_BUMP = 0.08


def sensitivity(engine: "Engine", d: pd.DataFrame, graded: pd.DataFrame,
                team: pd.DataFrame) -> dict:
    """Stress-test the two places where the headline could be an artefact.

    The field-goal model under-rates long attempts, and that error runs in the
    engine's favour: under-rating the kick makes going for it look better. So hand
    every kick eight extra points of make probability and re-decide. If the coach's
    field goals are still called wrong at a similar rate, the finding is not the
    bias talking.

    The second check is the opposite kind of doubt — not whether the league-wide
    number is real, but whether the per-team ranking is. Counting how many of the
    496 team pairs have overlapping intervals says how much of that table is
    signal.
    """
    p = graded.p_make_fg.to_numpy()
    possible = ~np.isnan(p)
    bumped = np.where(possible, np.clip(p + FG_SENSITIVITY_BUMP, 0, 1), 0.0)

    v_fg = np.where(possible, engine.value_fg(d, bumped), -np.inf)
    vals = np.vstack([graded.wp_go.to_numpy(), graded.wp_punt.to_numpy(), v_fg])
    rec = np.array(["go", "punt", "fg"])[np.argmax(vals, axis=0)]

    kicked = graded.choice.to_numpy() == "fg"
    lo, hi = team.lo.to_numpy(), team.hi.to_numpy()
    pairs = list(itertools.combinations(range(len(team)), 2))
    overlapping = sum(1 for i, j in pairs if lo[i] <= hi[j] and lo[j] <= hi[i])

    return {
        "field_goal_bump": {
            "bump_pp": FG_SENSITIVITY_BUMP * 100,
            "kicks_taken": int(kicked.sum()),
            "kicks_still_called_go": float((rec[kicked] == "go").mean()),
            "go_share_before": float((graded.recommended == "go").mean()),
            "go_share_after": float((rec == "go").mean()),
            "agreement_after_bump": float((rec == graded.choice.to_numpy()).mean()),
            "agreement_before": float(graded.agreed.mean()),
        },
        "team_separation": {
            "teams": len(team),
            "pairs": len(pairs),
            "overlapping_pairs": overlapping,
        },
    }


def situations(graded: pd.DataFrame) -> pd.DataFrame:
    """Disagreement by distance, field position and game state.

    Conditioned this finely on purpose. A coarser grid mixes a trailing team with
    four minutes left into the same cell as a tied team in the second quarter, and
    the average of those two is a decision nobody faces — the first pass at this
    table said the biggest disagreement was long yardage at midfield, which
    dissolved the moment the two were separated.
    """
    d = graded.copy()
    d["situation"] = np.where(
        (d.game_seconds_remaining < 600) & (d.score_differential < 0), "trailing late",
        np.where((d.game_seconds_remaining < 600) & (d.score_differential > 0), "leading late",
                 "normal"))
    d["distance"] = pd.cut(d.ydstogo, [0, 2, 5, 10, 99],
                           labels=["1-2", "3-5", "6-10", "11+"])
    d["spot"] = pd.cut(d.yardline_100, [0, 20, 40, 50, 60, 80, 100],
                       labels=["opp 1-20", "opp 21-40", "opp 41-50",
                               "own 41-50", "own 21-40", "own 1-20"])
    out = (d.groupby(["situation", "distance", "spot"], observed=True)
           .agg(n=("agreed", "size"),
                coach_go_rate=("choice", lambda s: (s == "go").mean()),
                model_go_rate=("recommended", lambda s: (s == "go").mean()),
                agreed=("agreed", "mean"),
                mean_cost=("wp_cost", "mean"),
                total_cost=("wp_cost", "sum"))
           .reset_index())
    out["cost_per_season"] = out.total_cost / graded.season.nunique()
    return out[out.n >= 40].sort_values("total_cost", ascending=False)


def margins(graded: pd.DataFrame) -> pd.DataFrame:
    """How close the calls actually are.

    Most fourth downs are not close calls in the sense of being hard — they are
    close in the sense that the two options are worth nearly the same, which
    means recommending one over the other is not worth much. Reporting a mean
    cost without this distribution would imply a confidence the model does not
    have.
    """
    bands = [(0, 0.01, "under 1pp"), (0.01, 0.03, "1-3pp"),
             (0.03, 0.10, "3-10pp"), (0.10, 1.01, "over 10pp")]
    rows = []
    for lo, hi, label in bands:
        s = graded[(graded.wp_cost > lo) & (graded.wp_cost <= hi)]
        rows.append({"band": label, "n": len(s), "share": len(s) / len(graded),
                     "total_cost": s.wp_cost.sum()})
    rows.insert(0, {"band": "optimal", "n": int(graded.agreed.sum()),
                    "share": float(graded.agreed.mean()), "total_cost": 0.0})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
