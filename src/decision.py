"""The fourth-down decision engine.

Given a game state, value all three choices in win probability and say which one
is best. Every probability it needs is injected rather than imported, so the
engine can be unit-tested against models whose answers are known by construction
— a decision engine that can only be tested end-to-end is a decision engine whose
sign errors survive.

Why win probability and not expected points: expected points is the right
currency for most of the game and the wrong one exactly where fourth downs
matter. Down 7 with two minutes left, expected points says kick the field goal;
win probability says a field goal leaves you needing two scores in two minutes
and going for it is the only line that wins. The engine therefore values every
branch in win probability, and expected points is available only as a diagnostic.

Conventions, all from the perspective of the team with the ball:
  yardline_100        distance to the opponent's end zone, 1-99
  score_differential  our score minus theirs
  A possession change maps yardline_100 -> 100 - yardline_100 and negates the
  score differential.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Protocol, Sequence

import numpy as np

# A field goal is snapped seven yards behind the line of scrimmage, so a miss
# gives the opponent the ball there — or at their own 20, whichever is further
# out for them.
FG_SNAP_BACK = 7
MISSED_FG_TOUCHBACK_YARDLINE = 20
# A touchback after a made field goal or a touchdown.
KICKOFF_TOUCHBACK_YARDLINE = 30
TOUCHDOWN_POINTS = 6.95      # touchdown plus the expected value of the try
FIELD_GOAL_POINTS = 3.0

# Rough clock cost of each choice, in seconds. These matter only near the end of
# a half; the engine exposes them so the assumption is visible rather than baked
# into a magic number.
SECONDS = {"go": 6.0, "punt": 12.0, "fg": 6.0}


class WinProb(Protocol):
    """P(the team with the ball wins) for an arbitrary state."""

    def __call__(self, state: "State") -> float: ...


@dataclass(frozen=True)
class State:
    yardline_100: float
    ydstogo: float
    down: int
    score_differential: float
    game_seconds_remaining: float
    posteam_timeouts_remaining: int = 3
    defteam_timeouts_remaining: int = 3
    is_home: int = 1

    def flip(self, *, opp_yardline_100: float, seconds_used: float) -> "State":
        """Hand the ball to the other team.

        `opp_yardline_100` is their `yardline_100` once they have the ball: the
        distance from where they take over to OUR end zone. It is not the yard
        line you would read off a broadcast — a team taking over on their own 20
        is `opp_yardline_100 = 80`, and a punt that pins them deep produces a
        LARGE number, not a small one. Larger is better for us.

        The score differential negates because the state is always read from the
        perspective of whoever has the ball.
        """
        return State(
            yardline_100=float(np.clip(opp_yardline_100, 1, 99)),
            ydstogo=10,
            down=1,
            score_differential=-self.score_differential,
            game_seconds_remaining=max(self.game_seconds_remaining - seconds_used, 0),
            posteam_timeouts_remaining=self.defteam_timeouts_remaining,
            defteam_timeouts_remaining=self.posteam_timeouts_remaining,
            is_home=1 - self.is_home,
        )

    def advance(self, *, yardline_100: float, seconds_used: float) -> "State":
        """Keep the ball, new first down at `yardline_100`."""
        return replace(
            self,
            yardline_100=float(np.clip(yardline_100, 1, 99)),
            ydstogo=float(min(10, max(yardline_100, 1))),
            down=1,
            game_seconds_remaining=max(self.game_seconds_remaining - seconds_used, 0),
        )

    def score(self, points: float, *, seconds_used: float) -> "State":
        """We scored; the other team receives the kickoff."""
        return State(
            yardline_100=100 - KICKOFF_TOUCHBACK_YARDLINE,
            ydstogo=10,
            down=1,
            score_differential=-(self.score_differential + points),
            game_seconds_remaining=max(self.game_seconds_remaining - seconds_used, 0),
            posteam_timeouts_remaining=self.defteam_timeouts_remaining,
            defteam_timeouts_remaining=self.posteam_timeouts_remaining,
            is_home=1 - self.is_home,
        )


@dataclass(frozen=True)
class Valuation:
    go: float
    punt: float
    fg: float | None

    @property
    def best(self) -> str:
        options = {"go": self.go, "punt": self.punt}
        if self.fg is not None:
            options["fg"] = self.fg
        return max(options, key=options.get)

    def value(self, choice: str) -> float:
        return {"go": self.go, "punt": self.punt, "fg": self.fg}[choice]

    def cost_of(self, choice: str) -> float:
        """Win probability given up by taking `choice` instead of the best one.
        Always >= 0; zero when the choice was optimal."""
        return self.value(self.best) - self.value(choice)


def value_go(state: State, wp: WinProb, p_convert: float) -> float:
    """Convert and it is first down at the new spot — or a touchdown if the
    sticks are past the goal line. Fail and they take over at the line of
    scrimmage, which is the standard simplification: the average fourth-down
    failure ends within a yard of it."""
    gained_to = state.yardline_100 - state.ydstogo
    if gained_to <= 0:
        success = wp(state.score(TOUCHDOWN_POINTS, seconds_used=SECONDS["go"]))
        success = 1 - success          # the state is now the opponent's
    else:
        success = wp(state.advance(yardline_100=gained_to, seconds_used=SECONDS["go"]))
    failure = 1 - wp(state.flip(opp_yardline_100=100 - state.yardline_100,
                                seconds_used=SECONDS["go"]))
    return p_convert * success + (1 - p_convert) * failure


def value_fg(state: State, wp: WinProb, p_make: float) -> float:
    """Make it and they receive the kickoff three points down. Miss and they take
    over at the spot of the kick, or their own 20, whichever is deeper."""
    made = 1 - wp(state.score(FIELD_GOAL_POINTS, seconds_used=SECONDS["fg"]))
    miss_spot_ours = state.yardline_100 + FG_SNAP_BACK
    opp_yardline = min(100 - miss_spot_ours, 100 - MISSED_FG_TOUCHBACK_YARDLINE)
    opp_yardline = max(opp_yardline, MISSED_FG_TOUCHBACK_YARDLINE)
    missed = 1 - wp(state.flip(opp_yardline_100=opp_yardline,
                               seconds_used=SECONDS["fg"]))
    return p_make * made + (1 - p_make) * missed


def value_punt(state: State, wp: WinProb,
               outcomes: Sequence[float], weights: Sequence[float] | None = None) -> float:
    """Average win probability over the punt's landing distribution.

    `outcomes` are the receiving team's `yardline_100` values — distance from
    where they take over to OUR end zone, so a punt downed at their own 8 is 92,
    and bigger is better for the punting team.

    Taking the expectation over the distribution rather than plugging in the mean
    matters: win probability is markedly non-linear in field position near both
    goal lines, so the mean punt is not worth the punt's mean.
    """
    outcomes = np.asarray(outcomes, dtype=float)
    w = np.ones_like(outcomes) if weights is None else np.asarray(weights, dtype=float)
    w = w / w.sum()
    vals = np.array([1 - wp(state.flip(opp_yardline_100=o, seconds_used=SECONDS["punt"]))
                     for o in outcomes])
    return float((vals * w).sum())


def evaluate(state: State, *, wp: WinProb, p_convert: float, p_make_fg: float | None,
             punt_outcomes: Sequence[float] | None,
             punt_weights: Sequence[float] | None = None) -> Valuation:
    """Value all three choices. `p_make_fg` or `punt_outcomes` may be None where
    the option is not real — no team punts from the opponent's 3, and a 70-yard
    field goal is not a choice."""
    go = value_go(state, wp, p_convert)
    fg = None if p_make_fg is None else value_fg(state, wp, p_make_fg)
    if punt_outcomes is None:
        punt = -np.inf
    else:
        punt = value_punt(state, wp, punt_outcomes, punt_weights)
    return Valuation(go=go, punt=punt, fg=fg)


def bootstrap_gap(sampler: Callable[[int], Valuation], n: int = 200,
                  choice: str = "go", against: str = "punt") -> tuple[float, float, float]:
    """Resample the component models and return the (mean, lo, hi) of the win
    probability gap between two choices.

    The point is to separate "the model says go, clearly" from "the model says go
    by a margin smaller than its own uncertainty" — the second is a coin flip
    dressed up as a recommendation, and a page that does not distinguish them is
    overclaiming.
    """
    gaps = np.array([sampler(i).value(choice) - sampler(i).value(against)
                     for i in range(n)])
    return float(gaps.mean()), float(np.percentile(gaps, 2.5)), float(np.percentile(gaps, 97.5))
