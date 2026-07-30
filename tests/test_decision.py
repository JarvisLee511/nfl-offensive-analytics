"""The decision engine's sign conventions and branch logic.

Every number the report publishes is a difference between win probabilities
computed through these branches. A flipped sign here would not crash anything —
it would quietly recommend punting on fourth-and-1 from the opponent's 35 and the
page would look fine. So the branches are tested against models whose answers are
known by construction, not against the fitted ones.
"""
import numpy as np
import pytest

from src.decision import (
    FG_SNAP_BACK,
    KICKOFF_TOUCHBACK_YARDLINE,
    MISSED_FG_TOUCHBACK_YARDLINE,
    SECONDS,
    State,
    Valuation,
    evaluate,
    value_fg,
    value_go,
    value_punt,
)


def base(**kw) -> State:
    d = dict(yardline_100=60, ydstogo=1, down=4, score_differential=0,
             game_seconds_remaining=1800, is_home=1)
    d.update(kw)
    return State(**d)


# A win-probability model that is only a function of the score: whoever leads,
# wins. Any branch that mishandles the possession flip will show up immediately.
def wp_by_score(state: State) -> float:
    return float(1 / (1 + np.exp(-state.score_differential / 4)))


# Field position only, monotone: closer to the opponent's end zone is better.
def wp_by_field(state: State) -> float:
    return float(1 - state.yardline_100 / 100)


# Field position with an intercept away from 0.5. That matters because the punt
# branch evaluates `1 - wp(flipped state)`: with a model centred on 0.5 the flip
# is self-inverse and giving the ball away costs nothing, so a punt reads as a
# free fifty-yard gain. Shifting the intercept breaks that symmetry, which is the
# minimum a toy model needs before a go-versus-punt comparison means anything.
def wp_possession(state: State) -> float:
    return float(np.clip(0.45 + 0.40 * (1 - state.yardline_100 / 100), 0.01, 0.99))


class TestPossessionFlip:
    def test_flip_negates_the_score(self):
        s = base(score_differential=7)
        assert s.flip(opp_yardline_100=70, seconds_used=0).score_differential == -7

    def test_flip_puts_the_opponent_where_told(self):
        f = base(yardline_100=60).flip(opp_yardline_100=40, seconds_used=0)
        assert f.yardline_100 == 40
        assert f.down == 1 and f.ydstogo == 10

    def test_flip_swaps_timeouts_and_home_field(self):
        s = State(yardline_100=60, ydstogo=1, down=4, score_differential=0,
                  game_seconds_remaining=900, posteam_timeouts_remaining=1,
                  defteam_timeouts_remaining=3, is_home=1)
        f = s.flip(opp_yardline_100=40, seconds_used=0)
        assert f.posteam_timeouts_remaining == 3
        assert f.defteam_timeouts_remaining == 1
        assert f.is_home == 0

    def test_flipping_twice_returns_the_original_frame(self):
        s = base(score_differential=3, yardline_100=60)
        there = s.flip(opp_yardline_100=40, seconds_used=0)
        back = there.flip(opp_yardline_100=60, seconds_used=0)
        assert back.score_differential == s.score_differential
        assert back.yardline_100 == s.yardline_100
        assert back.is_home == s.is_home

    def test_clock_only_runs_forwards(self):
        s = base(game_seconds_remaining=3)
        assert s.flip(opp_yardline_100=40, seconds_used=12).game_seconds_remaining == 0

    def test_scoring_hands_over_the_ball_with_the_lead_applied(self):
        s = base(score_differential=-4)
        after = s.score(7, seconds_used=0)
        # we led by 3 after scoring, so from their side it is -3
        assert after.score_differential == pytest.approx(-3)
        assert after.yardline_100 == 100 - KICKOFF_TOUCHBACK_YARDLINE
        assert after.is_home == 1 - s.is_home


class TestGoBranch:
    def test_certain_conversion_equals_the_success_state(self):
        s = base(yardline_100=60, ydstogo=1)
        expected = wp_by_field(s.advance(yardline_100=59, seconds_used=SECONDS["go"]))
        assert value_go(s, wp_by_field, p_convert=1.0) == pytest.approx(expected)

    def test_certain_failure_equals_the_turnover_state(self):
        s = base(yardline_100=60, ydstogo=1)
        opp = s.flip(opp_yardline_100=40, seconds_used=SECONDS["go"])
        assert value_go(s, wp_by_field, p_convert=0.0) == pytest.approx(1 - wp_by_field(opp))

    def test_value_increases_with_conversion_probability(self):
        s = base()
        vals = [value_go(s, wp_by_field, p) for p in np.linspace(0, 1, 11)]
        assert all(np.diff(vals) > 0)

    def test_reaching_the_sticks_past_the_goal_line_is_a_touchdown(self):
        """Fourth-and-goal from the 2: converting is not 'first down at the 0'."""
        s = base(yardline_100=2, ydstogo=2, score_differential=-4)
        v = value_go(s, wp_by_score, p_convert=1.0)
        # scoring puts us ahead, so a certain conversion must win more often than not
        assert v > 0.5

    def test_failing_gives_the_ball_up_at_the_line_of_scrimmage(self):
        s = base(yardline_100=25)
        got = value_go(s, wp_by_field, p_convert=0.0)
        want = 1 - wp_by_field(s.flip(opp_yardline_100=75, seconds_used=SECONDS["go"]))
        assert got == pytest.approx(want)


class TestFieldGoalBranch:
    def test_a_make_hands_over_the_ball_three_points_behind(self):
        s = base(yardline_100=20, score_differential=0)
        want = 1 - wp_by_score(s.score(3, seconds_used=SECONDS["fg"]))
        assert value_fg(s, wp_by_score, p_make=1.0) == pytest.approx(want)

    def test_a_miss_gives_them_the_ball_at_the_spot_of_the_kick(self):
        """From the opponent's 40 the snap is at their 47, so they take over
        there — 53 yards from our end zone in their frame."""
        s = base(yardline_100=40)
        got = value_fg(s, wp_by_field, p_make=0.0)
        want = 1 - wp_by_field(s.flip(opp_yardline_100=100 - (40 + FG_SNAP_BACK),
                                      seconds_used=SECONDS["fg"]))
        assert got == pytest.approx(want)

    def test_a_short_miss_is_a_touchback_not_a_gift_at_the_two(self):
        """From the opponent's 10 the kick spot is their 17. They do not start
        there — the touchback puts them on their 20."""
        s = base(yardline_100=10)
        got = value_fg(s, wp_by_field, p_make=0.0)
        want = 1 - wp_by_field(s.flip(opp_yardline_100=100 - MISSED_FG_TOUCHBACK_YARDLINE,
                                      seconds_used=SECONDS["fg"]))
        assert got == pytest.approx(want)

    def test_value_increases_with_make_probability(self):
        s = base(yardline_100=25, score_differential=-2)
        vals = [value_fg(s, wp_by_score, p) for p in np.linspace(0, 1, 11)]
        assert all(np.diff(vals) > 0)


class TestPuntBranch:
    def test_a_degenerate_distribution_is_just_that_outcome(self):
        s = base(yardline_100=75)
        got = value_punt(s, wp_by_field, outcomes=[78])
        want = 1 - wp_by_field(s.flip(opp_yardline_100=78, seconds_used=SECONDS["punt"]))
        assert got == pytest.approx(want)

    def test_weights_are_normalised(self):
        s = base(yardline_100=75)
        a = value_punt(s, wp_by_field, outcomes=[72, 85], weights=[1, 1])
        b = value_punt(s, wp_by_field, outcomes=[72, 85], weights=[5, 5])
        assert a == pytest.approx(b)

    def test_the_mean_punt_is_not_worth_the_punts_mean(self):
        """Win probability is markedly non-linear in field position near the goal
        lines, so taking the expectation over the landing distribution is not the
        same as evaluating at its mean. If these ever agree, the engine has
        quietly been linearised."""
        def curved(state: State) -> float:
            return float(1 - (state.yardline_100 / 100) ** 3)

        s = base(yardline_100=75)
        spread = value_punt(s, curved, outcomes=[5, 95], weights=[1, 1])
        at_mean = value_punt(s, curved, outcomes=[50])
        assert spread != pytest.approx(at_mean, abs=1e-6)

    def test_pinning_them_deep_beats_a_touchback(self):
        """outcomes are the receiving team's distance to OUR end zone, so
        downing it at their own 8 is 92 and a touchback is 75. Bigger is better
        for the punting team — getting this backwards is the single easiest way
        to invert every punt on the page."""
        s = base(yardline_100=45)
        pinned = value_punt(s, wp_by_field, outcomes=[92])
        touchback = value_punt(s, wp_by_field, outcomes=[75])
        assert pinned > touchback


class TestValuation:
    def test_the_best_choice_costs_nothing(self):
        v = Valuation(go=0.55, punt=0.50, fg=0.52)
        assert v.best == "go"
        assert v.cost_of("go") == pytest.approx(0.0)

    def test_cost_is_the_gap_to_the_best_option(self):
        v = Valuation(go=0.55, punt=0.50, fg=0.52)
        assert v.cost_of("punt") == pytest.approx(0.05)
        assert v.cost_of("fg") == pytest.approx(0.03)

    def test_cost_is_never_negative(self):
        for go, punt, fg in [(0.4, 0.6, 0.5), (0.9, 0.1, None), (0.3, 0.3, 0.3)]:
            v = Valuation(go=go, punt=punt, fg=fg)
            for c in ("go", "punt", *(("fg",) if fg is not None else ())):
                assert v.cost_of(c) >= 0

    def test_a_missing_field_goal_option_is_never_chosen(self):
        v = Valuation(go=0.40, punt=0.45, fg=None)
        assert v.best == "punt"


class TestEvaluate:
    def test_unavailable_punt_is_never_recommended(self):
        """Nobody punts from the opponent's 3."""
        s = base(yardline_100=3, ydstogo=1)
        v = evaluate(s, wp=wp_by_field, p_convert=0.6, p_make_fg=0.98, punt_outcomes=None)
        assert v.best in {"go", "fg"}
        assert v.punt == -np.inf

    def test_the_recommendation_switches_to_going_once_conversion_is_likely_enough(self):
        """The engine's job is the comparison, so that is what is tested: as the
        conversion probability rises the recommendation must cross from punt to go
        exactly once and never cross back.

        Note which model is NOT used here. `wp_by_field` values only field
        position, so it happily rationalises punting from the opponent's 35 —
        flipping 55 yards looks like a win to a model that does not care who has
        the ball. That is a good illustration of why the real win-probability
        model has to carry possession, and why an assertion like "fourth-and-1 in
        opponent territory should not be a punt" belongs in an integration test
        against the fitted models rather than here.
        """
        s = base(yardline_100=35, ydstogo=1)

        def best_at(p):
            return evaluate(s, wp=wp_possession, p_convert=p, p_make_fg=0.52,
                            punt_outcomes=[80, 85, 90], punt_weights=[1, 2, 1]).best

        choices = [best_at(p) for p in np.linspace(0.0, 1.0, 21)]
        assert choices[0] != "go" and choices[-1] == "go"
        first_go = choices.index("go")
        assert all(c == "go" for c in choices[first_go:]), choices

    def test_long_yardage_deep_in_your_own_half_favours_punting(self):
        s = base(yardline_100=90, ydstogo=12)
        v = evaluate(s, wp=wp_by_field, p_convert=0.20, p_make_fg=None,
                     punt_outcomes=[45, 52, 58], punt_weights=[1, 2, 1])
        assert v.best == "punt"
