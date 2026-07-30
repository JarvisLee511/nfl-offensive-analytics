"""The fast path must agree with the tested one.

`src/decision.py` is readable, one state at a time, and covered by tests that pin
every sign convention. `src/grade.py` is the vectorised rewrite that makes 15,545
decisions tractable — and a rewrite is where a sign convention quietly stops
matching. So the two are run against each other on real fourth downs, with the
same fitted models underneath.

These tests need the fitted models in outputs/, so they skip when those are
absent rather than failing a fresh clone.
"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA, OUTPUTS
from src.decision import State, evaluate as evaluate_one

pytestmark = pytest.mark.skipif(
    not (OUTPUTS / "model_winprob.joblib").exists(),
    reason="fitted models not present; run python -m src.models.winprob first")


@pytest.fixture(scope="module")
def engine():
    from src.grade import Engine
    return Engine()


@pytest.fixture(scope="module")
def sample():
    """A spread of real decisions rather than the first N, which would all be
    from one game."""
    d = pd.read_parquet(DATA / "fourth_downs.parquet")
    return d.sample(60, random_state=7).reset_index(drop=True)


@pytest.fixture(scope="module")
def graded(engine, sample):
    return engine.evaluate(sample)


def _reference(engine, row) -> "object":
    """Value one decision through the readable implementation."""
    from src.grade import MAX_FG_KICK_DISTANCE, PUNT_PMF_FLOOR
    from src.models.kicking import PUNT_GRID

    state = State(
        yardline_100=float(row.yardline_100), ydstogo=float(row.ydstogo), down=4,
        score_differential=float(row.score_differential),
        game_seconds_remaining=float(row.game_seconds_remaining),
        posteam_timeouts_remaining=int(row.posteam_timeouts_remaining),
        defteam_timeouts_remaining=int(row.defteam_timeouts_remaining),
        is_home=int(row.is_home))

    def wp(s: State) -> float:
        return float(np.atleast_1d(engine.wp.predict({
            "yardline_100": s.yardline_100, "ydstogo": s.ydstogo, "down": s.down,
            "score_differential": s.score_differential,
            "game_seconds_remaining": s.game_seconds_remaining,
            "posteam_timeouts_remaining": s.posteam_timeouts_remaining,
            "defteam_timeouts_remaining": s.defteam_timeouts_remaining,
            "is_home": s.is_home}))[0])

    p_convert = float(np.atleast_1d(engine.conversion.predict(
        ydstogo=row.ydstogo, yardline_100=row.yardline_100, down=4))[0])

    indoor = float(row.roof in ("dome", "closed", "open"))
    kick = row.yardline_100 + 18
    p_make = (float(np.atleast_1d(engine.fg.predict(kick_distance=kick, indoor=indoor))[0])
              if kick <= MAX_FG_KICK_DISTANCE else None)

    mass = np.asarray(engine.punt.pmf(int(round(row.yardline_100))), dtype=float)
    keep = mass > PUNT_PMF_FLOOR
    return evaluate_one(state, wp=wp, p_convert=p_convert, p_make_fg=p_make,
                        punt_outcomes=PUNT_GRID[keep].astype(float),
                        punt_weights=mass[keep])


class TestFastPathMatchesReference:
    def test_every_branch_agrees_to_four_decimals(self, engine, sample, graded):
        for i, row in sample.iterrows():
            ref = _reference(engine, row)
            assert graded.wp_go.iloc[i] == pytest.approx(ref.go, abs=1e-4), f"go, row {i}"
            assert graded.wp_punt.iloc[i] == pytest.approx(ref.punt, abs=1e-4), f"punt, row {i}"
            if ref.fg is not None:
                assert graded.wp_fg.iloc[i] == pytest.approx(ref.fg, abs=1e-4), f"fg, row {i}"

    def test_the_recommendation_agrees(self, engine, sample, graded):
        for i, row in sample.iterrows():
            assert graded.recommended.iloc[i] == _reference(engine, row).best, f"row {i}"


class TestGradedOutput:
    def test_the_cost_of_the_best_option_is_zero(self, graded):
        agreed = graded[graded.agreed]
        assert agreed.wp_cost.abs().max() < 1e-9

    def test_cost_is_never_negative(self, graded):
        assert (graded.wp_cost >= -1e-12).all()

    def test_every_probability_is_a_probability(self, graded):
        for col in ("p_convert", "wp_go", "wp_punt"):
            assert graded[col].between(0, 1).all(), col
        fg = graded.p_make_fg.dropna()
        assert fg.between(0, 1).all()

    def test_field_goals_are_only_valued_when_they_are_possible(self, graded):
        far = graded[graded.yardline_100 + 18 > 68]
        assert far.wp_fg.isna().all()
        assert far.p_make_fg.isna().all()

    def test_conversion_probability_falls_with_distance(self, engine):
        """Field position is held fixed on purpose. Grouping real decisions by
        yards-to-go and comparing the mean conversion probability compares
        different mixes of field position at the same time — the same confound
        that makes the raw third-versus-fourth-down gap look like 12 points when
        the fitted effect is zero."""
        for yardline in (25, 50, 75):
            p = np.asarray(engine.conversion.predict(
                ydstogo=np.arange(1, 13), yardline_100=np.full(12, yardline),
                down=np.full(12, 4))).ravel()
            assert (np.diff(p) < 0).all(), f"non-monotone at yardline_100={yardline}: {p}"

    def test_the_recommendation_is_one_of_the_three(self, graded):
        assert set(graded.recommended) <= {"go", "punt", "fg"}
