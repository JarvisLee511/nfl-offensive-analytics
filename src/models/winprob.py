"""P(the team with the ball wins) from game state — the currency the fourth-down
decision engine trades in.

    python -m src.models.winprob

Model form is a monotone-constrained gradient boosting classifier on thirteen
features. Three things drove that choice.

*The interaction is the model.* A logit that is additive in the raw state — down,
distance, field position, score, clock — loses badly: 0.49300 grouped-CV log loss
against 0.48316 for the chosen form, and it answers "up 3, own 25, 30 seconds
left, opponent out of timeouts" with 0.73 where the observed rate is 0.99, and
"down 4, 4th and 1 at own 45, 1:30 left" with 0.38 where it is 0.18. Win
probability is not smooth in time. The fix that does most of the work is one
engineered feature, `diff_time_ratio` = score differential divided by exp(-4 x
elapsed share of the game), which is small early and enormous late; an additive
logit on the engineered set closes most of the gap on its own (0.48371, and 0.85
on that first scenario). Trees were preferred over splines because they carried
the endgame better still (0.48316 against 0.48530 for a logit on tensor-product
splines of time x score and time x field position) and because the monotone
constraints below have no clean equivalent in a penalised logit.

*Everything the decision engine needs to be monotone, is.* WP is constrained
non-decreasing in score differential, `diff_time_ratio`, `poss_needed`, own
timeouts and home field, and non-increasing in down, yards to go, field position
and opponent timeouts. This is not cosmetic: the engine works by differencing
win probabilities across counterfactual field positions, so a surface that dips
in the wrong direction anywhere produces a recommendation that is not merely
imprecise but backwards. The constraints also act as regularisation and are
free — they *improve* grouped-CV log loss from 0.48323 to 0.48316 and validation
from 0.47540 to 0.47503.

*Capacity is tiny on purpose.* 387,695 plays come from 2,614 games and every play
in a game shares one label, so the effective sample is nearer 2,600 than 388,000.
Trees are capped at four leaves: six ties it and eight, twelve and sixteen are
worse on grouped CV. Bagging over ten game-level bootstrap resamples was also
tried — it improves CV log loss by 0.0007, a tenth of the game-clustered standard
error, and doubles the number of small dips along the time axis without shrinking
the largest one, so it was not worth ten times the model.

Three things were tested and rejected, recorded here so they are not retried.
Explicit indicators for field-goal and touchdown margins (|lead| in 1-3, 4-8,
9-16) add nothing once `score_differential` and `poss_needed` are present. A "can
I reach field-goal range in the time left" ratio made monotonicity worse without
improving loss. And a "level game, ball in hand, clock running out" term — an
is-tied indicator scaled by the same time decay — does fix the one systematic
miss this model has, pulling the tied-inside-two-minutes cell from 4.9 points low
to 3.5 out of fold, but it costs validation log loss (0.47542 against 0.47503)
and pushes the worst time dip through one percentage point. A two-point gain on
1.5% of plays is not worth paying for in the property the decision engine
depends on, so the miss is documented instead: see `winprob_cells.csv`.

Score differential is capped at +/-28. 14 was clearly worse; 21, 28 and no cap at
all were indistinguishable, so 28 is the loosest cap that still keeps a handful of
50-point blowouts from setting the shape of the tail.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from src.config import DATA, OUTPUTS
from src.models import (
    binary_metrics,
    calibration_table,
    time_split,
    write_csv,
    write_json,
)

MODEL_PATH = OUTPUTS / "model_winprob.joblib"

# The state a caller has to describe. `qtr` and `half_seconds_remaining` are
# derived when absent; timeouts default to three. Everything else is required,
# because guessing a default for score differential or field position would turn
# a caller's bug into a plausible-looking number.
STATE_COLS = [
    "down", "ydstogo", "yardline_100", "score_differential",
    "game_seconds_remaining", "half_seconds_remaining", "qtr",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining", "is_home",
]
REQUIRED_STATE = ["down", "ydstogo", "yardline_100", "score_differential",
                  "game_seconds_remaining", "is_home"]

FEATURES = [
    "down", "ydstogo", "yardline_100", "score_differential",
    "reg_seconds_remaining", "half_seconds_remaining",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "is_home", "is_ot", "diff_time_ratio", "poss_needed", "poss_needed_time_ratio",
]

# Signed by football, not by the fit. Keyed by name rather than position so that
# reordering FEATURES cannot silently attach a constraint to the wrong column.
MONOTONIC = {
    "down": -1,
    "ydstogo": -1,
    "yardline_100": -1,
    "score_differential": +1,
    "posteam_timeouts_remaining": +1,
    "defteam_timeouts_remaining": -1,
    "is_home": +1,
    "diff_time_ratio": +1,
    "poss_needed": +1,
    "poss_needed_time_ratio": +1,
}

SD_CAP = 28.0
REGULATION_SECONDS = 3600.0
HALF_SECONDS = 1800.0

# A touchdown plus the extra point is 7 and a two-point conversion makes 8, so
# eight points is the largest deficit that is still one score. Rounding the
# margin into scores is what makes 8 and 9 further apart than 9 and 16.
POINTS_PER_SCORE = 8.0

# exp(-4 x elapsed share) is the nflverse convention for turning "score
# differential" into "score differential, given how little time is left": it runs
# from 1.0 at kickoff to 0.018 at the whistle, so a 3-point lead reads as 3 early
# and as 164 at the end.
TIME_DECAY_RATE = 4.0

# Grouped-CV log loss is flat between 350 and 500 iterations (0.48312 against
# 0.48316) and rises after, so overall loss cannot separate them. What does
# separate them is the endgame: at 350 the surface is still too smooth to reach
# the extremes, and the out-of-fold error on the late-game cells that a
# fourth-down engine actually queries is 0.0094 against 0.0075 at 500 — up 3 with
# 30 seconds and the opponent out of timeouts comes out at 0.944 rather than
# 0.976 against an observed 0.994. Past 500 that keeps improving but the surface
# starts to buckle: the largest violation of "the leading team gains as the clock
# runs down" goes from 0.0088 at 500 to 0.019 at 700 and 0.023 at 900, a real
# fraction of a fourth-down margin. 500 is the last iteration count that is still
# a tie on loss and still monotone to within a percentage point. The whole sweep
# is in winprob_iterations.csv.
#
# sklearn's own early stopping is switched off deliberately: it splits rows at
# random, which puts plays from the same game on both sides and leaks the label.
HGB_PARAMS = dict(
    max_iter=500,
    learning_rate=0.06,
    max_leaf_nodes=4,
    min_samples_leaf=2000,
    l2_regularization=1.0,
    early_stopping=False,
    random_state=0,
)

CV_SPLITS = 5
N_BOOT = 2000


def load() -> pd.DataFrame:
    return pd.read_parquet(DATA / "win_prob_plays.parquet")


def load_model() -> "WinProbModel":
    from joblib import load as _load
    return _load(MODEL_PATH)


def _plain(obj):
    """numpy scalars out, built-ins in. json cannot encode np.int64, and a metrics
    file that fails to write at the end of a ten-minute fit is a bad way to find
    that out."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


# --------------------------------------------------------------------------- #
# state handling
# --------------------------------------------------------------------------- #
def normalize_states(states) -> pd.DataFrame:
    """A dict, a list of dicts or a DataFrame in; a full, clipped state table out.

    The decision engine builds hypothetical states by hand, so this is where a
    half-specified or out-of-range state is caught and completed rather than
    quietly producing a prediction from a nonsense row. Clipping to the observed
    support matters for the same reason: the model has never seen a 60-point
    margin and should not be asked to invent one.
    """
    if isinstance(states, pd.DataFrame):
        d = states.copy().reset_index(drop=True)
    elif isinstance(states, dict):
        d = pd.DataFrame([states])
    else:
        d = pd.DataFrame(list(states))

    missing = [c for c in REQUIRED_STATE if c not in d.columns]
    if missing:
        raise KeyError(f"win-probability state is missing {missing}; "
                       f"required fields are {REQUIRED_STATE}")

    for c in STATE_COLS:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors="raise").astype(float)

    gsr = d["game_seconds_remaining"].clip(0.0, REGULATION_SECONDS)
    d["game_seconds_remaining"] = gsr
    if "qtr" not in d.columns:
        # Regulation is assumed. Overtime cannot be inferred from the clock —
        # nflverse reports the overtime countdown in `game_seconds_remaining`
        # too, so a caller who means overtime must pass qtr=5 explicitly.
        d["qtr"] = np.select(
            [gsr > 2700, gsr > 1800, gsr > 900], [1.0, 2.0, 3.0], default=4.0)
    d["qtr"] = d["qtr"].clip(1, 5)
    if "half_seconds_remaining" not in d.columns:
        d["half_seconds_remaining"] = np.where(
            (d["qtr"] <= 2) & (gsr > HALF_SECONDS), gsr - HALF_SECONDS, gsr)
    for c, default in (("posteam_timeouts_remaining", 3.0),
                       ("defteam_timeouts_remaining", 3.0)):
        d[c] = d[c].fillna(default) if c in d.columns else default

    d["down"] = d["down"].clip(1, 4)
    d["ydstogo"] = d["ydstogo"].clip(1, 30)
    d["yardline_100"] = d["yardline_100"].clip(1, 99)
    d["score_differential"] = d["score_differential"].clip(-56, 56)
    d["half_seconds_remaining"] = d["half_seconds_remaining"].clip(0.0, HALF_SECONDS)
    d["posteam_timeouts_remaining"] = d["posteam_timeouts_remaining"].clip(0, 3)
    d["defteam_timeouts_remaining"] = d["defteam_timeouts_remaining"].clip(0, 3)
    d["is_home"] = d["is_home"].clip(0, 1)

    # HistGradientBoosting handles missing values natively, which here is the
    # wrong kind of helpful: no training row had one, so a NaN would be routed to
    # whichever side of each split was bigger and come back as a confident number.
    bad = d[STATE_COLS].isna().any(axis=1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} state(s) contain NaN after normalisation, "
                         f"first at row {int(bad.idxmax())}:\n{d[bad].head(3)}")
    return d[STATE_COLS]


def build_features(states, sd_cap: float = SD_CAP) -> pd.DataFrame:
    """The design matrix. Safe to call with either the training table or a
    hand-built counterfactual, which is why it goes through normalize_states.
    `sd_cap` is an argument only so the cap ablation in the bake-off can move it."""
    d = normalize_states(states)
    is_ot = (d["qtr"] == 5).astype(float)
    # In overtime nflverse restarts `game_seconds_remaining` at the overtime
    # clock, so an overtime state is indistinguishable from a fourth quarter one
    # on that column alone. Regulation time left is zero once overtime starts and
    # `is_ot` carries the rest.
    reg = d["game_seconds_remaining"].where(is_ot == 0, 0.0)
    sd = d["score_differential"].clip(-sd_cap, sd_cap)
    decay = np.exp(-TIME_DECAY_RATE * (1.0 - reg / REGULATION_SECONDS))
    scores = np.sign(sd) * np.ceil(np.abs(sd) / POINTS_PER_SCORE)

    f = pd.DataFrame(index=d.index)
    f["down"] = d["down"]
    f["ydstogo"] = d["ydstogo"]
    f["yardline_100"] = d["yardline_100"]
    f["score_differential"] = sd
    f["reg_seconds_remaining"] = reg
    f["half_seconds_remaining"] = d["half_seconds_remaining"]
    f["posteam_timeouts_remaining"] = d["posteam_timeouts_remaining"]
    f["defteam_timeouts_remaining"] = d["defteam_timeouts_remaining"]
    f["is_home"] = d["is_home"]
    f["is_ot"] = is_ot
    f["diff_time_ratio"] = sd / decay
    f["poss_needed"] = scores
    f["poss_needed_time_ratio"] = scores / decay
    return f[FEATURES]


def advance_clock(states, seconds: float) -> pd.DataFrame:
    """The same possession, `seconds` later. Used to price the clock cost of a
    play before comparing options.

    Both clocks run down together. If the half clock would pass zero while the
    game clock has not, the state has crossed into the next half and the half
    clock restarts — a counterfactual that spans halftime is not one this model
    can be trusted on, but it should at least be internally consistent.
    """
    d = normalize_states(states)
    gsr = (d["game_seconds_remaining"] - seconds).clip(lower=0.0)
    hsr = d["half_seconds_remaining"] - seconds
    crossed = (hsr < 0) & (gsr > 0)
    hsr = hsr.where(~crossed, hsr + HALF_SECONDS).clip(lower=0.0)
    out = d.copy()
    out["game_seconds_remaining"] = gsr
    out["half_seconds_remaining"] = hsr
    # overtime keeps its own quarter; regulation re-derives it from the clock
    out["qtr"] = np.where(d["qtr"] == 5, 5.0, np.select(
        [gsr > 2700, gsr > 1800, gsr > 900], [1.0, 2.0, 3.0], default=4.0))
    return out


def flip_possession(states, spot_yardline_100=None, new_yardline_100=None,
                    points_scored: float = 0.0, seconds_elapsed: float = 0.0,
                    timeouts_used: float = 0.0) -> pd.DataFrame:
    """The same game, with the *other* team on offence and first and ten.

    Every fourth-down option except a successful conversion ends here, so this is
    the helper the decision engine leans on hardest and the one where a sign error
    would be invisible and fatal. What changes:

    * `score_differential` negates, after `points_scored` is added. Pass the
      points the team currently on offence just put on the board — 7 for a
      touchdown and the kick, 3 for a made field goal — and the arithmetic comes
      out right: up 4 then scoring a field goal becomes the opponent trailing by
      7, i.e. -7.
    * `yardline_100` is re-expressed from the other end of the field. Give the
      takeover spot in exactly one of two frames:

      `spot_yardline_100` is measured from the *current* offence's point of view,
      the same frame as the input, so it becomes ``100 - spot`` for the new
      offence. This is the frame for a turnover on downs or a missed field goal:
      omit it entirely and the ball changes hands where it already is.

      `new_yardline_100` is already measured from the *new* offence's point of
      view and is used as given. This is the frame `PuntModel.pmf` and
      `punts.parquet.opp_yardline_100` report — the receiving team's distance to
      the end zone it is attacking — so a punt outcome passes straight through
      with no arithmetic.
    * timeouts swap sides, `is_home` flips, down resets to 1 and distance to 10
      (or to the goal line inside the ten).
    * the clock runs `seconds_elapsed` and the offence that just lost the ball
      may have spent `timeouts_used` of its own on the way.
    """
    if spot_yardline_100 is not None and new_yardline_100 is not None:
        raise ValueError("give spot_yardline_100 or new_yardline_100, not both")

    d = advance_clock(states, seconds_elapsed)
    if new_yardline_100 is not None:
        new_yl = np.clip(np.asarray(new_yardline_100, dtype=float), 1.0, 99.0)
    else:
        spot = d["yardline_100"] if spot_yardline_100 is None else \
            np.clip(np.asarray(spot_yardline_100, dtype=float), 1.0, 99.0)
        new_yl = 100.0 - np.asarray(spot, dtype=float)

    out = d.copy()
    out["score_differential"] = -(d["score_differential"] + points_scored)
    out["yardline_100"] = np.clip(new_yl, 1.0, 99.0)
    out["down"] = 1.0
    out["ydstogo"] = np.minimum(10.0, out["yardline_100"])
    out["posteam_timeouts_remaining"] = d["defteam_timeouts_remaining"]
    out["defteam_timeouts_remaining"] = (d["posteam_timeouts_remaining"]
                                        - timeouts_used).clip(lower=0.0)
    out["is_home"] = 1.0 - d["is_home"]
    return normalize_states(out)


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
class WinProbModel:
    """P(posteam wins | game state)."""

    def __init__(self, **params) -> None:
        self.params = {**HGB_PARAMS, **params}
        self.clf = HistGradientBoostingClassifier(monotonic_cst=MONOTONIC, **self.params)
        self.fit_seasons: tuple[int, int] | None = None

    def fit(self, train: pd.DataFrame) -> "WinProbModel":
        self.clf.fit(build_features(train), train["posteam_won"].to_numpy())
        self.fit_seasons = (int(train["season"].min()), int(train["season"].max()))
        return self

    def predict(self, states) -> np.ndarray:
        """Any valid state or batch of states in, probability array out.

        Accepts a dict, a list of dicts or a DataFrame, in any order, including
        states no game ever reached — that is the whole point of the counterfactual
        interface. Returns one probability per row, aligned with the input.
        """
        return self.clf.predict_proba(build_features(states))[:, 1]

    def predict_frame(self, d: pd.DataFrame) -> np.ndarray:
        return self.predict(d)


# --------------------------------------------------------------------------- #
# uncertainty and scoring
# --------------------------------------------------------------------------- #
def _game_bootstrap(y, preds: dict, game_id, n_boot: int = N_BOOT, seed: int = 0) -> dict:
    """Resample whole games. Every play in a game carries the same label, so plays
    are not independent draws: a play-level interval on 40,000 plays would be
    roughly twelve times too narrow, and every claim of the form "model A beats
    model B" has to clear this bar rather than that one.

    Differences are paired on the same resamples, which is what makes a gap far
    smaller than either model's own interval still meaningful.
    """
    y = np.asarray(y, float)
    codes, uniq = pd.factorize(np.asarray(game_id))
    n_g = np.bincount(codes, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    n_draw = n_g[draw].sum(axis=1)

    per_game, out = {}, {"n_games": int(len(uniq)), "n_resamples": int(n_boot),
                         "per_model": {}, "diff_vs_model": {}}
    for name, p in preds.items():
        p = np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
        ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        per_game[name] = np.bincount(codes, weights=ll, minlength=len(uniq))
        boot = per_game[name][draw].sum(axis=1) / n_draw
        out["per_model"][name] = {
            "log_loss": float(per_game[name].sum() / n_g.sum()),
            "log_loss_se": float(boot.std(ddof=1)),
            "log_loss_ci95": [float(np.percentile(boot, 2.5)),
                              float(np.percentile(boot, 97.5))],
        }
    ref = per_game["model"]
    for name, ll_g in per_game.items():
        if name == "model":
            continue
        diff = ((ll_g - ref)[draw].sum(axis=1)) / n_draw
        out["diff_vs_model"][name] = {
            "log_loss_improvement": float((ll_g.sum() - ref.sum()) / n_g.sum()),
            "se": float(diff.std(ddof=1)),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "p_model_no_better": float((diff <= 0).mean()),
        }
    return out


def _design_effect(y, p, game_id) -> dict:
    """How much of the 40,000-play sample is real information?

    The ratio of a game-clustered variance to the variance the same numbers would
    have if plays were independent. Divide the play count by it and you get the
    honest sample size for any statement about this model's accuracy.
    """
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-12, 1 - 1e-12)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    codes, uniq = pd.factorize(np.asarray(game_id))
    n_g = np.bincount(codes, minlength=len(uniq)).astype(float)
    g_mean = np.bincount(codes, weights=ll, minlength=len(uniq)) / n_g
    iid_var = ll.var(ddof=1) / len(ll)
    # variance of the play-weighted mean of per-game means, treating games as the
    # sampling unit
    w = n_g / n_g.sum()
    clustered_var = float((w ** 2 * ((g_mean - ll.mean()) ** 2)).sum()
                          * len(uniq) / (len(uniq) - 1))
    deff = clustered_var / iid_var
    return {
        "n_plays": int(len(ll)),
        "n_games": int(len(uniq)),
        "plays_per_game": round(float(len(ll) / len(uniq)), 1),
        "design_effect": round(float(deff), 1),
        "effective_n_plays": int(round(len(ll) / deff)),
        "iid_se": float(np.sqrt(iid_var)),
        "game_clustered_se": float(np.sqrt(clustered_var)),
    }


# --------------------------------------------------------------------------- #
# model selection
# --------------------------------------------------------------------------- #
def _oof(train: pd.DataFrame, fit_predict, n_splits: int = CV_SPLITS) -> np.ndarray:
    """Out-of-fold predictions with whole games held out.

    Model form is chosen on this rather than on the 2023 validation season alone
    because 2023 is 272 games and a game-clustered bootstrap puts +/-0.02 log loss
    around it — an order of magnitude wider than the gaps between the candidates.
    Holding out games rather than rows is not optional: a random row split puts
    plays from the same game, sharing one label, on both sides, and every
    candidate would then score about 0.30 instead of 0.48.
    """
    y = train["posteam_won"].to_numpy()
    oof = np.zeros(len(train), dtype=float)
    for tr, te in GroupKFold(n_splits=n_splits).split(train, y, groups=train["game_id"]):
        oof[te] = fit_predict(train.iloc[tr], train.iloc[te])
    return oof


class _SplineTensorLogit:
    """The serious parametric challenger: a logit on cubic B-spline bases of
    log-time, score differential, field position and log-distance, plus the full
    time x score and time x field-position tensor products. This is the honest way
    to give a linear model the endgame, and it is what the tree ensemble had to
    beat rather than a straw-man additive fit."""

    KNOTS = dict(time=8, score=9, yardline=6, ydstogo=5)

    def __init__(self, C: float = 1.0) -> None:
        self.C = C

    def _basis(self, f: pd.DataFrame, fit: bool = False) -> np.ndarray:
        raw = {
            "time": np.log1p(f["reg_seconds_remaining"].to_numpy()).reshape(-1, 1),
            "score": f["score_differential"].to_numpy().reshape(-1, 1),
            "yardline": f["yardline_100"].to_numpy().reshape(-1, 1),
            "ydstogo": np.log1p(f["ydstogo"].to_numpy()).reshape(-1, 1),
        }
        if fit:
            self.sp_ = {k: SplineTransformer(n_knots=n, degree=3, knots="quantile").fit(raw[k])
                        for k, n in self.KNOTS.items()}
        B = {k: self.sp_[k].transform(v) for k, v in raw.items()}
        n = len(f)
        tensor = [(B["time"][:, :, None] * B[k][:, None, :]).reshape(n, -1)
                  for k in ("score", "yardline")]
        rest = f[[c for c in FEATURES if c not in
                  ("reg_seconds_remaining", "score_differential", "yardline_100", "ydstogo")]]
        return np.hstack([*B.values(), *tensor, rest.to_numpy()])

    def fit(self, f: pd.DataFrame, y) -> "_SplineTensorLogit":
        X = self._basis(f, fit=True)
        self.scaler_ = StandardScaler().fit(X)
        self.logit_ = LogisticRegression(max_iter=4000, C=self.C).fit(
            self.scaler_.transform(X), y)
        return self

    def predict(self, f: pd.DataFrame) -> np.ndarray:
        return self.logit_.predict_proba(self.scaler_.transform(self._basis(f)))[:, 1]


def _bake_off(train: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """Every candidate that was actually considered, so the choice is auditable.

    Test season is deliberately absent. Selecting on it and then reporting it
    would make the reported number an in-sample one.
    """
    y_val = val["posteam_won"].to_numpy()

    def const(tr, ev):
        return np.full(len(ev), 0.5)

    def home_only(tr, ev):
        rate = tr.groupby("is_home")["posteam_won"].mean()
        return ev["is_home"].map(rate).to_numpy()

    def logit_raw(tr, ev):
        cols = ["down", "ydstogo", "yardline_100", "score_differential",
                "game_seconds_remaining", "half_seconds_remaining", "qtr",
                "posteam_timeouts_remaining", "defteam_timeouts_remaining", "is_home"]
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        m.fit(tr[cols], tr["posteam_won"])
        return m.predict_proba(ev[cols])[:, 1]

    def logit_eng(tr, ev):
        m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))
        m.fit(build_features(tr), tr["posteam_won"])
        return m.predict_proba(build_features(ev))[:, 1]

    def spline_tensor(tr, ev):
        m = _SplineTensorLogit().fit(build_features(tr), tr["posteam_won"].to_numpy())
        return m.predict(build_features(ev))

    def gbm_raw(tr, ev):
        cols = ["down", "ydstogo", "yardline_100", "score_differential",
                "game_seconds_remaining", "half_seconds_remaining", "qtr",
                "posteam_timeouts_remaining", "defteam_timeouts_remaining", "is_home"]
        m = HistGradientBoostingClassifier(**HGB_PARAMS)
        m.fit(tr[cols], tr["posteam_won"])
        return m.predict_proba(ev[cols])[:, 1]

    def gbm(mono=None, cap: float = SD_CAP, **kw):
        def f(tr, ev):
            m = HistGradientBoostingClassifier(monotonic_cst=mono, **{**HGB_PARAMS, **kw})
            m.fit(build_features(tr, sd_cap=cap), tr["posteam_won"])
            return m.predict_proba(build_features(ev, sd_cap=cap))[:, 1]
        return f

    def gbm_bagged(tr, ev, n_bags: int = 10):
        """Averaged over game-level bootstrap resamples — resampling whole games is
        the only resampling that respects the clustering."""
        rng = np.random.default_rng(0)
        idx = {k: np.asarray(v) for k, v in tr.reset_index(drop=True)
               .groupby("game_id").indices.items()}
        keys, Xtr, Xev = list(idx), build_features(tr), build_features(ev)
        y = tr["posteam_won"].to_numpy()
        ps = []
        for b in range(n_bags):
            rows = np.concatenate([idx[keys[i]] for i in
                                   rng.integers(0, len(keys), size=len(keys))])
            m = HistGradientBoostingClassifier(monotonic_cst=MONOTONIC,
                                               **{**HGB_PARAMS, "random_state": b})
            m.fit(Xtr.iloc[rows], y[rows])
            ps.append(m.predict_proba(Xev)[:, 1])
        return np.mean(ps, axis=0)

    candidates = [
        ("always 0.5", const),
        ("home field only (constant)", home_only),
        ("logit, additive in raw state", logit_raw),
        ("logit, additive in engineered features", logit_eng),
        ("logit, splines + time x score tensor", spline_tensor),
        ("gradient boosting, raw state only", gbm_raw),
        ("gradient boosting, engineered, unconstrained", gbm()),
        ("gradient boosting, engineered, monotone  [CHOSEN]", gbm(MONOTONIC)),
        ("  ablation: score capped at 14", gbm(MONOTONIC, cap=14.0)),
        ("  ablation: 16 leaves", gbm(MONOTONIC, max_leaf_nodes=16)),
        ("  ablation: bagged over 10 game bootstraps", gbm_bagged),
    ]

    rows = []
    for name, fn in candidates:
        oof = _oof(train, fn)
        p_val = fn(train, val)
        rows.append({
            "candidate": name,
            "grouped_cv_log_loss": round(float(log_loss(train["posteam_won"], oof,
                                                        labels=[0, 1])), 5),
            "grouped_cv_brier": round(float(brier_score_loss(train["posteam_won"], oof)), 5),
            "val_2023_log_loss": round(float(log_loss(y_val, p_val, labels=[0, 1])), 5),
            "val_2023_brier": round(float(brier_score_loss(y_val, p_val)), 5),
        })
        print(f"  {name:52s} cv {rows[-1]['grouped_cv_log_loss']:.5f}  "
              f"val {rows[-1]['val_2023_log_loss']:.5f}")
    return pd.DataFrame(rows)


# The corners a fourth-down engine spends its time in. Probability-bucket
# calibration can look flawless while a specific late-game cell is five points
# off, and these cells are where being five points off changes a recommendation.
ENDGAME_CELLS = [
    ("up 1-3, under 2:00, opponent out of timeouts",
     "qtr == 4 and score_differential >= 1 and score_differential <= 3 "
     "and game_seconds_remaining <= 120 and defteam_timeouts_remaining == 0"),
    ("up 1-3, under 2:00, opponent has timeouts",
     "qtr == 4 and score_differential >= 1 and score_differential <= 3 "
     "and game_seconds_remaining <= 120 and defteam_timeouts_remaining > 0"),
    ("up 4-8, under 2:00",
     "qtr == 4 and score_differential >= 4 and score_differential <= 8 "
     "and game_seconds_remaining <= 120"),
    ("up 9-16, under 5:00",
     "qtr == 4 and score_differential >= 9 and score_differential <= 16 "
     "and game_seconds_remaining <= 300"),
    ("tied, under 2:00", "qtr == 4 and score_differential == 0 "
                         "and game_seconds_remaining <= 120"),
    ("down 1-3, under 2:00",
     "qtr == 4 and score_differential >= -3 and score_differential <= -1 "
     "and game_seconds_remaining <= 120"),
    ("down 4-8, under 2:00",
     "qtr == 4 and score_differential >= -8 and score_differential <= -4 "
     "and game_seconds_remaining <= 120"),
    ("down 9-16, under 5:00",
     "qtr == 4 and score_differential >= -16 and score_differential <= -9 "
     "and game_seconds_remaining <= 300"),
    ("up 1-8, 2:00 to 8:00",
     "qtr == 4 and score_differential >= 1 and score_differential <= 8 "
     "and game_seconds_remaining > 120 and game_seconds_remaining <= 480"),
    ("fourth down, opponent 30-45, second half",
     "down == 4 and qtr >= 3 and yardline_100 >= 30 and yardline_100 <= 45"),
]


def _cell_calibration(frame: pd.DataFrame, p, label: str) -> pd.DataFrame:
    """Observed against predicted in named game states rather than probability
    buckets."""
    d = frame.assign(_p=np.asarray(p))
    rows = []
    for name, query in ENDGAME_CELLS:
        sub = d.query(query)
        if not len(sub):
            continue
        obs, pred = float(sub["posteam_won"].mean()), float(sub["_p"].mean())
        rows.append({"split": label, "cell": name, "n_plays": int(len(sub)),
                     "n_games": int(sub["game_id"].nunique()),
                     "observed": round(obs, 4), "mean_pred": round(pred, 4),
                     "diff_pp": round((obs - pred) * 100, 2),
                     "se_pp": round(float(np.sqrt(max(obs * (1 - obs), 1e-9)
                                                  / sub["game_id"].nunique()) * 100), 2)})
    return pd.DataFrame(rows)


def _cell_error(frame: pd.DataFrame, p) -> float:
    """One number for "how wrong is the model where it matters", weighted by games
    so a cell with 1,000 plays from 200 games does not outvote everything else."""
    c = _cell_calibration(frame, p, "")
    return float((c["n_games"] / c["n_games"].sum() * c["diff_pp"].abs()).sum() / 100.0)


def _iteration_sweep(train: pd.DataFrame,
                     iters=(150, 250, 350, 500, 700, 900)) -> pd.DataFrame:
    """Where boosting stops learning football and starts fitting individual games.

    Three columns because overall log loss alone does not decide it. Cell error is
    computed out of fold, so more iterations do not flatter themselves, and the
    monotonicity column is what stops the sweep from simply running to the
    validation optimum.
    """
    grid = _mono_grid()
    rows = []
    for it in iters:
        def fn(tr, ev, it=it):
            m = HistGradientBoostingClassifier(monotonic_cst=MONOTONIC,
                                               **{**HGB_PARAMS, "max_iter": it})
            m.fit(build_features(tr), tr["posteam_won"])
            return m.predict_proba(build_features(ev))[:, 1]
        oof = _oof(train, fn)
        full = HistGradientBoostingClassifier(monotonic_cst=MONOTONIC,
                                              **{**HGB_PARAMS, "max_iter": it})
        full.fit(build_features(train), train["posteam_won"])
        g = grid.assign(p=full.predict_proba(build_features(grid))[:, 1])
        worst = 0.0
        for (sd, _), sub in g.groupby(["score_differential", "yardline_100"]):
            if sd <= 0:
                continue
            dv = np.diff(sub.sort_values("game_seconds_remaining", ascending=False)["p"])
            worst = max(worst, float(-dv.min()) if len(dv) and dv.min() < 0 else 0.0)
        rows.append({
            "max_iter": it,
            "grouped_cv_log_loss": round(float(log_loss(train["posteam_won"], oof,
                                                        labels=[0, 1])), 5),
            "oof_endgame_cell_error": round(_cell_error(train, oof), 4),
            "max_leading_team_time_violation": round(worst, 4),
        })
        print(f"    max_iter={it:5d}  cv {rows[-1]['grouped_cv_log_loss']:.5f}  "
              f"cell err {rows[-1]['oof_endgame_cell_error']:.4f}  "
              f"worst time dip {rows[-1]['max_leading_team_time_violation']:.4f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# sanity checks
# --------------------------------------------------------------------------- #
def _state(**kw) -> dict:
    """A first-and-ten state with sensible defaults, so a scenario only has to say
    what makes it interesting."""
    s = dict(down=1, ydstogo=10, yardline_100=75, score_differential=0,
             game_seconds_remaining=3600, posteam_timeouts_remaining=3,
             defteam_timeouts_remaining=3, is_home=1)
    s.update(kw)
    return s


# label, state, expected range, and a query over the play table that says what
# actually happened in that neighbourhood. The expectation column is the prior
# the model has to answer to; the empirical column is what the data says, and
# where they disagree the data wins.
SCENARIOS = [
    ("tied, own 25, opening drive, home", _state(),
     (0.48, 0.60),
     "game_seconds_remaining >= 3540 and score_differential == 0 and is_home == 1"),
    ("tied, own 25, opening drive, away", _state(is_home=0),
     (0.40, 0.52),
     "game_seconds_remaining >= 3540 and score_differential == 0 and is_home == 0"),
    ("up 3, own 25, 0:30 left, opponent out of timeouts",
     _state(score_differential=3, game_seconds_remaining=30, qtr=4,
            posteam_timeouts_remaining=2, defteam_timeouts_remaining=0),
     (0.90, 1.00),
     "qtr == 4 and score_differential == 3 and game_seconds_remaining <= 60 "
     "and defteam_timeouts_remaining == 0"),
    ("down 7, own 25, 2:00 left",
     _state(score_differential=-7, game_seconds_remaining=120, qtr=4),
     (0.08, 0.25),
     "qtr == 4 and score_differential == -7 and game_seconds_remaining >= 90 "
     "and game_seconds_remaining <= 180"),
    ("up 14, own 25, start of 4th quarter",
     _state(score_differential=14, game_seconds_remaining=900, qtr=4),
     (0.85, 0.97),
     "qtr == 4 and score_differential >= 13 and score_differential <= 15 "
     "and game_seconds_remaining >= 780"),
    # not in the brief, but these are the states the decision engine spends its
    # time in, so they are worth a reader's eye too
    ("tied, 4th and 2 at opponent 40, 5:00 left",
     _state(down=4, ydstogo=2, yardline_100=40, game_seconds_remaining=300, qtr=4),
     (0.50, 0.70),
     "qtr == 4 and down == 4 and score_differential == 0 and yardline_100 >= 35 "
     "and yardline_100 <= 45 and game_seconds_remaining >= 180 "
     "and game_seconds_remaining <= 420"),
    ("down 4, 4th and 1 at own 45, 1:30 left",
     _state(down=4, ydstogo=1, yardline_100=55, score_differential=-4,
            game_seconds_remaining=90, qtr=4),
     (0.05, 0.30),
     "qtr == 4 and score_differential == -4 and game_seconds_remaining <= 150 "
     "and yardline_100 >= 45 and yardline_100 <= 65"),
    ("up 21, own 25, halftime whistle approaching",
     _state(score_differential=21, game_seconds_remaining=1810,
            half_seconds_remaining=10, qtr=2),
     (0.93, 1.00),
     "qtr == 2 and score_differential >= 19 and score_differential <= 23 "
     "and half_seconds_remaining <= 120"),
    ("tied in overtime, own 25, first possession",
     _state(score_differential=0, game_seconds_remaining=600,
            half_seconds_remaining=600, qtr=5),
     (0.55, 0.75),
     "qtr == 5 and score_differential == 0 and game_seconds_remaining >= 480"),
]


def _scenario_table(model: WinProbModel, train: pd.DataFrame) -> pd.DataFrame:
    """Model answer beside the observed rate in the same neighbourhood.

    Empirical rates come from the training seasons only. They are a fit check, not
    an out-of-sample claim, and keeping 2023-2024 out of them means no judgement
    reported here was informed by the held-out data.
    """
    rows = []
    for label, state, (lo, hi), query in SCENARIOS:
        p = float(model.predict(state)[0])
        sub = train.query(query) if query else train.iloc[:0]
        # the completed state, not the shorthand, so the CSV shows what the model
        # was actually asked rather than what the scenario bothered to specify
        full = normalize_states(state).iloc[0]
        rows.append({
            "scenario": label,
            "model_win_prob": round(p, 4),
            "expected_low": lo,
            "expected_high": hi,
            "in_expected_range": bool(lo <= p <= hi),
            "empirical_2015_2022": round(float(sub["posteam_won"].mean()), 4) if len(sub) else None,
            "empirical_n_plays": int(len(sub)),
            "empirical_n_games": int(sub["game_id"].nunique()) if len(sub) else 0,
            "empirical_se": round(float(np.sqrt(max(sub["posteam_won"].mean()
                                                    * (1 - sub["posteam_won"].mean()), 1e-9)
                                                / max(sub["game_id"].nunique(), 1))), 4)
            if len(sub) else None,
            **{k: float(full[k]) for k in STATE_COLS},
        })
    return pd.DataFrame(rows)


def _mono_grid() -> pd.DataFrame:
    """A grid dense enough in the endgame to catch a kink and coarse enough to
    read. Fourth quarter and the last two minutes get most of the time points
    because that is where the surface is steep."""
    times = [3540, 3300, 3000, 2700, 2400, 2100, 1900, 1750, 1500, 1200,
             900, 700, 500, 300, 180, 120, 60, 30, 10]
    return pd.DataFrame([_state(yardline_100=yl, score_differential=sd,
                                game_seconds_remaining=t)
                         for sd in range(-24, 25) for t in times
                         for yl in (80, 50, 20)])


def _monotonicity(model: WinProbModel) -> tuple[pd.DataFrame, dict]:
    """Numerical check of every direction the decision engine differences along.

    Six of these are supposed to hold by construction, and checking them is not
    ceremony: the constraints are attached to columns by name, and this is what
    proves each one landed on the column it was meant for.

    The trailing-team row is reported but not required. A team down one to three
    with the ball genuinely gains win probability as the clock runs down — it only
    needs a field goal, and less time left means less time for a reply — so the
    naive rule "the trailing team must get worse as time runs out" is false
    football and the model is right to break it.
    """
    grid = _mono_grid()
    grid["p"] = model.predict(grid)
    rows, worst = [], {}

    def record(name, mags, n_pairs, required=True, worst_cells=None):
        mags = np.asarray(mags, float)
        rows.append({
            "check": name,
            "required": required,
            "n_comparisons": int(n_pairs),
            "n_violations": int(len(mags)),
            "pct_violations": round(100.0 * len(mags) / max(n_pairs, 1), 2),
            "max_violation": round(float(mags.max()) if len(mags) else 0.0, 5),
            "median_violation": round(float(np.median(mags)) if len(mags) else 0.0, 5),
            "n_violations_over_0.01": int((mags > 0.01).sum()) if len(mags) else 0,
        })
        if worst_cells:
            worst[name] = worst_cells

    # increasing in score differential, at fixed time and spot
    mags, n = [], 0
    for _, sub in grid.groupby(["game_seconds_remaining", "yardline_100"]):
        dv = np.diff(sub.sort_values("score_differential")["p"].to_numpy())
        n += len(dv)
        mags.extend(-dv[dv < -1e-9])
    record("P(win) increasing in score_differential", mags, n)

    # the clock: the leading team must gain, the trailing team is not required to
    for sign, name, required in ((1, "leading team gains as the clock runs down", True),
                                 (-1, "trailing team loses as the clock runs down", False)):
        mags, n, cells = [], 0, []
        for (sd, yl), sub in grid.groupby(["score_differential", "yardline_100"]):
            if np.sign(sd) != sign:
                continue
            s = sub.sort_values("game_seconds_remaining", ascending=False)
            dv = np.diff(s["p"].to_numpy()) * sign
            n += len(dv)
            bad = np.where(dv < -1e-9)[0]
            mags.extend(-dv[bad])
            t = s["game_seconds_remaining"].to_numpy()
            for i in bad:
                cells.append({"score_differential": int(sd), "yardline_100": int(yl),
                              "seconds_from": float(t[i]), "seconds_to": float(t[i + 1]),
                              "drop": round(float(-dv[i]), 5)})
        cells = sorted(cells, key=lambda c: -c["drop"])[:8]
        record(name, mags, n, required=required, worst_cells=cells)

    # the four axes the engine differences along most: each varied on its own with
    # a spread of score/clock states behind it
    axes = [("yardline_100", np.arange(1, 100, 2), -1),
            ("ydstogo", np.arange(1, 21), -1),
            ("down", np.array([1, 2, 3, 4]), -1),
            ("posteam_timeouts_remaining", np.array([0, 1, 2, 3]), +1),
            ("defteam_timeouts_remaining", np.array([0, 1, 2, 3]), -1),
            ("is_home", np.array([0, 1]), +1)]
    backdrop = pd.DataFrame([_state(score_differential=sd, game_seconds_remaining=t)
                             for sd in (-14, -7, -3, 0, 3, 7, 14)
                             for t in (3000, 1700, 900, 300, 60)])
    for col, values, want in axes:
        P = np.column_stack([model.predict(backdrop.assign(**{col: float(v)}))
                             for v in values])
        dv = np.diff(P, axis=1) * want
        record(f"P(win) monotone in {col} (sign {want:+d})",
               -dv[dv < -1e-9], dv.size)

    return pd.DataFrame(rows), worst


def _unit_checks(model: WinProbModel) -> pd.DataFrame:
    """Sign conventions in flip_possession, checked as arithmetic rather than
    trusted. Each row is a claim about what the flipped state should be; the
    assertions below make a wrong one fail the build rather than quietly ship."""
    checks = []

    # turnover on downs at the opponent's 40: they take over 60 yards from our end
    before = _state(down=4, ydstogo=2, yardline_100=40, score_differential=3,
                    game_seconds_remaining=600, qtr=4, posteam_timeouts_remaining=2,
                    defteam_timeouts_remaining=1, is_home=1)
    after = flip_possession(before, seconds_elapsed=6).iloc[0]
    checks.append(("turnover on downs at opponent 40", after,
                   dict(yardline_100=60.0, score_differential=-3.0, down=1.0, ydstogo=10.0,
                        is_home=0.0, posteam_timeouts_remaining=1.0,
                        defteam_timeouts_remaining=2.0, game_seconds_remaining=594.0)))

    # a punt whose outcome the punt model reports in the receiving team's frame
    punt = flip_possession(_state(down=4, ydstogo=8, yardline_100=70,
                                  score_differential=-2, game_seconds_remaining=800,
                                  qtr=4, is_home=0),
                           new_yardline_100=88, seconds_elapsed=12).iloc[0]
    checks.append(("punt, opponent starts at their own 12", punt,
                   dict(yardline_100=88.0, score_differential=2.0, is_home=1.0,
                        game_seconds_remaining=788.0)))

    # the same physical spot expressed in our own frame must agree
    same = flip_possession(_state(down=4, ydstogo=8, yardline_100=70,
                                  score_differential=-2, game_seconds_remaining=800,
                                  qtr=4, is_home=0),
                           spot_yardline_100=12, seconds_elapsed=12).iloc[0]
    checks.append(("same punt described in our own frame", same,
                   dict(yardline_100=88.0, score_differential=2.0)))

    # touchdown then kickoff: up 4 becomes down 11 for them
    td = flip_possession(_state(down=4, ydstogo=1, yardline_100=3, score_differential=4,
                                game_seconds_remaining=400, qtr=4),
                         new_yardline_100=75, points_scored=7, seconds_elapsed=5).iloc[0]
    checks.append(("touchdown + kick, then kickoff", td,
                   dict(score_differential=-11.0, yardline_100=75.0, is_home=0.0)))

    # inside the ten the new offence is not first-and-ten
    goal = flip_possession(_state(down=4, ydstogo=3, yardline_100=95,
                                  score_differential=0, game_seconds_remaining=200,
                                  qtr=4)).iloc[0]
    checks.append(("turnover at our own 5", goal,
                   dict(yardline_100=5.0, ydstogo=5.0, down=1.0)))

    rows = []
    for label, got, want in checks:
        for field, expected in want.items():
            rows.append({"check": label, "field": field, "expected": expected,
                         "actual": float(got[field]),
                         "ok": bool(abs(float(got[field]) - expected) < 1e-9)})
    out = pd.DataFrame(rows)

    # a flip must also move the probability the right way: giving the ball away
    # while ahead cannot make the opponent's win probability exceed ours
    s = _state(down=4, ydstogo=6, yardline_100=45, score_differential=3,
               game_seconds_remaining=420, qtr=4)
    p_us = float(model.predict(s)[0])
    p_them = float(model.predict(flip_possession(s, new_yardline_100=75,
                                                 seconds_elapsed=10))[0])
    out = pd.concat([out, pd.DataFrame([{
        "check": "flip is a zero-sum swap of a lead",
        "field": "p_them < p_us", "expected": 1.0,
        "actual": round(p_them, 4), "ok": bool(p_them < p_us)}])], ignore_index=True)
    out.attrs["p_us"], out.attrs["p_them"] = p_us, p_them
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    d = load()
    train, val, test = time_split(d)
    print(f"win prob: train {len(train):,} plays / {train.game_id.nunique()} games "
          f"({train.season.min()}-{train.season.max()})  "
          f"val {len(val):,}/{val.game_id.nunique()}  test {len(test):,}/{test.game_id.nunique()}")

    print("\nmodel selection (grouped by game inside the train seasons; lower is better):")
    selection = _bake_off(train, val)

    print("\n  boosting iterations:")
    sweep = _iteration_sweep(train)

    model = WinProbModel().fit(train)
    p_val, p_test = model.predict(val), model.predict(test)
    home_rate = train.groupby("is_home")["posteam_won"].mean()

    baselines = {
        "always_0.5": (np.full(len(val), 0.5), np.full(len(test), 0.5)),
        "home_field_only": (val["is_home"].map(home_rate).to_numpy(),
                            test["is_home"].map(home_rate).to_numpy()),
    }

    metrics = {
        "chosen_form": ("monotone-constrained HistGradientBoostingClassifier on 13 "
                        "features, 4 leaves, 500 iterations"),
        "features": FEATURES,
        "monotonic_constraints": MONOTONIC,
        "score_differential_cap": SD_CAP,
        "fit_seasons": list(model.fit_seasons),
        "sample": {
            "train": {"plays": int(len(train)), "games": int(train.game_id.nunique())},
            "validation_2023": {"plays": int(len(val)), "games": int(val.game_id.nunique())},
            "test_2024": {"plays": int(len(test)), "games": int(test.game_id.nunique())},
        },
        "validation_2023": {"model": binary_metrics(val["posteam_won"], p_val)},
        "test_2024": {"model": binary_metrics(test["posteam_won"], p_test)},
        "train_in_sample": binary_metrics(train["posteam_won"], model.predict(train)),
    }
    for name, (pv, pt) in baselines.items():
        metrics["validation_2023"][name] = binary_metrics(val["posteam_won"], pv)
        metrics["test_2024"][name] = binary_metrics(test["posteam_won"], pt)

    print("\nheadline (log loss / Brier):")
    for split, y, preds in (("validation_2023", val["posteam_won"], {"model": p_val,
                                                                    **{k: v[0] for k, v in baselines.items()}}),
                            ("test_2024", test["posteam_won"], {"model": p_test,
                                                                **{k: v[1] for k, v in baselines.items()}})):
        for name in preds:
            m = metrics[split][name]
            print(f"  {split:16s} {name:16s} {m['log_loss']:.5f} / {m['brier']:.5f}")

    # game-clustered uncertainty, and the paired gap against each baseline
    for split, sub, preds in (("validation_2023", val, {"model": p_val,
                                                        **{k: v[0] for k, v in baselines.items()}}),
                              ("test_2024", test, {"model": p_test,
                                                   **{k: v[1] for k, v in baselines.items()}})):
        boot = _game_bootstrap(sub["posteam_won"], preds, sub["game_id"])
        metrics[split]["game_clustered_bootstrap"] = boot
        metrics[split]["design_effect"] = _design_effect(sub["posteam_won"],
                                                         preds["model"], sub["game_id"])
        de = metrics[split]["design_effect"]
        print(f"\n  {split}: {de['n_plays']:,} plays but design effect {de['design_effect']}"
              f" -> effective n ~ {de['effective_n_plays']:,} plays "
              f"({de['n_games']} games)")
        print(f"    model log loss {boot['per_model']['model']['log_loss']:.5f} "
              f"+/- {boot['per_model']['model']['log_loss_se']:.5f} (game-clustered SE)")
        for name, gap in boot["diff_vs_model"].items():
            print(f"    beats {name:16s} by {gap['log_loss_improvement']:.5f} "
                  f"+/- {gap['se']:.5f}  95% CI "
                  f"[{gap['ci95'][0]:.4f}, {gap['ci95'][1]:.4f}]")

    edges = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    cal = pd.concat([
        calibration_table(val["posteam_won"], p_val, edges).assign(split="validation_2023"),
        calibration_table(test["posteam_won"], p_test, edges).assign(split="test_2024"),
    ], ignore_index=True)
    print("\nvalidation calibration (2023):")
    print(cal[cal.split == "validation_2023"].to_string(index=False))
    metrics["calibration_worst_bucket"] = {
        split: max(sub.to_dict("records"), key=lambda r: abs(r["diff_pp"]))
        for split, sub in cal.groupby("split")
    }

    cells = pd.concat([_cell_calibration(val, p_val, "validation_2023"),
                       _cell_calibration(test, p_test, "test_2024")], ignore_index=True)
    print("\ncalibration in the game states the decision engine queries:")
    print(cells.to_string(index=False))
    metrics["endgame_cell_error"] = {
        "validation_2023": round(_cell_error(val, p_val), 4),
        "test_2024": round(_cell_error(test, p_test), 4),
    }

    scen = _scenario_table(model, train)
    print("\nsanity scenarios:")
    print(scen[["scenario", "model_win_prob", "expected_low", "expected_high",
                "in_expected_range", "empirical_2015_2022", "empirical_n_games",
                "empirical_se"]].to_string(index=False))

    mono, worst = _monotonicity(model)
    print("\nmonotonicity:")
    print(mono.to_string(index=False))
    metrics["monotonicity"] = mono.to_dict("records")
    metrics["monotonicity_worst_cells"] = worst

    units = _unit_checks(model)
    print("\nflip_possession unit checks:")
    print(units.to_string(index=False))
    print(f"  4th and 6 at the opponent 45, up 3, 7:00 left: we are "
          f"{units.attrs['p_us']:.4f}; hand it to them at their own 25 and they are "
          f"{units.attrs['p_them']:.4f}")
    metrics["unit_checks_all_pass"] = bool(units["ok"].all())
    # str/float rather than the frame's numpy types, which json cannot encode
    metrics["model_selection_grouped_cv"] = {str(k): float(v) for k, v in
                                             zip(selection["candidate"],
                                                 selection["grouped_cv_log_loss"])}
    metrics["model_selection_val_2023"] = {str(k): float(v) for k, v in
                                           zip(selection["candidate"],
                                               selection["val_2023_log_loss"])}
    metrics["iteration_sweep"] = sweep.to_dict("records")

    write_json(OUTPUTS / "metrics_winprob.json", _plain(metrics))
    write_csv(OUTPUTS / "calibration_winprob.csv", cal)
    write_csv(OUTPUTS / "model_selection_winprob.csv", selection)
    write_csv(OUTPUTS / "winprob_cells.csv", cells)
    write_csv(OUTPUTS / "winprob_scenarios.csv", scen)
    write_csv(OUTPUTS / "winprob_iterations.csv", sweep)
    write_csv(OUTPUTS / "winprob_monotonicity.csv", mono)
    write_csv(OUTPUTS / "winprob_unit_checks.csv", units)
    dump(model, MODEL_PATH)
    print(f"  wrote {MODEL_PATH.name}")

    failed = scen.loc[~scen["in_expected_range"], "scenario"].tolist()
    if failed:
        print(f"\n  NOTE: outside the prior range -> {failed}; compare the "
              f"empirical column before treating that as a model error")
    assert units["ok"].all(), units[~units["ok"]]


if __name__ == "__main__":
    # Re-enter through the package path. Run directly, this file is __main__, and
    # joblib would pickle WinProbModel as __main__.WinProbModel — which no other
    # process can unpickle.
    from src.models import winprob

    winprob.main()
