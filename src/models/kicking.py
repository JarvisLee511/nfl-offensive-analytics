"""The two kicking components of the fourth-down decision: P(make) on a field
goal, and the distribution of the opponent's field position after a punt.

    python -m src.models.kicking

FIELD GOAL. A logistic regression on a four-knot cubic B-spline basis in kick
distance, with older seasons down-weighted. Linear-in-distance is measurably
wrong (0.34757 against 0.34396 in validation log loss) because the curve is flat
from 20 to 30 yards and then falls about two points a yard past 45. Four knots
was the least wiggly basis that matched the best candidate, and it comes out
monotone without being forced; the prediction path still projects onto a
decreasing curve, because a seven-knot fit turned back upward past 60 yards and a
decision engine handed a curve where a 65-yarder beats a 60-yarder will make
nonsense recommendations. A monotone gradient-boosted challenger scored better on
2023 and worse on 2024, and flattens into a constant past the last observed
distance, so it was rejected on extrapolation grounds.

One candidate beats the shipped model on validation and is still not shipped: a
spline plus a linear season term scores 0.34244. It is excluded because it needs a
season argument, which means the decision engine has to invent one for any year
past the fit window and the term then extrapolates a trend indefinitely. What
that costs is measured rather than waved away — see known_drift in
metrics_field_goal.json.

Weather is left out on purpose. `temp` and `wind` are null for every dome,
closed-roof and open-roof kick in the table and for 6.8% of outdoor kicks — 35%
missing overall, and missing exactly where the roof indicator already tells you
what you need. Wind does carry signal on outdoor kicks (0.35247 to 0.35114 in an
outdoors-only validation), but a decision engine asked "should we kick from
here" will not have a wind reading, so it cannot be a feature.

PUNT. Not a point estimate: a probability mass function over where the opponent
takes over, because the decision engine needs the spread as well as the mean and
because the outcome has a genuine point mass in it (a touchback puts the ball on
the receiving team's 20 wherever the punt was struck). Estimated as a
kernel-weighted empirical distribution, described where it is built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import SplineTransformer

from src.config import DATA, OUTPUTS, TRAIN_END
from src.models import (
    binary_metrics,
    calibration_table,
    time_split,
    write_csv,
    write_json,
)

FG_KNOTS = [22, 35, 45, 55]
FG_MIN, FG_MAX = 15.0, 80.0
LOGIT_C = 1e6

# Seasons are down-weighted by 0.5 every three, because the target is not
# stationary: 51-60 yard attempts went 0.615 in 2015-2019 and 0.700 in 2023-2024
# while everything inside 30 yards sat flat at 0.976. The improvement is real and
# it is concentrated exactly where fourth-down calls are close, so treating a 2015
# kick as equal evidence to a 2022 one is a choice with a known bias. Weighting
# improves validation log loss (0.34460 to 0.34396) and test (0.38162 to 0.38081)
# and halves the calibration gap; the four rolling-origin folds are 0.0001 against
# it, which is noise. Half-life 2 was better still on bias and broke monotonicity.
FG_RECENCY_HALF_LIFE = 3.0

# Kept local to the model rather than imported so the fitted object carries the
# convention its own training data used. src.config now agrees (18, not 17):
# nflverse parses kick_distance out of the official play description, and the gap
# is 18 for 90% of the 10,176 attempts. Using 17 would shift every prediction a
# yard the wrong way.
FG_LOS_TO_KICK = 18

# Where the receiving team ends up when a punt reaches the end zone or is fair
# caught on their own 20 — the one outcome that does not move when the line of
# scrimmage moves, so it has to be modelled as an atom rather than translated.
PUNT_TOUCHBACK_YARDLINE = 80
PUNT_GRID = np.arange(1, 100)

# Bandwidth is chosen per line of scrimmage to reach this much effective weight,
# which is what stops punts from inside the opponent's 40 producing garbage.
PUNT_MIN_WEIGHT = 250.0
PUNT_H0, PUNT_HMAX = 1.0, 15.0

FG_MODEL_PATH = OUTPUTS / "model_field_goal.joblib"
PUNT_MODEL_PATH = OUTPUTS / "model_punt.joblib"


def load_field_goals() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "field_goals.parquet")
    return d.assign(indoor=d["roof"].isin(["dome", "closed", "open"]).astype(float),
                    season_c=_centred_season(d["season"]))


def load_punts() -> pd.DataFrame:
    return pd.read_parquet(DATA / "punts.parquet")


def load_models() -> tuple["FieldGoalModel", "PuntModel"]:
    from joblib import load as _load
    return _load(FG_MODEL_PATH), _load(PUNT_MODEL_PATH)


def _recency_weights(season, half_life: float) -> np.ndarray:
    s = np.asarray(season, dtype=float)
    return 0.5 ** ((s.max() - s) / half_life)


def _quantile_index(cdf: np.ndarray, tail: float) -> int:
    """searchsorted can land one past the end when the cumulative sum finishes a
    float epsilon below 1."""
    return int(min(np.searchsorted(cdf, tail), len(cdf) - 1))


class FieldGoalModel:
    """P(make | kick_distance). Blocked attempts count as misses, which is what
    they are for the team deciding whether to kick."""

    def __init__(self, use_roof: bool = True) -> None:
        # Roof is in. A single validation season says drop it — 0.34454 against
        # 0.34396 on 1,060 kicks — but that is a 0.0006 difference on a sample too
        # small to adjudicate a feature whose coefficient sits 3.8 standard errors
        # from zero (+0.284 ± 0.074, p = 1.3e-4). The 2024 test season and all four
        # rolling-origin folds prefer keeping it, and indoors is worth about seven
        # points of make probability at 50 yards, which is large enough to change a
        # recommendation. Deciding this on the single noisiest piece of evidence
        # would have been the wrong call. See roof_decision in
        # metrics_field_goal.json for all four comparisons.
        self.use_roof = use_roof
        self.cols = ["kick_distance"] + (["indoor"] if use_roof else [])
        self.design = ColumnTransformer(
            [("dist", SplineTransformer(knots=np.array(FG_KNOTS, float).reshape(-1, 1),
                                        degree=3, extrapolation="linear",
                                        include_bias=False), ["kick_distance"])]
            + ([("roof", "passthrough", ["indoor"])] if use_roof else []))
        self.logit = LogisticRegression(max_iter=20000, C=LOGIT_C)
        self._grid = np.arange(FG_MIN, FG_MAX + 0.25, 0.25)
        self._curve: np.ndarray | None = None
        self.fit_monotone: bool | None = None

    def fit(self, train: pd.DataFrame, half_life: float | None = FG_RECENCY_HALF_LIFE
            ) -> "FieldGoalModel":
        X = self.design.fit_transform(train[self.cols])
        w = None if half_life is None else _recency_weights(train["season"], half_life)
        self.half_life = half_life
        self.logit.fit(X, train["made"].to_numpy(), sample_weight=w)
        raw = self._raw(self._grid, indoor=0.0)
        self.fit_monotone = bool(np.all(np.diff(raw) <= 1e-9))
        # Cumulative minimum, not a reshuffle: make probability cannot rise with
        # distance, so any upturn is basis wiggle at the sparse long end.
        self._curve = np.minimum.accumulate(raw)
        self._curve_indoor = (np.minimum.accumulate(self._raw(self._grid, indoor=1.0))
                              if self.use_roof else None)
        self.fit_seasons = (int(train["season"].min()), int(train["season"].max()))
        return self

    def _raw(self, distance, indoor) -> np.ndarray:
        frame = pd.DataFrame({"kick_distance": np.asarray(distance, float)})
        if self.use_roof:
            frame["indoor"] = float(indoor)
        return self.logit.predict_proba(self.design.transform(frame[self.cols]))[:, 1]

    def predict(self, kick_distance, indoor=0) -> np.ndarray:
        """Scalars or arrays in, probability array out. Distances are clipped to
        [15, 80] so a caller asking about an 85-yard attempt gets the edge of the
        curve rather than an extrapolated fantasy."""
        d = np.clip(np.atleast_1d(np.asarray(kick_distance, float)), FG_MIN, FG_MAX)
        out = np.interp(d, self._grid, self._curve)
        if self.use_roof:
            ind = np.broadcast_to(np.atleast_1d(np.asarray(indoor, float)), d.shape) == 1
            out = np.where(ind, np.interp(d, self._grid, self._curve_indoor), out)
        return out

    def predict_from_yardline(self, yardline_100, indoor=0) -> np.ndarray:
        """Convenience for the decision engine, which works in yardline_100."""
        return self.predict(np.asarray(yardline_100, float) + FG_LOS_TO_KICK, indoor)

    def predict_frame(self, d: pd.DataFrame) -> np.ndarray:
        return self.predict(d["kick_distance"],
                            d["indoor"] if self.use_roof else 0)


class PuntModel:
    """The distribution of the opponent's resulting yardline_100 given the
    punting team's yardline_100.

    Three deliberate choices:

    1. Non-touchback outcomes are pooled across neighbouring lines of scrimmage
       in *net* yards, then translated. A punter controls how far the ball
       travels, not where it lands, so moving the line of scrimmage a yard moves
       the landing spot a yard; pooling raw landing spots across different lines
       of scrimmage would blur a moving target.

    2. The receiving team's own 20 is a separate atom, not part of the net
       distribution. A touchback pins the ball there regardless of where the
       punt was struck, so translating it in net yards smears one real spike
       across ten yardlines. Around midfield 15% of punts end on the 20 while
       only 4% net exactly the distance that would put them there.

    3. Bandwidth adapts. It starts at one yard and widens until the kernel
       carries PUNT_MIN_WEIGHT of effective weight, so the dense middle of the
       field is fitted locally while punts from inside the opponent's 40 — 635 of
       21,565, and only 23 from inside the 35 — borrow from their neighbours
       instead of returning a distribution built from three punts. Anything that
       translates past the goal line is physically impossible and is reassigned
       to the atom, which is what makes the short-field extrapolation come out as
       "mostly a touchback" rather than as nonsense: delete every training punt
       from inside the opponent's 45 and the model still predicts the deleted ones
       to 5.6 yards of mean absolute error against 5.4 with them in.

    Both choices and the bandwidth target are scored against the alternatives in
    model_selection_punt.csv rather than argued for here.

    Blocked punts (76 attempts, 0.35%) are kept. They are a real consequence of
    choosing to punt: they hand the opponent the ball 13 yards *behind* the line
    of scrimmage on average, roughly 57 yards worse than a punt that gets away,
    so dropping them would quietly make punting look safer than it is. There is
    an asymmetry in the source table, which comes from the build's filter and not
    from this model: blocks recovered by the kicking team are excluded because the
    next play is the same team's, which makes the surviving blocks look worse than
    the average block, while most punt-return touchdowns are excluded for the same
    structural reason, which clips the bad tail. Both are under half a percent and
    they push opposite ways.
    """

    def __init__(self, min_weight: float = PUNT_MIN_WEIGHT, use_atom: bool = True,
                 translate_net: bool = True) -> None:
        # use_atom and translate_net exist so the two design choices above can be
        # switched off and scored; the defaults are the shipped model.
        self.min_weight = min_weight
        self.use_atom = use_atom
        self.translate_net = translate_net
        self.table: dict[int, np.ndarray] = {}
        self.meta: dict[int, dict] = {}

    def fit(self, train: pd.DataFrame) -> "PuntModel":
        los = train["yardline_100"].to_numpy(float)
        opp = train["opp_yardline_100"].to_numpy(float)
        net = train["net_yards"].to_numpy(float)
        is_atom = opp == PUNT_TOUCHBACK_YARDLINE
        self.support = (float(los.min()), float(los.max()))
        for line in PUNT_GRID:
            h = PUNT_H0
            while True:
                w = np.exp(-0.5 * ((los - line) / h) ** 2)
                if w.sum() >= self.min_weight or h >= PUNT_HMAX:
                    break
                h *= 1.25
            p_atom = w[is_atom].sum() / w.sum() if self.use_atom else 0.0
            spread = ~is_atom if self.use_atom else np.ones(len(w), bool)
            keep = (w > 1e-4) & spread
            wt = w[keep]
            landing = ((100.0 - line) + net[keep] if self.translate_net else opp[keep])
            over = landing > 99.0
            dens = np.zeros(len(PUNT_GRID))
            np.add.at(dens, (np.clip(landing[~over], 1.0, 99.0) - 1).astype(int), wt[~over])
            total = dens.sum() + wt[over].sum()
            dens = dens / total * (1.0 - p_atom)
            dens[PUNT_TOUCHBACK_YARDLINE - 1] += p_atom + wt[over].sum() / total * (1.0 - p_atom)
            self.table[int(line)] = dens / dens.sum()
            self.meta[int(line)] = {"n_effective": float(w.sum()), "bandwidth": float(h),
                                    "p_atom_empirical": float(p_atom)}
        self.fit_seasons = (int(train["season"].min()), int(train["season"].max()))
        return self

    def _line(self, yardline_100) -> int:
        return int(np.clip(round(float(yardline_100)), PUNT_GRID[0], PUNT_GRID[-1]))

    def pmf(self, yardline_100) -> np.ndarray:
        """Probability of each opponent yardline_100 from 1 to 99."""
        return self.table[self._line(yardline_100)]

    def predict(self, yardline_100) -> dict:
        """Mean, spread, quantiles and the diagnostics the caller needs to know
        whether to trust the answer."""
        line = self._line(yardline_100)
        p = self.table[line]
        mean = float((PUNT_GRID * p).sum())
        cdf = np.cumsum(p)
        q = {f"q{int(t * 100):02d}": int(PUNT_GRID[_quantile_index(cdf, t)])
             for t in (0.05, 0.25, 0.50, 0.75, 0.95)}
        return {
            "yardline_100": line,
            "mean_opp_yardline_100": round(mean, 2),
            "sd": round(float(np.sqrt(((PUNT_GRID - mean) ** 2 * p).sum())), 2),
            "mean_net_yards": round(mean - (100 - line), 2),
            "p_opp_starts_on_20": round(float(p[PUNT_TOUCHBACK_YARDLINE - 1]), 4),
            "p_inside_opp_10": round(float(p[89:].sum()), 4),
            "p_opp_past_own_40": round(float(p[:60].sum()), 4),
            **q,
            "n_effective": round(self.meta[line]["n_effective"], 1),
            "bandwidth": round(self.meta[line]["bandwidth"], 2),
            # outside this range no punt in the training data was ever attempted,
            # so the answer is the translation model extrapolating, not data
            "extrapolated": not (self.support[0] <= line <= self.support[1]),
        }

    def mean_opp_yardline(self, yardline_100) -> np.ndarray:
        """Vectorised mean, for scoring and for the decision engine's inner loop."""
        lines = np.atleast_1d(yardline_100)
        return np.array([(PUNT_GRID * self.table[self._line(l)]).sum() for l in lines])


def _fg_rolling_origin(d: pd.DataFrame, fit_predict, ends=(2018, 2019, 2020, 2021)) -> dict:
    out = {}
    for end in ends:
        tr, va = d[d["season"] <= end], d[d["season"] == end + 1]
        out[end + 1] = float(log_loss(va["made"], fit_predict(tr, va), labels=[0, 1]))
    return out


def _fg_bake_off(d: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    train = d[d["season"] <= TRAIN_END]
    grid = np.arange(FG_MIN, FG_MAX + 0.25, 0.25)

    def logit(cols, knots=None, half_life=None):
        def run(tr, ev):
            tfs = ([("dist", SplineTransformer(knots=np.array(knots, float).reshape(-1, 1),
                                               degree=3, extrapolation="linear",
                                               include_bias=False), ["kick_distance"])]
                   if knots else [])
            extra = [c for c in cols if c != "kick_distance" or knots is None]
            ct = ColumnTransformer(tfs + ([("p", "passthrough", extra)] if extra else []))
            w = None if half_life is None else _recency_weights(tr["season"], half_life)
            m = LogisticRegression(max_iter=20000, C=LOGIT_C).fit(
                ct.fit_transform(tr[cols]), tr["made"], sample_weight=w)
            return m.predict_proba(ct.transform(ev[cols]))[:, 1]
        return run

    def gbm(tr, ev):
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8, max_iter=200,
                                           min_samples_leaf=100, l2_regularization=1.0,
                                           monotonic_cst=[-1], random_state=0)
        m.fit(tr[["kick_distance"]], tr["made"])
        return m.predict_proba(ev[["kick_distance"]])[:, 1]

    def season_trend(tr, ev):
        """Ablation. Kicking has improved, and this is the version that knows it —
        it is not shipped because it needs a season argument the decision engine
        would have to invent for anything past the last fitted year."""
        cols = ["kick_distance", "season_c"]
        ct = ColumnTransformer([("dist", SplineTransformer(
            knots=np.array(FG_KNOTS, float).reshape(-1, 1), degree=3,
            extrapolation="linear", include_bias=False), ["kick_distance"]),
            ("p", "passthrough", ["season_c"])])
        m = LogisticRegression(max_iter=20000, C=LOGIT_C).fit(ct.fit_transform(tr[cols]), tr["made"])
        return m.predict_proba(ct.transform(ev[cols]))[:, 1]

    hl = FG_RECENCY_HALF_LIFE
    cands = [
        ("base rate (no features)", lambda tr, ev: np.full(len(ev), tr["made"].mean())),
        ("logit, linear in distance", logit(["kick_distance"])),
        ("spline logit, 4 knots, unweighted", logit(["kick_distance"], FG_KNOTS)),
        ("spline logit, 5 knots, unweighted", logit(["kick_distance"], [20, 32, 40, 48, 56])),
        ("spline logit, 7 knots, unweighted", logit(["kick_distance"], [20, 30, 37, 43, 48, 53, 60])),
        ("spline logit, 4 knots, half-life 6", logit(["kick_distance"], FG_KNOTS, 6.0)),
        (f"spline logit, 4 knots, half-life {hl:g}  [CHOSEN]",
         logit(["kick_distance"], FG_KNOTS, hl)),
        ("spline logit, 4 knots, half-life 2", logit(["kick_distance"], FG_KNOTS, 2.0)),
        (f"spline logit 4 knots + indoor, half-life {hl:g}",
         logit(["kick_distance", "indoor"], FG_KNOTS, hl)),
        ("monotone gradient boosting", gbm),
        ("spline logit + season trend (ablation)", season_trend),
    ]
    rows = []
    for name, fn in cands:
        roll = _fg_rolling_origin(d, fn)
        p = fn(train, val)
        curve = fn(train, pd.DataFrame({"kick_distance": grid, "indoor": 0.0,
                                        "season_c": _centred_season(TRAIN_END)}))
        rows.append({"candidate": name,
                     "val_2023_log_loss": round(float(log_loss(val["made"], p, labels=[0, 1])), 5),
                     "val_2023_calibration_gap_pp": round(float((val["made"].mean() - p.mean()) * 100), 2),
                     "rolling_origin_mean_log_loss": round(float(np.mean(list(roll.values()))), 5),
                     **{f"roll_{s}": round(v, 5) for s, v in roll.items()},
                     "monotone": bool(np.all(np.diff(curve) <= 1e-9)),
                     "p_at_68_yards": round(float(np.interp(68, grid, curve)), 4)})
    return pd.DataFrame(rows)


def _fg_drift(fg: pd.DataFrame) -> pd.DataFrame:
    """Observed make rate by distance band and era. The field-goal model's main
    weakness is that it is fitted on a decade in which long-range kicking got
    materially better, so this is the table that says how much and where."""
    d = fg.copy()
    d["band"] = pd.cut(d["kick_distance"], [17, 30, 40, 50, 60, 80],
                       labels=["18-30", "31-40", "41-50", "51-60", "61+"])
    d["era"] = pd.cut(d["season"], [2014, 2019, 2022, 2024],
                      labels=["2015-2019", "2020-2022 (train tail)", "2023-2024 (held out)"])
    g = (d.groupby(["band", "era"], observed=True)
         .agg(n=("made", "size"), observed=("made", "mean")).reset_index())
    g["observed"] = g["observed"].round(4)
    return g


def _fg_season_trend(train: pd.DataFrame) -> dict:
    """How fast the distance-adjusted make rate is moving, in log-odds per season.
    Fitted with statsmodels for the standard error, and because lbfgs quietly
    fails to converge on an uncentred season column and returns roughly zero."""
    import statsmodels.api as sm

    basis = SplineTransformer(knots=np.array(FG_KNOTS, float).reshape(-1, 1), degree=3,
                              extrapolation="linear", include_bias=False)
    X = np.column_stack([basis.fit_transform(train[["kick_distance"]]),
                         _centred_season(train["season"])])
    res = sm.Logit(train["made"].to_numpy(), sm.add_constant(X)).fit(disp=0, maxiter=500)
    return {"logit_per_season": round(float(res.params[-1]), 4),
            "std_error": round(float(res.bse[-1]), 4),
            "p_value": float(f"{res.pvalues[-1]:.4g}")}


def _centred_season(season) -> np.ndarray:
    s = np.asarray(season, dtype=float)
    return s - 2018.0


def _fg_indoor_inference(train: pd.DataFrame) -> dict:
    import statsmodels.api as sm

    ct = ColumnTransformer([("dist", SplineTransformer(
        knots=np.array(FG_KNOTS, float).reshape(-1, 1), degree=3, extrapolation="linear",
        include_bias=False), ["kick_distance"]), ("p", "passthrough", ["indoor"])])
    X = np.asarray(ct.fit_transform(train[["kick_distance", "indoor"]]))
    res = sm.Logit(train["made"].to_numpy(), sm.add_constant(X)).fit(disp=0, maxiter=300)
    lo, hi = res.conf_int()[-1]
    return {"logit_coef": round(float(res.params[-1]), 4),
            "std_error": round(float(res.bse[-1]), 4),
            "p_value": float(f"{res.pvalues[-1]:.4g}"),
            "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _fg_distance_table(model: FieldGoalModel, ev: pd.DataFrame, label: str) -> pd.DataFrame:
    ev = ev.copy()
    ev["pred"] = model.predict_frame(ev)
    ev["bin"] = pd.cut(ev["kick_distance"], [17, 25, 30, 35, 40, 45, 50, 55, 60, 80])
    g = (ev.groupby("bin", observed=True)
         .agg(n=("made", "size"), observed=("made", "mean"), mean_pred=("pred", "mean"))
         .reset_index())
    g["diff_pp"] = ((g["observed"] - g["mean_pred"]) * 100).round(2)
    g["bin"] = g["bin"].astype(str)
    return g.round(4).assign(split=label)


def _punt_scores(model: PuntModel, ev: pd.DataFrame) -> dict:
    """A distributional forecast needs a proper score, so CRPS carries the
    headline; MAE and RMSE grade the mean and the interval coverage grades the
    spread, which is the half of the answer the decision engine actually uses to
    price risk."""
    pm = np.array([model.pmf(l) for l in ev["yardline_100"]])
    y = ev["opp_yardline_100"].to_numpy(float)
    mean = (pm * PUNT_GRID).sum(1)
    sd = np.sqrt((pm * (PUNT_GRID - mean[:, None]) ** 2).sum(1))
    cdf = np.cumsum(pm, 1)
    crps = ((cdf - (PUNT_GRID[None, :] >= y[:, None]).astype(float)) ** 2).sum(1).mean()
    out = {"n": int(len(y)),
           "MAE_yards": round(float(np.abs(y - mean).mean()), 3),
           "RMSE_yards": round(float(np.sqrt(((y - mean) ** 2).mean())), 3),
           "CRPS": round(float(crps), 4),
           "mean_bias_yards": round(float((y - mean).mean()), 3),
           "predicted_sd": round(float(sd.mean()), 3),
           "residual_sd": round(float((y - mean).std()), 3),
           "sd_ratio_resid_over_pred": round(float((y - mean).std() / sd.mean()), 3)}
    for lvl in (0.50, 0.80, 0.90):
        lo = np.array([PUNT_GRID[_quantile_index(c, (1 - lvl) / 2)] for c in cdf])
        hi = np.array([PUNT_GRID[_quantile_index(c, 1 - (1 - lvl) / 2)] for c in cdf])
        out[f"coverage_{int(lvl * 100)}"] = round(float(np.mean((y >= lo) & (y <= hi))), 3)
    return out


def _punt_sparse_bin_check(train: pd.DataFrame) -> dict:
    """Does the sparse-bin machinery actually work? Refit with everything inside
    the opponent's 45 deleted, then predict the punts that were deleted. That is a
    harder problem than the shipped model faces — it has some short-field data —
    so it bounds how wrong the extrapolation can be where the data thins out."""
    held = train[train["yardline_100"].between(35, 44)]
    blind = PuntModel().fit(train[train["yardline_100"] >= 45])
    full = PuntModel().fit(train)
    return {"held_out_punts": int(len(held)),
            "trained_with_short_field": _punt_scores(full, held),
            "trained_without_short_field": _punt_scores(blind, held)}


def _punt_calibration(model: PuntModel, ev: pd.DataFrame, label: str) -> pd.DataFrame:
    """Predicted against observed by line of scrimmage. The probability-bucket
    idea does not transfer to a continuous target, so the equivalent question is
    whether the conditional mean and spread are right in every zone."""
    ev = ev.copy()
    ev["pred_mean"] = model.mean_opp_yardline(ev["yardline_100"].to_numpy())
    ev["pred_sd"] = [model.predict(l)["sd"] for l in ev["yardline_100"]]
    ev["bin"] = pd.cut(ev["yardline_100"], [27, 40, 50, 60, 70, 80, 90, 100])
    g = (ev.groupby("bin", observed=True)
         .agg(n=("opp_yardline_100", "size"),
              observed_mean=("opp_yardline_100", "mean"),
              predicted_mean=("pred_mean", "mean"),
              observed_sd=("opp_yardline_100", "std"),
              predicted_sd=("pred_sd", "mean")).reset_index())
    g["mean_diff_yards"] = (g["observed_mean"] - g["predicted_mean"]).round(2)
    g["bin"] = g["bin"].astype(str)
    return g.round(2).assign(split=label)


def _punt_distribution_table(model: PuntModel) -> pd.DataFrame:
    return pd.DataFrame([model.predict(l) for l in PUNT_GRID])


def _fg_curve(model: FieldGoalModel) -> pd.DataFrame:
    d = np.arange(18, 71, 1.0)
    return pd.DataFrame({"kick_distance": d.astype(int),
                         "yardline_100": (d - FG_LOS_TO_KICK).astype(int),
                         "p_make": np.round(model.predict(d), 4)})


def main() -> None:
    fg = load_field_goals()
    fg_train, fg_val, fg_test = time_split(fg)
    print(f"field goals: train {len(fg_train):,} ({fg_train.season.min()}-{fg_train.season.max()})"
          f"  val {len(fg_val):,}  test {len(fg_test):,}")
    print(f"  temp/wind missing: {fg.temp.isna().mean():.1%} overall, "
          f"{fg.loc[fg.roof != 'outdoors', 'temp'].isna().mean():.0%} of non-outdoor kicks")

    selection = _fg_bake_off(fg, fg_val)
    print("\nfield-goal model selection:")
    print(selection.to_string(index=False))

    fgm = FieldGoalModel().fit(fg_train)
    p_val, p_test = fgm.predict_frame(fg_val), fgm.predict_frame(fg_test)
    edges = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 1.0])
    cal_val = calibration_table(fg_val["made"], p_val, edges)
    fg_metrics = {
        "chosen_form": ("logistic regression on a 4-knot cubic B-spline basis in kick "
                        f"distance, seasons down-weighted with a {FG_RECENCY_HALF_LIFE:g}-season "
                        "half-life"),
        "features": ["kick_distance"],
        "fit_seasons": list(fgm.fit_seasons),
        "recency_half_life_seasons": FG_RECENCY_HALF_LIFE,
        "raw_fit_already_monotone": fgm.fit_monotone,
        "validation": binary_metrics(fg_val["made"], p_val),
        "test": binary_metrics(fg_test["made"], p_test),
        "train": binary_metrics(fg_train["made"], fgm.predict_frame(fg_train)),
        "roof_decision": {
            # Read off the fitted object rather than hardcoded, so this record can
            # never disagree with the model that actually shipped.
            "kept": bool(fgm.use_roof),
            "rule": ("kept on the weight of the evidence, not on the validation season "
                     "alone: validation prefers dropping it by 0.0006 on 1,060 kicks, "
                     "while the test season, all four rolling-origin folds and a "
                     "coefficient 3.8 standard errors from zero prefer keeping it"),
            "val_2023_without_roof": float(selection.loc[
                selection.candidate.str.contains("CHOSEN"), "val_2023_log_loss"].iloc[0]),
            "val_2023_with_roof": float(selection.loc[
                selection.candidate.str.contains("indoor"), "val_2023_log_loss"].iloc[0]),
            "rolling_origin_without_roof": float(selection.loc[
                selection.candidate.str.contains("CHOSEN"), "rolling_origin_mean_log_loss"].iloc[0]),
            "rolling_origin_with_roof": float(selection.loc[
                selection.candidate.str.contains("indoor"), "rolling_origin_mean_log_loss"].iloc[0]),
            "indoor_coefficient": _fg_indoor_inference(fg_train),
            "note": ("indoors is worth about seven points of make probability at 50 "
                     "yards, which is large enough to change a recommendation; "
                     "FieldGoalModel(use_roof=False) reverts it"),
        },
        "weather_excluded": {
            "temp_wind_missing_overall": round(float(fg.temp.isna().mean()), 4),
            "temp_wind_missing_non_outdoor": round(
                float(fg.loc[fg.roof != "outdoors", "temp"].isna().mean()), 4),
        },
        "known_drift": {
            "note": ("kicking improved over the fit window and the improvement is almost "
                     "entirely at 50+ yards, so a model fitted through 2022 under-rates "
                     "long attempts in 2023-2024; the decision engine will therefore "
                     "under-recommend the 50-yard-plus field goal"),
            "distance_adjusted_season_trend": _fg_season_trend(fg_train),
            "held_out_gap_pp": {"validation_2023": round(float((fg_val["made"].mean()
                                                                - p_val.mean()) * 100), 2),
                                "test_2024": round(float((fg_test["made"].mean()
                                                          - p_test.mean()) * 100), 2)},
            "fix": ("refit through the most recent season (FieldGoalModel().fit(all_seasons)) "
                    "once the graded seasons no longer need to be held out"),
        },
        "sanity": {f"p_make_{int(x)}yd": round(float(fgm.predict(x)[0]), 4)
                   for x in (25, 33, 40, 45, 50, 55, 60)},
    }
    by_distance = pd.concat([_fg_distance_table(fgm, fg_train, "train_2015_2022"),
                             _fg_distance_table(fgm, fg_val, "validation_2023"),
                             _fg_distance_table(fgm, fg_test, "test_2024")], ignore_index=True)
    drift = _fg_drift(fg)
    print("\nvalidation calibration (2023):")
    print(cal_val.to_string(index=False))
    print("\nby distance (train rows show the fit is right and the held-out gap is drift):")
    print(by_distance.to_string(index=False))
    print("\nobserved make rate by band and era:")
    print(drift.pivot(index="band", columns="era", values="observed").to_string())
    print(f"\nsanity: {fg_metrics['sanity']}")
    print(f"  mean predicted vs observed, val {p_val.mean():.4f}/{fg_val.made.mean():.4f}, "
          f"test {p_test.mean():.4f}/{fg_test.made.mean():.4f}")

    write_json(OUTPUTS / "metrics_field_goal.json", fg_metrics)
    write_csv(OUTPUTS / "calibration_field_goal.csv",
              pd.concat([cal_val.assign(split="validation_2023"),
                         calibration_table(fg_test["made"], p_test, edges).assign(split="test_2024")],
                        ignore_index=True))
    write_csv(OUTPUTS / "model_selection_field_goal.csv", selection)
    write_csv(OUTPUTS / "field_goal_by_distance.csv", by_distance)
    write_csv(OUTPUTS / "field_goal_drift.csv", drift)
    write_csv(OUTPUTS / "field_goal_curve.csv", _fg_curve(fgm))
    dump(fgm, FG_MODEL_PATH)
    print(f"  wrote {FG_MODEL_PATH.name}")

    punts = load_punts()
    p_train, p_val_d, p_test_d = time_split(punts)
    print(f"\npunts: train {len(p_train):,}  val {len(p_val_d):,}  test {len(p_test_d):,}  "
          f"blocked in train {int(p_train.blocked.sum())}")
    pm = PuntModel().fit(p_train)

    variants = [(f"min_weight {mw:g}, atom, net translation"
                 + ("  [CHOSEN]" if mw == PUNT_MIN_WEIGHT else ""), PuntModel(mw))
                for mw in (150.0, 250.0, 600.0, 1200.0)]
    variants += [("no atom (touchback translated in net yards)",
                  PuntModel(PUNT_MIN_WEIGHT, use_atom=False)),
                 ("no translation (pool landing spots directly)",
                  PuntModel(PUNT_MIN_WEIGHT, translate_net=False)),
                 ("neither", PuntModel(PUNT_MIN_WEIGHT, use_atom=False, translate_net=False))]
    # The three summary columns matter more than the aggregate scores, which are
    # all within 0.003 of each other: 97% of punts come from the dense stretch of
    # the field where every variant agrees, so the choice has to be made on
    # whether the sparse end and the point mass come out right.
    sensitivity = pd.DataFrame([{"variant": name,
                                 **_punt_scores(m.fit(p_train), p_val_d),
                                 "p_on_20_from_the_50": round(float(
                                     m.pmf(50)[PUNT_TOUCHBACK_YARDLINE - 1]), 4),
                                 "mean_from_opp_35": round(float(
                                     m.mean_opp_yardline(35)[0]), 1),
                                 "mean_from_opp_20": round(float(
                                     m.mean_opp_yardline(20)[0]), 1)}
                                for name, m in variants])
    obs50 = float((p_train.loc[p_train.yardline_100.between(48, 52),
                               "opp_yardline_100"] == 80).mean())
    obs35 = float(p_train.loc[p_train.yardline_100.between(33, 37), "opp_yardline_100"].mean())
    print(f"\ndesign and bandwidth choices (validation 2023). Observed: P(on own 20) from "
          f"the 50 is {obs50:.4f}, mean from the opponent's 35 is {obs35:.1f}. No training "
          f"punt came from inside the opponent's {int(pm.support[0])}, so mean_from_opp_20 is "
          "pure extrapolation and should read close to 80 (a touchback).")
    print(sensitivity.to_string(index=False))

    punt_metrics = {
        "chosen_form": ("kernel-weighted empirical distribution of net yards with an atom "
                        "on the receiving team's 20, adaptive bandwidth"),
        "fit_seasons": list(pm.fit_seasons),
        "observed_yardline_support": list(pm.support),
        "min_effective_weight": pm.min_weight,
        "blocked_punts_kept": True,
        "blocked_in_train": int(p_train.blocked.sum()),
        "validation": _punt_scores(pm, p_val_d),
        "test": _punt_scores(pm, p_test_d),
        "train": _punt_scores(pm, p_train),
        "sparse_bin_check": _punt_sparse_bin_check(p_train),
        "sanity": {f"from_own_{100 - l}": pm.predict(l) for l in (80, 70, 60, 50, 40)},
    }
    print("\npunt scores, validation:", punt_metrics["validation"])
    print("punt scores, test:      ", punt_metrics["test"])
    cal_p = pd.concat([_punt_calibration(pm, p_val_d, "validation_2023"),
                       _punt_calibration(pm, p_test_d, "test_2024")], ignore_index=True)
    print("\npunt calibration by line of scrimmage:")
    print(cal_p.to_string(index=False))
    dist = _punt_distribution_table(pm)
    print("\npunt distribution, selected lines of scrimmage:")
    print(dist[dist.yardline_100.isin([20, 30, 35, 40, 50, 60, 70, 80, 90, 99])]
          [["yardline_100", "mean_opp_yardline_100", "sd", "mean_net_yards",
            "p_opp_starts_on_20", "q05", "q50", "q95", "n_effective", "bandwidth",
            "extrapolated"]].to_string(index=False))

    write_json(OUTPUTS / "metrics_punt.json", punt_metrics)
    write_csv(OUTPUTS / "calibration_punt.csv", cal_p)
    write_csv(OUTPUTS / "punt_distribution.csv", dist)
    write_csv(OUTPUTS / "model_selection_punt.csv", sensitivity)
    write_csv(OUTPUTS / "punt_pmf.csv",
              pd.DataFrame(np.round([pm.pmf(l) for l in PUNT_GRID], 6),
                           index=pd.Index(PUNT_GRID, name="yardline_100"),
                           columns=[f"opp_{y}" for y in PUNT_GRID]).reset_index())
    dump(pm, PUNT_MODEL_PATH)
    print(f"  wrote {PUNT_MODEL_PATH.name}")


if __name__ == "__main__":
    # Re-enter through the package path so the pickled models resolve to
    # src.models.kicking.* and not __main__.*.
    from src.models import kicking

    kicking.main()
