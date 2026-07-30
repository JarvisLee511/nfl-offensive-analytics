"""P(convert) on third and fourth down, from distance-to-gain and field position.

    python -m src.models.conversion

Model form is a logistic regression on cubic B-spline bases of ydstogo and
yardline_100. A linear logit in yards-to-go is wrong — the curve falls ~11
points between 4th-and-1 and 4th-and-2 and only ~4 points between 4th-and-7 and
4th-and-8 — and splines buy that shape for ~20 parameters on 58k training plays,
where a train loss of 0.6175 against a validation loss of 0.6104 says there is
no overfitting left to worry about. A gradient-boosted challenger was fitted and
lost: 0.61850 against 0.61841 averaged over four rolling-origin folds, and it
extrapolates as a flat step past the edge of the data, which the decision engine
would read as "4th-and-28 is as good as 4th-and-20". The spline logit also
answers the third-versus-fourth-down question with a single coefficient and a
standard error, which a tree ensemble cannot.

`down` is a feature, not a filter. Fourth-down attempts are coach-selected, so a
model fitted on them alone would learn "conversion rate given a coach liked the
look"; third-and-X is far less selected, and carrying `down` lets the fit report
the gap between them once field position is held fixed.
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

# Knots are placed where the data is, not on a uniform grid: two thirds of
# fourth-down attempts are 1-3 yards to go, so the short end needs the
# resolution and the 15-30 tail can be nearly linear.
YTG_KNOTS = [1, 2, 3, 4, 6, 9, 15, 25]
YARDLINE_KNOTS = [1, 5, 12, 25, 45, 65, 85, 99]

# Effectively unpenalised. With 20 features on 58k rows the penalty only costs
# accuracy, and it keeps the reported `down4` coefficient identical to the one
# the shipped model actually uses.
LOGIT_C = 1e6

FEATURES = ["ydstogo", "yardline_100", "down4", "goal_to_go"]
MODEL_PATH = OUTPUTS / "model_conversion.joblib"


def load() -> pd.DataFrame:
    d = pd.read_parquet(DATA / "conversion_plays.parquet")
    return d.assign(**_derive(d["ydstogo"], d["yardline_100"], d["down"]))


def load_model() -> "ConversionModel":
    from joblib import load as _load
    return _load(MODEL_PATH)


def _derive(ydstogo, yardline_100, down) -> dict:
    """Everything the design matrix needs, from the three arguments the decision
    engine will have. goal_to_go is derived rather than passed: inside the
    10-yard line a conversion requires a touchdown, which is measurably harder
    than gaining the same yardage in the open field (-0.14 in the logit)."""
    ytg = np.asarray(ydstogo, dtype=float)
    yl = np.asarray(yardline_100, dtype=float)
    return {
        "ydstogo": ytg,
        "yardline_100": yl,
        "down4": (np.asarray(down, dtype=float) == 4).astype(float),
        "goal_to_go": (ytg >= yl).astype(float),
    }


def _design() -> ColumnTransformer:
    def spline(knots):
        return SplineTransformer(knots=np.array(knots, dtype=float).reshape(-1, 1),
                                 degree=3, extrapolation="linear", include_bias=False)

    return ColumnTransformer([
        ("ytg", spline(YTG_KNOTS), ["ydstogo"]),
        ("yardline", spline(YARDLINE_KNOTS), ["yardline_100"]),
        ("flags", "passthrough", ["down4", "goal_to_go"]),
    ])


class ConversionModel:
    """P(convert | ydstogo, yardline_100, down)."""

    def __init__(self) -> None:
        self.design = _design()
        self.logit = LogisticRegression(max_iter=20000, C=LOGIT_C)
        self.fit_seasons: tuple[int, int] | None = None

    def fit(self, train: pd.DataFrame) -> "ConversionModel":
        X = self.design.fit_transform(train[FEATURES])
        self.logit.fit(X, train["converted"].to_numpy())
        self.fit_seasons = (int(train["season"].min()), int(train["season"].max()))
        return self

    def predict(self, ydstogo, yardline_100, down) -> np.ndarray:
        """Scalars or arrays in, probability array out. `down` may be 3 or 4."""
        f = _derive(ydstogo, yardline_100, down)
        n = max(len(np.atleast_1d(v)) for v in f.values())
        frame = pd.DataFrame({k: np.broadcast_to(np.atleast_1d(v), n).astype(float)
                              for k, v in f.items()})
        return self.logit.predict_proba(self.design.transform(frame[FEATURES]))[:, 1]

    def predict_frame(self, d: pd.DataFrame) -> np.ndarray:
        return self.predict(d["ydstogo"], d["yardline_100"], d["down"])

    @property
    def down4_logit(self) -> float:
        """Fourth-versus-third-down effect in log-odds, field position held fixed."""
        i = list(self.design.get_feature_names_out()).index("flags__down4")
        return float(self.logit.coef_[0][i])


def _rolling_origin(d: pd.DataFrame, fit_predict, ends=(2018, 2019, 2020, 2021)) -> dict:
    """Log loss on each of 2019-2022 from a model that has only seen earlier
    seasons. Used for model choice instead of the 2023 validation season alone:
    one season of 7.9k plays cannot separate candidates that sit 0.0003 apart,
    and this keeps 2023/2024 untouched."""
    out = {}
    for end in ends:
        tr, va = d[d["season"] <= end], d[d["season"] == end + 1]
        out[end + 1] = float(log_loss(va["converted"], fit_predict(tr, va), labels=[0, 1]))
    return out


def _bake_off(d: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """The candidates that were actually considered, so the choice is auditable."""
    y_val = val["converted"].to_numpy()

    def linear(tr, ev):
        cols = ["ydstogo", "yardline_100", "down4"]
        m = LogisticRegression(max_iter=20000, C=LOGIT_C).fit(tr[cols], tr["converted"])
        return m.predict_proba(ev[cols])[:, 1]

    def spline_plain(tr, ev, extra=("down4",)):
        ct = ColumnTransformer([
            ("ytg", SplineTransformer(knots=np.array(YTG_KNOTS, float).reshape(-1, 1),
                                      degree=3, extrapolation="linear",
                                      include_bias=False), ["ydstogo"]),
            ("yardline", SplineTransformer(knots=np.array(YARDLINE_KNOTS, float).reshape(-1, 1),
                                           degree=3, extrapolation="linear",
                                           include_bias=False), ["yardline_100"]),
            ("flags", "passthrough", list(extra))])
        cols = ["ydstogo", "yardline_100", *extra]
        m = LogisticRegression(max_iter=20000, C=LOGIT_C).fit(ct.fit_transform(tr[cols]),
                                                              tr["converted"])
        return m.predict_proba(ct.transform(ev[cols]))[:, 1]

    def spline_full(tr, ev):
        return spline_plain(tr, ev, ("down4", "goal_to_go"))

    def spline_interaction(tr, ev):
        """Does the fourth-down penalty change with distance, or is it a level
        shift? Fitted as down4 x the whole ydstogo basis."""
        ct = _design()
        Xtr, Xev = ct.fit_transform(tr[FEATURES]), ct.transform(ev[FEATURES])
        k = ct.named_transformers_["ytg"].n_features_out_
        aug = lambda X, dn: np.hstack([X, X[:, :k] * np.asarray(dn).reshape(-1, 1)])
        m = LogisticRegression(max_iter=20000, C=LOGIT_C).fit(
            aug(Xtr, tr["down4"]), tr["converted"])
        return m.predict_proba(aug(Xev, ev["down4"]))[:, 1]

    def gbm(tr, ev):
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8,
                                           max_iter=300, min_samples_leaf=200,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[FEATURES], tr["converted"])
        return m.predict_proba(ev[FEATURES])[:, 1]

    def with_game_state(tr, ev):
        """Ablation only — the decision engine's interface is fixed at three
        arguments, so this is here to show what leaving score and clock out costs."""
        cols = FEATURES + ["score_differential", "game_seconds_remaining"]
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_leaf_nodes=8,
                                           max_iter=300, min_samples_leaf=200,
                                           l2_regularization=1.0, random_state=0)
        m.fit(tr[cols], tr["converted"])
        return m.predict_proba(ev[cols])[:, 1]

    train = d[d["season"] <= TRAIN_END]
    rows = []
    for name, fn in [("base rate (no features)", lambda tr, ev: np.full(len(ev), tr["converted"].mean())),
                     ("logit, linear in ydstogo", linear),
                     ("spline logit + down", spline_plain),
                     ("spline logit + down + goal_to_go  [CHOSEN]", spline_full),
                     ("spline logit + down x ydstogo basis", spline_interaction),
                     ("gradient boosting", gbm),
                     ("gradient boosting + score/clock (ablation)", with_game_state)]:
        roll = _rolling_origin(d, fn)
        rows.append({"candidate": name,
                     "val_2023_log_loss": round(float(log_loss(y_val, fn(train, val),
                                                               labels=[0, 1])), 5),
                     "rolling_origin_mean_log_loss": round(float(np.mean(list(roll.values()))), 5),
                     **{f"roll_{s}": round(v, 5) for s, v in roll.items()}})
    return pd.DataFrame(rows)


def _down_effect(model: ConversionModel, d: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    """The finding: how much does a fourth-down attempt differ from third-and-the
    same, from the same spot? Reported as an average marginal effect on real
    fourth-down situations, because the log-odds coefficient on its own is not a
    quantity anyone can sanity-check.

    Row 1 is the raw unadjusted gap for contrast — that comparison confounds
    field position, which is the whole reason `down` is a feature.
    """
    rows = []
    fourth = d[d["down4"] == 1]
    for label, sub in [("all seasons", fourth),
                       *[(f"ydstogo {lo}-{hi}", fourth[fourth["ydstogo"].between(lo, hi)])
                         for lo, hi in [(1, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 15), (16, 30)]]]:
        if not len(sub):
            continue
        p4 = model.predict(sub["ydstogo"], sub["yardline_100"], 4)
        p3 = model.predict(sub["ydstogo"], sub["yardline_100"], 3)
        third = d[(d["down4"] == 0) & d["ydstogo"].between(sub["ydstogo"].min(),
                                                          sub["ydstogo"].max())]
        rows.append({
            "subset": label,
            "n_fourth_downs": len(sub),
            "raw_4th_rate": round(float(sub["converted"].mean()), 4),
            "raw_3rd_rate": round(float(third["converted"].mean()), 4),
            "raw_gap_pp": round(float(sub["converted"].mean() - third["converted"].mean()) * 100, 2),
            "model_p_as_4th": round(float(p4.mean()), 4),
            "model_p_as_3rd": round(float(p3.mean()), 4),
            "adjusted_gap_pp": round(float((p4 - p3).mean()) * 100, 2),
        })
    return pd.DataFrame(rows)


def _down_inference(train: pd.DataFrame) -> dict:
    """Standard error and interval on the down4 coefficient. sklearn gives a
    point estimate only, and "the effect is zero" is a claim that needs a
    confidence interval attached before anyone builds on it."""
    import statsmodels.api as sm

    ct = _design()
    X = np.asarray(ct.fit_transform(train[FEATURES]))
    names = list(ct.get_feature_names_out())
    res = sm.Logit(train["converted"].to_numpy(), sm.add_constant(X)).fit(disp=0, maxiter=300)
    out = {}
    for term in ("flags__down4", "flags__goal_to_go"):
        i = names.index(term) + 1
        lo, hi = res.conf_int()[i]
        out[term.replace("flags__", "")] = {
            "logit_coef": round(float(res.params[i]), 4),
            "std_error": round(float(res.bse[i]), 4),
            "p_value": float(f"{res.pvalues[i]:.4g}"),
            "odds_ratio": round(float(np.exp(res.params[i])), 4),
            "odds_ratio_ci95": [round(float(np.exp(lo)), 4), round(float(np.exp(hi)), 4)],
        }
    return out


def _cell_check(model: ConversionModel, ev: pd.DataFrame) -> pd.DataFrame:
    """Observed against predicted in the cells a reader will actually query.
    Probability-bucket calibration can look perfect while a specific corner of
    the field is off, and 4th-and-1 near midfield is the corner the whole
    analysis turns on."""
    ev = ev.copy()
    ev["ytg_bin"] = pd.cut(ev["ydstogo"], [0, 1, 2, 3, 5, 8, 15, 30],
                           labels=["1", "2", "3", "4-5", "6-8", "9-15", "16+"])
    ev["zone"] = pd.cut(ev["yardline_100"], [0, 5, 20, 40, 60, 80, 99],
                        labels=["1-5", "6-20", "21-40", "41-60", "61-80", "81-99"])
    ev["pred"] = model.predict_frame(ev)
    g = (ev.groupby(["ytg_bin", "zone", "down"], observed=True)
         .agg(n=("converted", "size"), observed=("converted", "mean"),
              mean_pred=("pred", "mean")).reset_index())
    g["diff_pp"] = ((g["observed"] - g["mean_pred"]) * 100).round(2)
    for c in ("observed", "mean_pred"):
        g[c] = g[c].round(4)
    return g[g["n"] >= 25]


def _curve(model: ConversionModel) -> pd.DataFrame:
    """The fitted surface on a grid, for the page build and for eyeballing."""
    ytg = np.arange(1, 16)
    yl = np.array([2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    rows = []
    for down in (3, 4):
        for y in yl:
            for t in ytg:
                if t > y + 10:
                    continue
                rows.append({"down": down, "yardline_100": int(y), "ydstogo": int(t),
                             "p_convert": round(float(model.predict(t, y, down)[0]), 4)})
    return pd.DataFrame(rows)


def main() -> None:
    d = load()
    train, val, test = time_split(d)
    print(f"conversion: train {len(train):,} ({train.season.min()}-{train.season.max()})  "
          f"val {len(val):,}  test {len(test):,}")

    selection = _bake_off(d, val)
    print("\nmodel selection (log loss, lower is better):")
    print(selection.to_string(index=False))

    model = ConversionModel().fit(train)
    p_val, p_test = model.predict_frame(val), model.predict_frame(test)
    metrics = {"validation": binary_metrics(val["converted"], p_val),
               "test": binary_metrics(test["converted"], p_test),
               "train": binary_metrics(train["converted"], model.predict_frame(train))}

    edges = np.round(np.arange(0.0, 1.0001, 0.05), 2)
    cal_val = calibration_table(val["converted"], p_val, edges)
    cal_test = calibration_table(test["converted"], p_test, edges)
    cal = pd.concat([cal_val.assign(split="validation_2023"),
                     cal_test.assign(split="test_2024")], ignore_index=True)

    effect = _down_effect(model, d, train)
    inference = _down_inference(train)
    print("\nfourth- vs third-down effect, field position controlled:")
    print(effect.to_string(index=False))
    print("\ncoefficient inference:", inference["down4"])

    print("\nvalidation calibration (2023):")
    print(cal_val.to_string(index=False))
    print("\nsanity grid, P(convert):")
    for ytg in (1, 2, 3, 5, 10):
        line = "  ".join(f"@{yl}: {model.predict(ytg, yl, 4)[0]:.3f}"
                         for yl in (2, 10, 30, 50, 70, 90))
        print(f"  4th-and-{ytg:<2d} {line}")

    metrics["chosen_form"] = ("logistic regression on cubic B-spline bases of ydstogo "
                              "and yardline_100, plus down4 and goal_to_go indicators")
    metrics["features"] = FEATURES
    metrics["fit_seasons"] = list(model.fit_seasons)
    metrics["down4_effect"] = {
        "logit_coef": round(model.down4_logit, 4),
        "average_marginal_effect_pp": float(effect.loc[0, "adjusted_gap_pp"]),
        "raw_unadjusted_gap_pp": float(effect.loc[0, "raw_gap_pp"]),
        "inference": inference["down4"],
    }
    metrics["goal_to_go_inference"] = inference["goal_to_go"]
    metrics["model_selection_val_2023"] = dict(zip(selection["candidate"],
                                                   selection["val_2023_log_loss"]))
    metrics["model_selection_rolling_origin"] = dict(zip(selection["candidate"],
                                                          selection["rolling_origin_mean_log_loss"]))

    write_json(OUTPUTS / "metrics_conversion.json", metrics)
    write_csv(OUTPUTS / "calibration_conversion.csv", cal)
    write_csv(OUTPUTS / "conversion_down_effect.csv", effect)
    write_csv(OUTPUTS / "model_selection_conversion.csv", selection)
    write_csv(OUTPUTS / "conversion_cells.csv",
              pd.concat([_cell_check(model, val).assign(split="validation_2023"),
                         _cell_check(model, test).assign(split="test_2024")],
                        ignore_index=True))
    write_csv(OUTPUTS / "conversion_curve.csv", _curve(model))
    dump(model, MODEL_PATH)
    print(f"  wrote {MODEL_PATH.name}")


if __name__ == "__main__":
    # Re-enter through the package path. Run directly, this file is __main__, and
    # joblib would pickle ConversionModel as __main__.ConversionModel — which no
    # other process can unpickle.
    from src.models import conversion

    conversion.main()
