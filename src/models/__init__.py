"""Scoring helpers shared by the component models.

These live here rather than in either model module because the conversion model
and the field-goal model have to be graded the same way for their numbers to be
comparable, and because the decision engine downstream is only trustworthy if
every component was checked against the same calibration definition.

Nothing in here imports the model modules, so `from src.models import ...` is
safe from inside them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.config import TEST_SEASON, TRAIN_END, VAL_SEASON


def time_split(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train / validate / test by season. Seasons after TEST_SEASON are dropped
    rather than silently pooled into test."""
    return (d[d["season"] <= TRAIN_END],
            d[d["season"] == VAL_SEASON],
            d[d["season"] == TEST_SEASON])


def binary_metrics(y, p) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    return {
        "n": int(len(y)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
        "auc": float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan"),
        "mean_pred": float(p.mean()),
        "observed": float(y.mean()),
        # a decision engine is far more sensitive to this than to log loss: a
        # model can score well and still be systematically 2 points off.
        "calibration_gap_pp": float((y.mean() - p.mean()) * 100),
    }


def calibration_table(y, p, edges) -> pd.DataFrame:
    """Predicted-probability bucket against observed rate, with n and a binomial
    standard error so a reader can tell a real miss from thin data."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        obs = float(y[m].mean())
        rows.append({
            "bucket": f"{edges[b]:.2f}-{edges[b + 1]:.2f}",
            "n": n,
            "mean_pred": round(float(p[m].mean()), 4),
            "observed": round(obs, 4),
            "diff_pp": round((obs - float(p[m].mean())) * 100, 2),
            "se_pp": round(float(np.sqrt(max(obs * (1 - obs), 1e-9) / n) * 100), 2),
        })
    return pd.DataFrame(rows)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    print(f"  wrote {path.name}")


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False)
    print(f"  wrote {path.name}  ({len(frame)} rows)")
