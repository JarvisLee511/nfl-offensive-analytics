"""Precompute the decision surface so the calculator can answer instantly.

    python -m src.surface

The models cannot run in a browser — the win-probability model is a gradient
boosting ensemble — and GitHub Pages has no server. So the answer for every
situation worth asking about is computed here once and shipped as a lookup.

The grid is a deliberate approximation and the page says so. Score margins are
the ones football actually turns on (1, 3, 4, 7, 8 …), not an even sweep, and the
clock is sampled more densely where win probability moves fastest. Timeouts are
fixed at three each: they matter inside two minutes, which is the one region the
calculator declines to answer for rather than pretending a 3/3 lookup covers it.

Stored as three uint8 planes — win probability for go, punt and field goal,
quantised to 1/255 ≈ 0.4 percentage points. The recommendation is derived in the
browser rather than stored, because storing it would let the two disagree.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.config import DOCS
from src.grade import Engine

YDSTOGO = np.arange(1, 11)
YARDLINE = np.arange(1, 100)
# The margins a football game actually turns on, not an even sweep.
SCORE = np.array([-21, -14, -10, -7, -4, -3, -1, 0, 1, 3, 4, 7, 10, 14, 21])
# Denser late, where win probability moves fastest.
SECONDS = np.array([3300, 2700, 2100, 1500, 900, 480, 240, 90])

FG_UNAVAILABLE = 255      # sentinel: no field goal from here


def build() -> None:
    eng = Engine()
    grid = pd.MultiIndex.from_product(
        [YDSTOGO, YARDLINE, SCORE, SECONDS],
        names=["ydstogo", "yardline_100", "score_differential", "game_seconds_remaining"],
    ).to_frame(index=False)
    grid["posteam_timeouts_remaining"] = 3
    grid["defteam_timeouts_remaining"] = 3
    grid["is_home"] = 1
    grid["roof"] = "outdoors"
    # A fourth down cannot need more yards than there is field in front of it.
    grid = grid[grid.ydstogo <= grid.yardline_100].reset_index(drop=True)
    grid["choice"] = "punt"          # unused here; evaluate() expects the column

    print(f"evaluating {len(grid):,} states …")
    out = eng.evaluate(grid)

    def q(x) -> np.ndarray:
        return np.clip(np.round(np.asarray(x, dtype=float) * 254), 0, 254).astype(np.uint8)

    go = q(out.wp_go)
    punt = q(out.wp_punt)
    fg = np.where(out.wp_fg.isna(), FG_UNAVAILABLE, q(out.wp_fg.fillna(0))).astype(np.uint8)

    # index = ((ydstogo_i * n_yard + yard_i) * n_score + score_i) * n_sec + sec_i,
    # with the impossible ydstogo > yardline_100 cells filled so the browser can
    # index arithmetically instead of searching.
    shape = (len(YDSTOGO), len(YARDLINE), len(SCORE), len(SECONDS))
    planes = {}
    # SECONDS is descending, so searchsorted would need it reversed and the
    # off-by-one that invites is not worth the cleverness — map the value to its
    # position directly.
    sec_index = {int(s): i for i, s in enumerate(SECONDS)}
    for name, vals, fill in (("go", go, 0), ("punt", punt, 0), ("fg", fg, FG_UNAVAILABLE)):
        full = np.full(shape, fill, dtype=np.uint8)
        full[grid.ydstogo.to_numpy() - 1,
             grid.yardline_100.to_numpy() - 1,
             np.searchsorted(SCORE, grid.score_differential.to_numpy()),
             grid.game_seconds_remaining.map(sec_index).to_numpy()] = vals
        planes[name] = full

    blob = np.concatenate([planes["go"].ravel(), planes["punt"].ravel(),
                           planes["fg"].ravel()])
    data_dir = DOCS / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "surface.bin").write_bytes(blob.tobytes())

    meta = {
        "ydstogo": YDSTOGO.tolist(),
        "yardline_100": YARDLINE.tolist(),
        "score_differential": SCORE.tolist(),
        "game_seconds_remaining": SECONDS.tolist(),
        "shape": list(shape),
        "planes": ["go", "punt", "fg"],
        "scale": 254,
        "fg_unavailable": FG_UNAVAILABLE,
        "fixed": {"posteam_timeouts_remaining": 3, "defteam_timeouts_remaining": 3,
                  "is_home": 1, "roof": "outdoors"},
        "n_states": int(len(grid)),
    }
    (data_dir / "surface.json").write_text(json.dumps(meta), encoding="utf-8")
    size = (data_dir / "surface.bin").stat().st_size
    print(f"  wrote docs/data/surface.bin  {size / 1024:,.0f} KB "
          f"({blob.size:,} cells, {len(grid):,} real states)")
    print(f"  wrote docs/data/surface.json")


if __name__ == "__main__":
    build()
