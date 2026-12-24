"""Paths, seasons and the constants the fourth-down analysis is built on."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"

for _d in (DATA_RAW, DATA, OUTPUTS):
    _d.mkdir(parents=True, exist_ok=True)

# Ten seasons of data, four to report on. The reporting window matches the
# existing dashboard; the data window is wider because the models need the
# volume and because fourth-down aggression rose sharply between 2017 and 2021 —
# a trend that is invisible inside 2021-2024, where the go rate is flat at ~20%.
FIT_SEASONS = list(range(2015, 2025))
REPORT_SEASONS = [2021, 2022, 2023, 2024]

# Time-based split, same discipline as the MLB project: never validate on a
# season the model has seen. The reporting window is a different thing and does
# overlap the fit, in 2021 and 2022, so the report also gives its headline number
# for the two seasons no model was fitted on.
TRAIN_END = 2022
VAL_SEASON = 2023
TEST_SEASON = 2024

# Resamples behind each team's interval in the league table.
TEAM_BOOTSTRAP_DRAWS = 2000

PBP_URL = ("https://github.com/nflverse/nflverse-data/releases/download/pbp/"
           "play_by_play_{season}.parquet")

# Everything the analysis touches. Pulling a subset of 372 columns keeps the
# derived tables small enough to commit.
PBP_COLS = [
    "game_id", "season", "week", "season_type", "posteam", "defteam", "home_team",
    "away_team", "posteam_type", "qtr", "down", "ydstogo", "yardline_100",
    "game_seconds_remaining", "half_seconds_remaining", "score_differential",
    "posteam_score", "defteam_score", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "play_type", "desc", "first_down",
    "fourth_down_converted", "fourth_down_failed", "third_down_converted",
    "third_down_failed", "field_goal_result", "field_goal_attempt", "kick_distance",
    "punt_blocked", "touchback", "return_yards", "ep", "epa", "wp", "wpa",
    "vegas_wp", "result", "home_score", "away_score", "roof", "surface",
    "temp", "wind", "drive", "series_result", "yards_gained", "extra_point_result",
    "two_point_attempt", "safety", "touchdown", "return_touchdown",
]

# Kick distance = yardline_100 + 18: a 7-yard snap, the end zone, and the extra
# yard the ball sits off the spot. Checked against the data rather than reasoned
# from first principles — nflverse parses kick_distance out of the official play
# description, and the gap is 18 for 90% of the 10,176 attempts and 17 for 1.6%.
FG_LOS_TO_KICK = 18

# Beyond this the attempt is so rare that the model would be extrapolating.
MAX_FG_YARDLINE = 50
