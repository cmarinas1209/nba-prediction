"""Live 2026-27 test: predict games before they are played, then score them.

Run from the project root, ideally once a day:

    .venv/bin/python -m src.live            # predict the next 7 days, score finished games
    .venv/bin/python -m src.live --days 3

Every prediction is stored in predictions/live_log.csv with the time it was made.
A game's prediction keeps being refreshed until tip-off; after that it is frozen
and scored once the result appears in the dataset. Only predictions made before
tip-off count.
"""

import argparse
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

from src.features import PROJECT_ROOT, build_dataset, download_data

MODEL_PATH = PROJECT_ROOT / "models" / "live_model.joblib"
LOG_PATH = PROJECT_ROOT / "predictions" / "live_log.csv"
LOG_COLS = ["gameId", "gameDate", "homeTeamName", "awayTeamName", "p_home", "pick",
            "model", "made_at", "home_win", "correct"]


def now_eastern():
    """Current time in US Eastern, as a naive timestamp (the dataset's game times are Eastern)."""
    return pd.Timestamp(datetime.now(ZoneInfo("America/New_York")).replace(tzinfo=None))


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found: run notebooks/04_rf_nn.ipynb first.")
    return joblib.load(MODEL_PATH)


def predict(bundle, games):
    """Home-win probability for each game in a model-ready table."""
    X = games[bundle["features"]].fillna(0)   # a missing difference means "no edge either way"
    return bundle["model"].predict_proba(X)[:, 1]


def load_log():
    if LOG_PATH.exists():
        return pd.read_csv(LOG_PATH, parse_dates=["gameDate", "made_at"])
    return pd.DataFrame(columns=LOG_COLS)


def update_log(log, new_preds, history, now):
    """Add new predictions, refresh ones for games that have not started, fill in results."""
    log = log.copy()
    started = set(log.loc[log["gameDate"] <= now, "gameId"])
    fresh = new_preds[(new_preds["gameDate"] > now) & ~new_preds["gameId"].isin(started)]
    log = pd.concat([log[~log["gameId"].isin(fresh["gameId"])], fresh], ignore_index=True)

    results = history.set_index("gameId")["home_win"]
    log["home_win"] = log["gameId"].map(results)
    log["correct"] = np.where(log["home_win"].notna(), (log["pick"] == log["home_win"]).astype(float), np.nan)
    return log.sort_values(["gameDate", "gameId"]).reset_index(drop=True)[LOG_COLS]


def score_log(log):
    """Metrics over finished games whose prediction was made before tip-off."""
    done = log[log["home_win"].notna() & (log["made_at"] < log["gameDate"])]
    if done.empty:
        return {"games_scored": 0}
    y, p = done["home_win"].astype(int), done["p_home"].clip(1e-6, 1 - 1e-6)
    return {"games_scored": len(done),
            "accuracy": accuracy_score(y, p >= 0.5),
            "always_home_accuracy": y.mean(),
            "log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p)}


def run(days=7, path=None):
    """Refresh data, predict the next `days` days, update and save the log."""
    path = path or download_data()
    history, upcoming = build_dataset(path)
    bundle = load_model()
    now = now_eastern()

    window = upcoming[upcoming["gameDate"] <= now + pd.Timedelta(days=days)].copy()
    window["p_home"] = predict(bundle, window)
    window["pick"] = (window["p_home"] >= 0.5).astype(int)
    window["model"] = bundle["name"]
    window["made_at"] = now
    new_preds = window[["gameId", "gameDate", "homeTeamName", "awayTeamName", "p_home", "pick", "model", "made_at"]]

    log = update_log(load_log(), new_preds, history, now)
    LOG_PATH.parent.mkdir(exist_ok=True)
    log.to_csv(LOG_PATH, index=False)
    return log, window, history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, default=7, help="how many days ahead to predict")
    args = parser.parse_args()

    log, window, _ = run(days=args.days)
    print(f"Predicted {len(window)} upcoming games. Log: {LOG_PATH}")
    show = window[["gameDate", "awayTeamName", "homeTeamName", "p_home"]].copy()
    show["gameDate"] = show["gameDate"].dt.strftime("%a %b %d %I:%M%p")
    print(show.rename(columns={"awayTeamName": "away", "homeTeamName": "home", "p_home": "P(home win)"})
              .to_string(index=False, float_format="{:.1%}".format))
    print("\nLive results so far:", json.dumps(score_log(log), indent=2, default=float))
