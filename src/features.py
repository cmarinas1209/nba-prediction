"""Shared data loading and feature building for the NBA game prediction project.

Every feature describes a team *before* tip-off: each value comes only from games
that finished earlier. The same code builds features for past games (training)
and for scheduled games that have not been played yet (live predictions).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

DATASET = "eoinamoore/historical-nba-data-and-player-box-scores"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

# Advanced team stats averaged over recent games (from TeamStatisticsExtended.csv)
STATS = ["offensiveRating", "defensiveRating", "netRating", "pace",
         "effectiveFieldGoalPercentage", "teamTurnoverPercentage",
         "offensiveReboundPercentage", "freeThrowAttemptRate"]
WINDOWS = (5, 10, 20)

# Game types that are not real competitive games
EXCLUDED_GAME_TYPES = {"Preseason", "All-Star Game"}

# Elo settings (the common FiveThirtyEight-style NBA setup)
ELO_START, ELO_K, ELO_HOME_ADV, ELO_REVERT = 1500.0, 20.0, 100.0, 0.25


# --------------------------------------------------------------------------- loading
def download_data():
    """Download (or reuse the cached) latest version of the Kaggle dataset; return its folder."""
    import kagglehub
    return kagglehub.dataset_download(DATASET)


def season_of(dates):
    """NBA season labelled by its start year: Oct 2024 to Jun 2025 is season 2024."""
    dates = pd.to_datetime(dates)
    return np.where(dates.dt.month >= 8, dates.dt.year, dates.dt.year - 1)


def load_games(path):
    """All completed competitive games (every season), one row per game."""
    games = pd.read_csv(os.path.join(path, "Games.csv"), low_memory=False)
    games = games[~games["gameType"].isin(EXCLUDED_GAME_TYPES)].copy()
    games["gameDate"] = pd.to_datetime(games["gameDateTimeEst"])
    games["season"] = season_of(games["gameDate"])
    games["home_win"] = (games["winner"] == games["hometeamId"]).astype(int)
    games["is_playoffs"] = games["gameType"].isin(["Playoffs", "Play-in Tournament"]).astype(int)
    games = games.rename(columns={"hometeamId": "homeTeamId", "awayteamId": "awayTeamId",
                                  "hometeamName": "homeTeamName", "awayteamName": "awayTeamName"})
    cols = ["gameId", "gameDate", "season", "gameType", "is_playoffs",
            "homeTeamId", "awayTeamId", "homeTeamName", "awayTeamName",
            "homeScore", "awayScore", "home_win"]
    games = games.drop_duplicates("gameId")
    return games[cols].sort_values("gameDate").reset_index(drop=True)


def load_team_stats(path, game_ids):
    """Per-team advanced box scores (two rows per game) for the given games."""
    cols = ["gameId", "teamId", "home", "win"] + STATS
    ex = pd.read_csv(os.path.join(path, "TeamStatisticsExtended.csv"), low_memory=False, usecols=cols)
    return ex[ex["gameId"].isin(game_ids)].drop_duplicates(["gameId", "teamId"])


def load_upcoming(path, games):
    """Scheduled games from the newest LeagueSchedule file that are not finished yet."""
    files = sorted(f for f in os.listdir(path) if f.startswith("LeagueSchedule") and f.endswith(".csv"))
    sched = pd.read_csv(os.path.join(path, files[-1]), low_memory=False)
    sched["gameDate"] = pd.to_datetime(sched["gameDateTimeEst"])
    sched = sched[~sched["gameId"].isin(games["gameId"])]
    # knockout games whose teams are not decided yet are listed without team ids
    known = set(games["homeTeamId"]) | set(games["awayTeamId"])
    sched = sched[sched["homeTeamId"].isin(known) & sched["awayTeamId"].isin(known)]
    sched = sched[sched["gameDate"] > games["gameDate"].max() - pd.Timedelta(days=1)].copy()
    sched["season"] = season_of(sched["gameDate"])
    sched["gameType"] = "Scheduled"
    label = sched["gameLabel"].fillna("").str.lower()
    sched["is_playoffs"] = (label.str.contains("playoff") | label.str.contains("play-in")).astype(int)
    cols = ["gameId", "gameDate", "season", "gameType", "is_playoffs",
            "homeTeamId", "awayTeamId", "homeTeamName", "awayTeamName"]
    return sched[cols].sort_values("gameDate").reset_index(drop=True)


# --------------------------------------------------------------------------- Elo
def _elo_season_revert(r):
    return ELO_START + (1 - ELO_REVERT) * (r - ELO_START)


def compute_elo(games, upcoming=None):
    """Pre-game Elo for every completed game (and, if given, every upcoming game).

    Ratings carry over between seasons, pulled 25% back toward 1500. Wins by
    bigger margins move ratings more. Returns gameId, home_elo, away_elo.
    """
    ratings, last_season = {}, {}

    def current(team, season):
        r = ratings.get(team, ELO_START)
        if team in last_season and last_season[team] != season:
            r = _elo_season_revert(r)
        return r

    rows = []
    for g in games.sort_values("gameDate").itertuples(index=False):
        h, a, s = g.homeTeamId, g.awayTeamId, g.season
        rh, ra = current(h, s), current(a, s)
        rows.append((g.gameId, rh, ra))
        diff = rh + ELO_HOME_ADV - ra
        exp_home = 1 / (1 + 10 ** (-diff / 400))
        margin = abs(g.homeScore - g.awayScore)
        winner_diff = diff if g.home_win else -diff
        mult = ((margin + 3) ** 0.8) / (7.5 + 0.006 * winner_diff)
        delta = ELO_K * mult * (g.home_win - exp_home)
        ratings[h], ratings[a] = rh + delta, ra - delta
        last_season[h] = last_season[a] = s

    if upcoming is not None:
        for g in upcoming.itertuples(index=False):
            rows.append((g.gameId, current(g.homeTeamId, g.season), current(g.awayTeamId, g.season)))

    elo = pd.DataFrame(rows, columns=["gameId", "home_elo", "away_elo"])
    elo["elo_prob"] = 1 / (1 + 10 ** (-(elo["home_elo"] + ELO_HOME_ADV - elo["away_elo"]) / 400))
    return elo


# --------------------------------------------------------------------------- team features
def build_team_features(games, team_stats, upcoming=None, windows=WINDOWS):
    """One row per team per game (completed and upcoming) with pre-game features.

    Recent-form features are computed on completed games after each game, then
    shifted to the team's next game and carried forward. For a completed game
    this is exactly "the average over the previous N games". For an upcoming game
    it is the average over the latest N completed games.
    """
    sched = games if upcoming is None else pd.concat([games, upcoming], ignore_index=True)
    side = []
    for is_home, team_col, opp_col in [(1, "homeTeamId", "awayTeamId"), (0, "awayTeamId", "homeTeamId")]:
        part = sched[["gameId", "gameDate", "season", "gameType"]].copy()
        part["teamId"], part["opponentId"], part["home"] = sched[team_col].values, sched[opp_col].values, is_home
        side.append(part)
    tl = pd.concat(side, ignore_index=True)
    tl = tl.merge(team_stats.drop(columns=["home"]), on=["gameId", "teamId"], how="left")
    tl["completed"] = tl["gameType"] != "Scheduled"
    tl = tl.sort_values(["teamId", "gameDate", "gameId"]).reset_index(drop=True)
    key = [tl["teamId"], tl["season"]]

    # --- recent form: post-game rolling values on completed games, then shift + carry forward
    post = {}
    done = tl[tl["completed"]]
    gd = done.groupby(["teamId", "season"])
    for c in STATS:
        for w in windows:
            post[f"{c}_last{w}"] = gd[c].transform(lambda s, w=w: s.rolling(w, min_periods=3).mean())
        post[f"{c}_season"] = gd[c].transform(lambda s: s.expanding(min_periods=3).mean())
    post["win_pct"] = gd["win"].transform(lambda s: s.expanding().mean())
    post["games_played"] = gd.cumcount() + 1
    post = pd.DataFrame(post, index=done.index).reindex(tl.index)
    pre = post.groupby(key).shift(1).groupby(key).ffill()
    pre["games_played"] = pre["games_played"].fillna(0)
    tl = pd.concat([tl, pre], axis=1)

    # --- schedule: rest, back-to-backs, road trips, busy stretches
    day = tl["gameDate"].dt.normalize()
    g = tl.groupby(key)
    tl["rest_days"] = (day - g["gameDate"].shift(1).dt.normalize()).dt.days.clip(upper=7).fillna(7)
    tl["b2b"] = (tl["rest_days"] == 1).astype(int)
    # number of road games in a row right before this game
    away = (1 - tl["home"])
    streak_id = (away != away.groupby(key).shift(1)).groupby(key).cumsum()
    run = away.groupby([tl["teamId"], tl["season"], streak_id]).cumsum()
    tl["prev_road_streak"] = run.groupby(key).shift(1).fillna(0)
    # games in the previous 7 days
    tl["games_last7"] = 0
    for k in range(1, 5):
        prev_day = g["gameDate"].shift(k).dt.normalize()
        tl["games_last7"] += ((day - prev_day).dt.days <= 7).astype(int)
    return tl


# --------------------------------------------------------------------------- game-level table
def team_feature_columns(windows=WINDOWS):
    cols = [f"{c}_last{w}" for c in STATS for w in windows] + [f"{c}_season" for c in STATS]
    from src.availability import AVAIL_COLS, ORACLE_COLS
    return cols + ["win_pct", "games_played", "rest_days", "b2b", "prev_road_streak", "games_last7"] + AVAIL_COLS + ORACLE_COLS


def build_game_table(games, team_feats, elo, windows=WINDOWS):
    """One row per game: home features, away features, differences and Elo."""
    cols = [c for c in team_feature_columns(windows) if c in team_feats.columns]
    keep = ["gameId", "teamId"] + cols
    home = team_feats.loc[team_feats["home"] == 1, keep].rename(columns={c: f"home_{c}" for c in cols})
    away = team_feats.loc[team_feats["home"] == 0, keep].rename(columns={c: f"away_{c}" for c in cols})
    df = (games.merge(home.rename(columns={"teamId": "homeTeamId"}), on=["gameId", "homeTeamId"])
               .merge(away.rename(columns={"teamId": "awayTeamId"}), on=["gameId", "awayTeamId"])
               .merge(elo, on="gameId", how="left"))
    for c in cols:
        if c not in ("games_played",):
            df[f"diff_{c}"] = df[f"home_{c}"] - df[f"away_{c}"]
    df["diff_elo"] = df["home_elo"] - df["away_elo"]
    return df.sort_values("gameDate").reset_index(drop=True)


def build_dataset(path, min_season=2000, windows=WINDOWS, availability=True):
    """Return (history, upcoming): model-ready tables for completed and scheduled games.

    Elo is computed over the whole history (so 2000-01 starts with warmed-up
    ratings); everything else uses min_season onward. availability=True adds the
    player availability features from src/availability.py (reads the large
    PlayerStatistics.csv, so it takes longer).
    """
    all_games = load_games(path)
    upcoming = load_upcoming(path, all_games)
    elo = compute_elo(all_games, upcoming)

    games = all_games[all_games["season"] >= min_season]
    team_stats = load_team_stats(path, games["gameId"])
    team_feats = build_team_features(games, team_stats, upcoming, windows)
    if availability:
        from src.availability import build_availability, load_player_games
        players = load_player_games(path, games)
        team_feats = team_feats.merge(build_availability(team_feats, players), on=["teamId", "gameId"], how="left")

    history = build_game_table(games, team_feats, elo, windows)
    upcoming_tbl = build_game_table(upcoming, team_feats, elo, windows) if len(upcoming) else upcoming
    return history, upcoming_tbl


# --------------------------------------------------------------------------- model feature sets
def feature_set(name="full", window=10):
    """Named lists of model inputs (all home-minus-away differences plus context flags)."""
    context = ["diff_rest_days", "home_b2b", "away_b2b", "home_prev_road_streak",
               "away_prev_road_streak", "diff_games_last7", "is_playoffs"]
    form = [f"diff_{c}_last{window}" for c in STATS]
    season = [f"diff_{c}_season" for c in STATS]
    sets = {
        "form": form + ["diff_win_pct"] + context,                       # the original notebook-02 set
        "form+season": form + season + ["diff_win_pct"] + context,
        "form+elo": form + ["diff_win_pct", "diff_elo"] + context,
        "full": form + season + ["diff_win_pct", "diff_elo"] + context,
    }
    # player availability (notebook 07): lagged = known before tip-off; oracle = hindsight upper bound only
    avail = ["diff_avail_missing_min", "diff_avail_missing_top3", "diff_avail_missing_pts_share"]
    oracle = ["diff_oracle_missing_min", "diff_oracle_missing_top3", "diff_oracle_missing_pts_share"]
    sets["full+avail"] = sets["full"] + avail
    sets["full+oracle"] = sets["full"] + oracle
    return sets[name]


def split(df, train_start=2000):
    """Time-based split from the proposal (seasons labelled by start year)."""
    return (df[(df["season"] >= train_start) & (df["season"] <= 2023)],
            df[df["season"] == 2024],
            df[df["season"] == 2025],
            df[df["season"] == 2026])
