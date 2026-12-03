"""Player availability features from PlayerStatistics.csv.

For every team and game we look at the players on the roster and how many minutes
(and points) they usually contribute, then measure how much of that was missing.

Two versions:
- **lagged** (`avail_*`): who missed the team's *previous* game. Known before tip-off,
  so it can be used for real predictions.
- **oracle** (`oracle_*`): who actually sat out *this* game. Not known before tip-off
  without an injury report, so it is only an upper bound on how much availability
  information could help. Never used by the live model.

A player is on a team's roster for a game if he has a box-score row for that game
(including "did not play" rows), or if his most recent appearance before that date
was for this team. That handles players who are injured for weeks (no rows at all),
trades and mid-season signings. "Usual" minutes/points are a player's average over
the team's previous 10 games while on the roster, counting missed games as 0, so a
long absence slowly fades out (by then the team's rolling stats already reflect it).
"""

import os

import numpy as np
import pandas as pd

USUAL_WINDOW = 10
AVAIL_COLS = ["avail_missing_min", "avail_missing_top3", "avail_missing_pts_share"]
ORACLE_COLS = ["oracle_missing_min", "oracle_missing_top3", "oracle_missing_pts_share"]


def load_player_games(path, games):
    """Player minutes/points for the given games (one row per player per game).

    Some seasons (e.g. 2021-22) have no team id on most player rows, so the id is
    filled in by matching the team name against the game's home and away teams.
    """
    cols = ["personId", "gameId", "playerteamId", "playerteamName", "numMinutes", "points"]
    ps = pd.read_csv(os.path.join(path, "PlayerStatistics.csv"), usecols=cols, low_memory=False)
    ps = ps[ps["gameId"].isin(games["gameId"])].drop_duplicates(["personId", "gameId"])
    names = pd.concat([
        games[["gameId", "homeTeamName", "homeTeamId"]].set_axis(["gameId", "playerteamName", "fillId"], axis=1),
        games[["gameId", "awayTeamName", "awayTeamId"]].set_axis(["gameId", "playerteamName", "fillId"], axis=1)])
    ps = ps.merge(names, on=["gameId", "playerteamName"], how="left")
    ps["teamId"] = ps["playerteamId"].fillna(ps["fillId"])
    ps = ps.dropna(subset=["teamId", "personId"])
    ps["teamId"] = ps["teamId"].astype("int64")
    ps["minutes"] = pd.to_numeric(ps["numMinutes"], errors="coerce").fillna(0.0)
    ps["points"] = pd.to_numeric(ps["points"], errors="coerce").fillna(0.0)
    return ps[["personId", "gameId", "teamId", "minutes", "points"]]


def _summarise(grid, usual_min, usual_pts, absent):
    """Per team-game: missing usual minutes, missing top-3 players, missing share of usual points."""
    g = grid.assign(_um=usual_min, _up=usual_pts, _abs=absent)
    g["_rank"] = g.groupby(["teamId", "gameId"])["_um"].rank(ascending=False, method="first")
    g["_miss_min"] = g["_um"].where(g["_abs"], 0.0)
    g["_miss_pts"] = g["_up"].where(g["_abs"], 0.0)
    g["_miss_top3"] = (g["_abs"] & (g["_rank"] <= 3)).astype(int)
    out = g.groupby(["teamId", "gameId"]).agg(missing_min=("_miss_min", "sum"), missing_top3=("_miss_top3", "sum"),
                                              miss_pts=("_miss_pts", "sum"), team_pts=("_up", "sum"))
    out["missing_pts_share"] = (out["miss_pts"] / out["team_pts"]).where(out["team_pts"] > 0, 0.0)
    return out[["missing_min", "missing_top3", "missing_pts_share"]]


def build_availability(timeline, players):
    """Availability features for every row of the team timeline (completed and upcoming games)."""
    done = timeline.loc[timeline["completed"], ["teamId", "gameId", "gameDate", "season"]]
    p = players.merge(done, on=["teamId", "gameId"])

    # every team game x every player who appeared for that team that season
    cand = p[["teamId", "season", "personId"]].drop_duplicates()
    grid = done.merge(cand, on=["teamId", "season"])
    grid = grid.merge(p[["teamId", "gameId", "personId", "minutes", "points"]],
                      on=["teamId", "gameId", "personId"], how="left")
    grid["has_row"] = grid["minutes"].notna()
    grid[["minutes", "points"]] = grid[["minutes", "points"]].fillna(0.0)

    # roster membership: listed for this game, or last seen (before today) with this team
    appearances = p[["personId", "gameDate", "teamId"]].rename(columns={"teamId": "last_team"}).sort_values("gameDate")
    grid = pd.merge_asof(grid.sort_values("gameDate"), appearances, on="gameDate", by="personId",
                         allow_exact_matches=False)
    grid["on_roster"] = grid["has_row"] | (grid["last_team"] == grid["teamId"])
    grid["absent"] = grid["on_roster"] & (grid["minutes"] == 0)

    # usual minutes/points over the team's last 10 games while on the roster (missed games count as 0)
    grid = grid.sort_values(["teamId", "season", "personId", "gameDate"]).reset_index(drop=True)
    keys = [grid["teamId"], grid["season"], grid["personId"]]
    for col in ["minutes", "points"]:
        on = grid[col].where(grid["on_roster"])
        grid[f"usual_{col}_post"] = on.groupby(keys).transform(
            lambda s: s.rolling(USUAL_WINDOW, min_periods=1).mean())
        grid[f"usual_{col}_pre"] = grid[f"usual_{col}_post"].groupby(keys).shift(1)
    for c in ["usual_minutes_pre", "usual_points_pre", "usual_minutes_post", "usual_points_post"]:
        grid[c] = grid[c].where(grid["on_roster"]).fillna(0.0)

    oracle = _summarise(grid, grid["usual_minutes_pre"], grid["usual_points_pre"], grid["absent"])
    oracle.columns = ORACLE_COLS
    post = _summarise(grid, grid["usual_minutes_post"], grid["usual_points_post"], grid["absent"])
    post.columns = AVAIL_COLS

    # lagged: the state after a team's previous completed game, carried to its next game(s)
    tl = timeline[["teamId", "gameId", "season", "gameDate"]].copy()
    tl = tl.merge(oracle, on=["teamId", "gameId"], how="left").merge(post, on=["teamId", "gameId"], how="left")
    tl = tl.sort_values(["teamId", "gameDate", "gameId"])
    key = [tl["teamId"], tl["season"]]
    tl[AVAIL_COLS] = tl[AVAIL_COLS].groupby(key).shift(1).groupby(key).ffill().fillna(0.0)
    return tl[["teamId", "gameId"] + AVAIL_COLS + ORACLE_COLS]
