# CLAUDE.md

NBA home-win prediction for a CSC 4505 class project (two students). Pre-game features only; models trained on past seasons,
then tested live on the 2026-27 season. See README.md for results and setup.

## Environment
- Python lives in `.venv` (Python 3.14). Always use `.venv/bin/python` / `.venv/bin/jupyter`, never system Python.
- Run a notebook headless (outputs are saved in the file and committed):
  `cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace 03_baselines_logreg.ipynb`
- Notebooks import project code with `sys.path.insert(0, "..")` and `from src... import ...`.
- Raw data is downloaded by `kagglehub` into `~/.cache/kagglehub/datasets/eoinamoore/historical-nba-data-and-player-box-scores/versions/<n>/`
  (`src.features.download_data()` returns the newest). `data/` holds generated parquet files and is git-ignored.

## Pipeline (order matters)
1. `01_data_features` → `data/games_features.parquet`, `data/upcoming_features.parquet` (all features built by `src/features.py` + `src/availability.py`)
2. `02_eda` (read-only)
3. `03_baselines_logreg` → picks feature set / window / train_start / half_life / C on validation → writes `models/config.json`
4. `04_rf_nn` → tunes RF + MLP, picks the live model by **validation** log loss, refits through 2025-26 → `models/live_model.joblib`,
   `data/model_predictions.parquet`, and adds `rf_params`, `nn_params`, `best_model` to the config
5. `05_error_analysis`, `06_live_predictions`, `07_player_availability` read the above

Re-running 03 overwrites `models/config.json`, so always re-run 04 after it. Markdown cells in 03, 05 and 07, the README,
and `presentation/PRESENTATION_BRIEF.md` (plus the chart copies in `presentation/figures/`) quote specific results; update them
if results change.

## Rules that must not be broken
- **No leakage.** Every feature uses only games completed before the game it describes. In `build_team_features`, per-game
  values are computed post-game on completed games, then `shift(1)` + forward-filled within (team, season); upcoming games reuse
  the same path. Keep that pattern for any new feature.
- Never use `seasonWins` / `seasonLosses` from the raw files: they include the current game's result.
- `oracle_*` availability columns use hindsight (who actually played). They're only for the upper-bound experiment in notebook 07;
  never add them to a live/model feature set (`feature_set("full+oracle")` exists only for that experiment).
- Model choices are made on validation (2024-25) only; test (2025-26) is evaluated once at the end.
- `predictions/live_log.csv` is the evidence for the live test. Predictions are refreshed until tip-off, then frozen; only rows with
  `made_at < gameDate` are scored. Never edit past rows by hand. Times are naive US Eastern, matching the dataset.

## Conventions
- `season` = start year (2024 means 2024-25), from `season_of()`. Split (`src.features.split`): train `train_start`-2023,
  val 2024, test 2025, live 2026.
- Kept game types: everything except Preseason and All-Star (Regular Season, Playoffs, Play-in, NBA Cup games).
- Game-level columns: `home_*`, `away_*`, and `diff_*` (home minus away). Models use `feature_set(name, window)` lists.
- Charts: call `src.plotting.use_style()`; use the palette constants in their fixed order (BLUE, ORANGE, AQUA, ...); one y-axis per
  chart; legend for 2+ series; value labels in ink colors, not series colors.

## Data quirks (already handled; keep in mind when changing code)
- `PlayerStatistics.csv`: `playerteamId` is missing for most 2021-22 rows (filled by matching `playerteamName` to the game's teams);
  `numMinutes` is a string; players out long-term have no rows at all (roster membership is inferred from their last appearance).
- Schedule files: the newest `LeagueSchedule*.csv` is used; NBA Cup knockout games without decided teams have no team ids and are dropped.
- `offensiveReboundPercentage` is missing for about 10% of team-games; rolling means skip NaN.
- 2019-20 is short (COVID, 979 games) and 2020-21 was mostly played without fans (home win rate dip).
