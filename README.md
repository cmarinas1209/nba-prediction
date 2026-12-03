# NBA Game Outcome Prediction

CSC 4505 final project (Christian Marinas, Wade Weston).

Predicts the probability that the home team wins an NBA game using only information available before tip-off:
recent and season-long team stats, Elo ratings, rest, back-to-backs and road trips. Models are trained on past
seasons and then tested **live** on 2026-27 games before they are played.

Data: [Historical NBA Data and Player Box Scores](https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores) (Kaggle, updated daily).

## Results

Time-based split: train 2015-16 to 2023-24 (recent seasons weighted more; see notebook 03), validate 2024-25, test 2025-26.

| Model | Val accuracy | Test accuracy | Test log loss | Test Brier |
|---|---|---|---|---|
| Always pick home | 54.8% | 55.3% | 0.688 | 0.247 |
| Better record so far | 64.6% | 67.2% | n/a (hard pick) | n/a |
| Elo alone | 64.7% | 67.8% | 0.610 | 0.210 |
| Logistic regression (first version) | 65.9% | 68.2% | 0.606 | 0.209 |
| **Logistic regression (final, used live)** | **67.5%** | **69.2%** | **0.594** | **0.204** |
| Random forest | 66.0% | 69.1% | 0.596 | 0.204 |
| Neural network (MLP) | 66.7% | 69.8% | 0.594 | 0.203 |
| Average of the three | 66.5% | 69.2% | 0.593 | 0.203 |

For log loss and Brier score, lower is better. The live model was chosen by validation log loss. With about 1,270 test
games, accuracy has a margin of error of roughly ±2.5 points, so the four models are effectively tied.

**2026-27 season so far** (274 games through Dec 2, retroactive check with the live model): 66.8% accuracy, compared with
64.6% for Elo alone and 52.2% for always picking home. Predictions made in advance are logged in
[predictions/live_log.csv](predictions/live_log.csv).

### Main findings
- Home-court advantage fell from about 60% (2000s) to about 54-55% today. Training on all seasons equally made the first model
  over-predict home wins by 3 points. Weighting recent seasons more (half-life of 4 seasons) cut that to under 1 point.
- Team strength (Elo, season net rating, win %) carries almost all of the signal. Back-to-backs are worth a few points.
  Road-trip length barely matters, and there is no rest × road-trip interaction.
- Player availability (who missed the previous game, from player box scores) adds about half a point of accuracy and
  measurably better probabilities. A hindsight version that knows who actually sat out adds only slightly more, so a real
  injury report wouldn't change much (notebook 07).
- The models end up within 0.003 log loss of each other on test. The limit is how unpredictable single games are, not the
  model type.

## Project layout

```
notebooks/
  01_data_features.ipynb     download data, build features, save data/*.parquet
  02_eda.ipynb               exploratory plots
  03_baselines_logreg.ipynb  baselines, feature/window/recency experiments, logistic regression -> models/config.json
  04_rf_nn.ipynb             random forest, neural network, comparison -> models/live_model.joblib
  05_error_analysis.ipynb    where and why the model is wrong (2025-26)
  06_live_predictions.ipynb  predict upcoming 2026-27 games and score past predictions
  07_player_availability.ipynb  do injuries/absences help? lagged vs. hindsight ("oracle") features
src/
  features.py                all feature engineering (shared by notebooks and live predictions)
  availability.py            player availability features from PlayerStatistics.csv
  modeling.py                metrics, recency weights, model builders
  live.py                    live prediction log (also runnable from the command line)
  plotting.py                chart style
models/                      chosen setup and the trained live model
predictions/live_log.csv     every live prediction, with the time it was made
data/                        generated feature tables (not committed)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Downloading the data uses `kagglehub`. The dataset is public, so no Kaggle login should be needed. Run the notebooks with the `.venv` kernel.

## How to run

1. Run notebooks **01 to 05 in order** the first time (07 any time after 04). Each one reads what the previous one saved.
2. For the live test, run this once a day, ideally before the evening games:

   ```bash
   .venv/bin/python -m src.live          # predict the next 7 days, score finished games
   ```

   Or run `06_live_predictions.ipynb`. Commit `predictions/live_log.csv` afterwards. A game's prediction is refreshed until
   tip-off, then frozen; only predictions made before tip-off are scored.

Re-running notebook 01 pulls the newest data. You only need to re-run 03 and 04 if you want to retrain the models.

## Avoiding leakage
- Every feature uses only games that finished before the one being predicted. Rolling stats are shifted one game, and
  notebook 01 includes a check that shows this.
- `seasonWins`/`seasonLosses` from the raw data are not used, because they include the result of the game on that row.
- The `oracle_*` availability features use who actually played in each game. They exist only for the upper-bound experiment
  in notebook 07 and are never used by the live model.
- All choices are made on the 2024-25 validation season. The 2025-26 test season is only evaluated at the end.
