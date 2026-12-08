# Presentation brief: NBA Game Outcome Prediction

Everything needed to build the final presentation (and most of the report) for CSC 4505.
All numbers below come from the notebooks in this repo as of Dec 3, 2026. If the notebooks are re-run, update the numbers here.

---

## How to use this with Claude

1. Open a new chat in Claude (claude.ai).
2. Upload **this file** and the charts in `presentation/figures/`. Upload all 18, or just the ones the outline below uses.
3. Paste the prompt below.

> **Prompt to paste:**
>
> I'm attaching a brief for our CSC 4505 machine learning final project (NBA game outcome prediction) plus the charts from our notebooks. Please build our final class presentation from it.
>
> Requirements:
> - Two presenters (Christian Marinas and Wade Weston), 5-10 minutes each, so 10-20 minutes total. Aim for about 14-16 slides and mark which presenter takes each slide (follow the "Contributions" section; if it still says TODO, split the slides evenly: data and features to one person, models and results to the other).
> - Follow the structure in the brief: Introduction (state input and output clearly), Related Work, Dataset and Insights, Methods, Experiments/Results, Failure Analysis, Challenges, Conclusion/Future Work, Contributions.
> - Use **only** the numbers, results and sources in the brief. Do not invent statistics, citations or results. If something is missing, leave a clearly marked placeholder.
> - Put one main idea per slide, a short headline that states the takeaway, at most 3-4 bullets, and the matching chart from the brief where one is listed.
> - Add speaker notes for every slide (what to say in about 30-60 seconds).
> - Output as a PowerPoint (.pptx) file.

---

## 1. Assignment requirements (from the course handout)

- **Presentation:** same structure as the final report, plus **the challenges we faced** (data acquisition/preprocessing, model training, model selection, visualizations). 5-10 minutes per person.
- **Report:** 5-10 pages per person, single-spaced, with these sections: Introduction, Related Work, Dataset/Insights/Visualizations, Methods, Experiments/Results/Discussion, Conclusion/Future Work, Contributions.
- The rubric specifically asks for:
  - at least two algorithms plus a baseline, and whether the advanced methods beat it
  - which hyperparameters were chosen and how
  - whether cross-validation was used, and why or why not
  - whether ensembles were tried
  - the primary metrics and why they were chosen
  - precision, recall and accuracy
  - a mix of tables and plots
  - examples of failures
- Due **December 12** on Brightspace (report + code; notebooks must show all output). Grading: 80 report, 20 presentation.

---

## 2. Introduction

**Problem.** Predict whether the home team wins an NBA game, using only information available before tip-off. This is hard: upsets are common, and a team's strength changes over a season with injuries, rest and schedule. Sports analytics teams and betting markets care about the same question.

**Input and output (one sentence).** The input to our models is a set of pre-game features for each matchup: home-minus-away differences in recent and season-long advanced stats (offensive/defensive/net rating, pace, shooting efficiency, turnovers, rebounding, free-throw rate), Elo team ratings, win % so far, rest days, back-to-backs, road-trip length, and player availability. We then use logistic regression, a random forest, and a neural network (multi-layer perceptron) to output the **probability that the home team wins**.

**Motivation and hook.** The dataset updates daily, so after training on past seasons we test the model **live** on 2026-27 games before they are played.

---

## 3. Related work

| Source | What they did | How we compare | When we found it |
|---|---|---|---|
| FiveThirtyEight, "How We Calculate NBA Elo Ratings" (fivethirtyeight.com/features/how-we-calculate-nba-elo-ratings) | Elo rating system for NBA teams: ratings updated after every game, K = 20, home-court bonus, ratings partly reset each offseason | We **replicated** their Elo setup (K = 20, 100-point home bonus, 25% pull toward the mean each summer, margin-of-victory multiplier) and use it both as a baseline and as a feature | Before building (used to design the Elo feature) |
| Loeffelholz, Bednar & Bauer (2009), "Predicting NBA Games Using Neural Networks," *Journal of Quantitative Analysis in Sports* 5(1). DOI 10.2202/1559-0410.1156 | Several neural network types trained on team stats from 620 games of one season; reported about 74% accuracy, beating expert picks (about 69%) | We use far more data (about 11,000 training games plus 25 seasons for exploration), a strict time-based split, and a live test. Our MLP did not beat logistic regression; with this much noise, model type matters less than features | After building (during write-up) |
| Harris & Roebber (2019), "NBA team home advantage: Identifying key factors using an artificial neural network," *PLOS ONE* (PMC6668839) | Studied NBA home advantage; found it is largely explained by shot types and that this partly explains its decline over time | Our data shows the same decline (about 60% home wins in the 2000s, about 54-55% now). We treat it as a **distribution shift** and fix it with recency weighting | After building (during write-up) |

**Placeholder:** if you want a fourth source, add one you have read. Don't cite anything you haven't checked.

---

## 4. Dataset, insights and visualizations

**Source:** Eoin Moore, "Historical NBA Data and Player Box Scores," Kaggle, updated daily. https://www.kaggle.com/datasets/eoinamoore/historical-nba-data-and-player-box-scores

**Files used:**

| File | Used for |
|---|---|
| `Games.csv` | one row per game: date, teams, score, game type. The winner is the label |
| `TeamStatisticsExtended.csv` | per-team advanced stats per game (ratings, pace, four factors) → rolling features |
| `PlayerStatistics.csv` | per-player minutes and points per game → player availability features |
| `LeagueSchedule26_27.csv` | upcoming games for live predictions |

**Size:**
- 33,772 completed games from Oct 31, 2000 to Dec 2, 2026 (regular season, playoffs, play-in and NBA Cup games; preseason and All-Star games removed).
- After dropping each team's first 3 games of every season (not enough history for rolling stats): 32,324 games.
- Final split, by season (no random splitting, because this is time-series data):

| Split | Seasons | Games |
|---|---|---|
| Train | 2015-16 to 2023-24 (recent seasons weighted more) | 11,075 |
| Validation | 2024-25 | 1,273 |
| Test | 2025-26 | 1,274 |
| Live | 2026-27 so far | 274 (and growing) |

Seasons from 2000-01 on are used for exploration and were tried in training. Starting in 2015 with recency weighting scored best on validation.

**Preprocessing:**
- Every feature uses only games completed **before** the game being predicted. Rolling stats are shifted by one game, and notebook 01 shows a check that proves it.
- The raw `seasonWins`/`seasonLosses` columns were **not** used, because they include the current game's result (leakage).
- Each feature is turned into a home-minus-away difference.
- Features are standardized (z-scored) for logistic regression and the neural network.
- Rest days are capped at 7.
- Data fixes:
  - Most player rows in 2021-22 have no team ID, so the ID is recovered by matching team names.
  - Undecided NBA Cup knockout games in the schedule are dropped.

**Features (28 in the final model):**

| Group | Features |
|---|---|
| Recent form (last 5 games) | offensive, defensive and net rating; pace; effective FG%; turnover %; offensive rebound %; free-throw rate |
| Season to date | the same 8 stats averaged over the season so far |
| Team strength | win % so far; Elo rating difference |
| Schedule | rest-day difference; home and away back-to-back flags; road games in a row (home and away); games played in the last 7 days; playoff flag |
| Player availability | usual minutes missing, top-3 players missing, and share of usual points missing, based on who missed the team's previous game |

**Example rows (2025-26):**

| Date | Away @ Home | Elo diff | Net rating diff (last 5) | Away on B2B | Missing minutes diff | Home won |
|---|---|---|---|---|---|---|
| Dec 6, 2025 | Clippers @ Timberwolves | +140 | +7.0 | yes | -22.3 | yes |
| Dec 6, 2025 | Kings @ Heat | +182 | +10.1 | no | +3.1 | no (upset) |
| Dec 6, 2025 | Rockets @ Mavericks | -237 | -15.2 | yes | +4.4 | yes (upset) |
| Dec 7, 2025 | Celtics @ Raptors | -126 | -26.7 | no | +15.7 | no |

**Visual insights (charts in `figures/`):**

| Figure | Takeaway |
|---|---|
| `02_1_home_win_rate_by_season.png` | Home teams won about 60% in the 2000s but only 54-55% recently (low point 54.4% in 2020-21, the no-fans COVID season). Training on old seasons over-predicts home wins |
| `02_2_rest_difference.png` | More rest than the opponent helps: home win rate goes from 53% (3+ days less rest) to 63% (2 days more) |
| `02_3_back_to_backs.png` | Home team on a back-to-back: 51.8% home wins. Away team on a back-to-back: 63.1%. Neither: 58.2% |
| `02_4_road_trips_and_back_to_backs.png` | Back-to-backs cost away teams 3-6 points of win %, but trip length alone barely matters (no interaction) |
| `02_5_elo_and_net_rating_vs_win_rate.png` | Win rate rises smoothly with Elo difference and recent net rating difference. Elo slightly overrates home teams |
| `02_6_feature_correlations.png` | Elo (+0.36), season net rating (+0.34) and win % (+0.30) correlate most with the result; season-long averages beat last-5-game averages |
| `07_1_missing_top_players_vs_win_rate.png` | When the away team is missing 2+ of its top-3 players, home teams win 67%; when the home team is, only 42% (using who actually sat out) |

---

## 5. Methods

**Baselines:**
1. **Always pick home.** Predicts the training home win rate for every game.
2. **Better record.** Picks the team with the higher win % so far (ties go home).
3. **Elo alone** (extra reference). Win probability from the Elo formula: `1 / (1 + 10^(-(elo_home + 100 - elo_away)/400))`.

**Models:**
- **Logistic regression.** A linear model on standardized features, passed through a sigmoid to give a probability. It's interpretable (coefficients) and well calibrated. L2-regularized, strength `C`.
- **Random forest.** Many decision trees, each trained on a bootstrap sample and choosing each split from a random subset of features; the probabilities are averaged. It can capture interactions and non-linear effects.
- **Neural network (MLP).** Fully connected layers with ReLU activations and a sigmoid output, trained with Adam. It uses early stopping (10% of training data held out) and an L2 penalty `alpha`.
- **Ensemble.** The plain average of the three models' probabilities.

**Training details:**
- **Recency weights.** Training games are weighted by 0.5^((2023 - season)/4), so a season 4 years older counts half as much. This corrects for the declining home advantage.
- **Elo setup (replicated from FiveThirtyEight):**
  - K = 20, home bonus 100.
  - Margin-of-victory multiplier ((MOV + 3)^0.8 / (7.5 + 0.006 × Elo difference)).
  - Ratings pulled 25% toward 1500 between seasons, computed over all history since 1946.
- **Player availability.**
  - A player's "usual minutes" is his average over the team's last 10 games while on the roster.
  - "Missing" means a rostered player who logged 0 minutes in the team's previous game.
  - A hindsight "oracle" version, using who actually sat out the game itself, is used only as an upper bound and never for predictions.

---

## 6. Experiments, results, discussion

**Metrics and why:**
- **Accuracy:** the headline metric. The classes are only mildly imbalanced (55% home wins), so accuracy isn't misleading, and it's the easiest to explain.
- **Log loss (primary for model selection)** and **Brier score:** measure how good the **probabilities** are, not just the picks. A model that says 51% and one that says 90% make the same pick, but only probability metrics reward getting the confidence right. Lower is better.
- **AUC:** how well the model ranks games.
- **Precision/recall/F1:** reported per class (home win, away win).
- **Calibration plots:** check whether "70%" really means 70%.

**Hyperparameter selection:**
- Everything was chosen on the 2024-25 **validation** season, and the 2025-26 test season was evaluated once at the end.
- **No k-fold cross-validation:** random folds would put future games into training (leakage). A forward time-based holdout mirrors real use: train on the past, predict the future.
- Choices made:
  - Feature set: tried form only, + season averages, + Elo, all, + availability. **All + availability** won.
  - Rolling window: 5, 10, 20 games. **5** won, though the differences were tiny.
  - Training start (2000/2005/2010/2015) × recency half-life (1/2/4/8/none): **2015, half-life 4**.
  - Logistic regression C (0.001 to 10): **10**. Validation log loss was nearly flat from 0.01 up.
  - Random forest, 18 combinations: max_depth ∈ {6, 10, 14}, min_samples_leaf ∈ {20, 50, 100}, max_features ∈ {sqrt, 0.5}. Chosen: **depth 10, leaf 20, sqrt**, with 300 trees.
  - MLP, 12 combinations: hidden layers ∈ {(16), (64, 32), (128, 64)}, alpha ∈ {0.001, 0.01, 0.1, 1.0}. Chosen: **(128, 64), alpha 1.0**. Strong regularization was needed because the data is very noisy.
  - Live model: the best validation log loss was **logistic regression**.

**Main results (2025-26 test season, 1,274 games); figure `04_1_model_comparison_test.png`:**

| Model | Val accuracy | Test accuracy | Test log loss | Test Brier | Test AUC |
|---|---|---|---|---|---|
| Always pick home | 54.8% | 55.3% | 0.688 | 0.247 | 0.500 |
| Better record | 64.6% | 67.2% | n/a (hard pick) | n/a | n/a |
| Elo alone | 64.7% | 67.8% | 0.610 | 0.210 | 0.735 |
| Logistic regression (first version) | 65.9% | 68.2% | 0.606 | 0.209 | n/a |
| **Logistic regression (final)** | **67.5%** | **69.2%** | **0.594** | **0.204** | **0.742** |
| Random forest | 66.0% | 69.1% | 0.596 | 0.204 | 0.744 |
| Neural network | 66.7% | 69.8% | 0.594 | 0.203 | 0.746 |
| Ensemble (average) | 66.5% | 69.2% | 0.593 | 0.203 | 0.746 |

**Discussion:**
- Every model clearly beats always-home (+14 points) and edges out Elo alone.
- The four models are **statistically tied**: with about 1,270 test games, accuracy has a margin of error of about ±2.5 points. We use logistic regression because it won on validation and is the simplest and most interpretable.
- Averaging the models (the ensemble) didn't help much, because they agree on 92% of games, and when logistic regression and the random forest disagree, each is right about half the time.
- Why the models tie: the signal is mostly one dimension, team strength, so a linear model already captures it, and the remaining error is game-to-game randomness that no model can learn.

**Precision and recall (test); confusion matrix `04_2_confusion_matrix_logreg.png`:**

| Model | Home precision | Home recall | Home F1 | Away precision | Away recall | Away F1 | Share picked home |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.697 | 0.786 | 0.739 | 0.685 | 0.576 | 0.626 | 62% |
| Random forest | 0.689 | 0.804 | 0.742 | 0.694 | 0.550 | 0.614 | 65% |
| Neural network | 0.708 | 0.772 | 0.739 | 0.682 | 0.606 | 0.642 | 60% |

Confusion matrix (logistic regression): 554 correct home picks, 328 correct away picks, 241 games picked home that the away team won, and 151 games picked away that the home team won. The models pick the home team more often (62%) than home teams actually win (55%), so away wins have lower recall. That is expected when the favorite is usually the home team.

**Improvement 1: fixing the home bias.** Figure `03_1_calibration_original_vs_improved.png`.
- The first model, trained on 2000-2023 with equal weights, over-predicted home wins by +3.0 points on test.
- With recency weighting and the new features, the over-prediction fell to +0.9 points.
- Test log loss improved from 0.606 to 0.594, and accuracy rose from 68.2% to 69.2%.

**Improvement 2: player availability (notebook 07).**

| Logistic regression, test | Accuracy | Log loss |
|---|---|---|
| Without availability | 68.8% | 0.598 |
| + lagged availability (who missed the previous game) | 69.2% | 0.594 |
| + oracle availability (who actually sat out; hindsight upper bound) | 68.8% | 0.592 |

- **The log loss gain is real.** In a paired bootstrap with 2,000 resamples, the 95% interval for the log loss gain is +0.001 to +0.007, all above zero.
- **The accuracy gain may be noise.** Its interval is -0.6 to +1.5 points, which includes zero.
- **Even perfect injury knowledge adds little.** The oracle only adds about +0.0066 log loss versus +0.0042 for the lagged version.

**Calibration:**
- Figures `04_3_calibration_three_models.png` and `05_1_accuracy_by_confidence.png`.
- Picks with 50-55% confidence are right 57% of the time; picks with 80%+ confidence are right 84% of the time. The model's probabilities are trustworthy.

**Feature importance:** `03_2_logreg_coefficients.png` and `04_4_rf_permutation_importance.png`.
- Elo is by far the most important feature, followed by season net rating and win %.
- Logistic regression coefficients must be read as groups, because the features overlap: net rating is offensive minus defensive rating.
- The proposal's hypothesis that rest matters more after long road trips was **not supported**: neither model found that interaction.

**Live test (2026-27).** Figure `06_1_live_cumulative_accuracy.png`.
- **Already-played games:** on 274 games, the final model (trained only through 2025-26) is at **66.8%**, versus 64.6% for Elo alone and 52.2% for always home. This is a retroactive check, but it's still valid: the model never saw these seasons and every feature is pre-game.
- **Advance predictions:** these are logged daily in `predictions/live_log.csv`, starting Dec 3, 2026. As of Dec 8 (games Dec 3-7): **11 of 18 correct (61.1%)**, versus 50.0% for always home; log loss 0.608, Brier 0.212. Far too few games to judge. Refresh before presenting (run `.venv/bin/python -m src.live` and check "Live results so far").

---

## 7. Failure analysis (where the model is wrong)

**Close games:**
- 39% of wrong picks were games decided by 6 points or fewer, versus 28% of all games.
- Figure `05_3_accuracy_by_final_margin.png`.

**Season phase:**
- Accuracy dips in games 16-40 of the season (65%) and in the playoffs (66%), where opponents are evenly matched.
- Figure `05_2_accuracy_by_season_phase.png`.

**Back-to-backs in 2025-26:**
- When the away team was on a back-to-back, the model expected 60% home wins, but only 53% happened.
- The penalty learned from past seasons was too big for this season.

**Biggest upsets** (most confident wrong picks):

| Date | Game | Model picked (confidence) | Score |
|---|---|---|---|
| Feb 5, 2026 | Wizards @ Pistons | Pistons (89.7%) | Wizards won 126-117 |
| Jan 23, 2026 | Pacers @ Thunder | Thunder (88.7%) | Pacers won 117-114 |
| Dec 27, 2025 | Jazz @ Spurs | Spurs (88.4%) | Jazz won 127-114 |
| Nov 21, 2025 | Nets @ Celtics | Celtics (88.0%) | Nets won 113-105 |

**Injuries explain some upsets, not most.** When a confident (75%+) pick was wrong, the favorite was missing a top-3 player 36% of the time, compared with 23% when the pick was right. In 55% of confident misses, neither team was missing a top-3 player.

**Teams misjudged all season** (figure `05_4_team_bias.png`):
- The model **overrated** the Grizzlies (+12.8 points), Pacers (+11.1) and Bucks (+9.3), all teams that were good the year before and then fell off.
- It **underrated** the Spurs and 76ers (-8.0 each).
- Adding availability didn't fix this. The likely cause is Elo carrying last season's rating forward.

---

## 8. Challenges (the presentation must cover these)

1. **Avoiding data leakage.** We had to make sure every feature uses only past games. A tempting column (`seasonWins`) silently includes the game's own result.
2. **Distribution shift.** Home-court advantage shrank over 25 years, so the first model was biased toward home teams. We solved it with recency weighting, chosen on validation.
3. **Data quality.**
   - Player rows for 2021-22 were missing team IDs, which silently dropped a whole season from the availability features until we matched by team name.
   - The schedule lists NBA Cup knockout games with undecided teams.
   - About 10% of team-games are missing offensive rebound %.
4. **Model selection with tiny differences.** Models differ by tenths of a point, so we used log loss on a separate validation season and a bootstrap to check whether gains were real.
5. **Interpreting features that overlap.** Net rating, offensive rating, Elo and win % overlap heavily, so individual logistic regression coefficients can have surprising signs.
6. **Live evaluation.** We built a logging system so predictions are recorded before tip-off and scored fairly afterward.

---

## 9. Conclusion and future work

**Summary:**
- **Accuracy:** about 69% on the 2025-26 test season, versus 55% for always picking home and 68% for Elo alone.
- **Probabilities:** well calibrated.
- **Model type:** all three are statistically tied. Logistic regression is used because it's the simplest and won on validation.
- **What mattered most:** good features (Elo, season-long ratings) and handling the shrinking home advantage, not model complexity.
- **Availability:** player availability helps a little, and even perfect injury knowledge would add little.
- **The ceiling:** single NBA games are close to a coin flip once team strength is accounted for.

**Why some approaches worked better:**
- **Logistic regression and the MLP:** they did slightly better on probabilities because the signal is mostly linear in team strength.
- **Random forest:** it ignored small binary effects like back-to-backs, because it splits on a random subset of features.
- **Ensembling:** it couldn't help much, because the models make the same mistakes.

**Future work:**
- Compare against betting-market odds, the real benchmark (not in this dataset).
- Adjust preseason ratings for offseason roster changes (fixes the overrated-team problem).
- Use real pre-game injury reports and confirmed starting lineups.
- Try player-level models (team strength as the sum of who is playing).
- Use gradient boosting.
- Predict point spreads instead of just winners.

---

## 10. Contributions

**TODO: fill in before presenting.** The proposal planned for one person to lead the data side (loading, features, exploration, baselines) and the other the modeling side (training, tuning, error analysis), with the live evaluation, report and presentation shared.

- Christian Marinas: TODO
- Wade Weston: TODO

---

## 11. Suggested slide outline (about 15 slides)

| # | Slide | Figure |
|---|---|---|
| 1 | Title: NBA Game Outcome Prediction, names, course | none |
| 2 | Problem and motivation; input and output sentence | none |
| 3 | Related work (3 sources) | none |
| 4 | Dataset and time-based split | split table |
| 5 | Features (5 groups); leakage prevention | features table |
| 6 | Insight: home advantage is shrinking | `02_1` |
| 7 | Insight: team strength dominates; rest and back-to-backs are small | `02_5` or `02_6`, `02_3` |
| 8 | Methods: baselines + 3 models + ensemble | none |
| 9 | Metrics, hyperparameter tuning on validation, why no k-fold CV | none |
| 10 | Results: model comparison | `04_1` + results table |
| 11 | Precision/recall and confusion matrix | `04_2` |
| 12 | Improvements: recency fix (calibration) and player availability | `03_1`, `07_1` |
| 13 | Where it fails: close games, upsets, team bias | `05_3`, `05_4`, upset table |
| 14 | Live 2026-27 test | `06_1` |
| 15 | Challenges | none |
| 16 | Conclusion, future work, contributions | none |
