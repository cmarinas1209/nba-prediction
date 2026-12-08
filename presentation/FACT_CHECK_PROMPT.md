# Fact-check prompt: NBA Game Outcome Prediction (CSC 4505)

Paste everything below the line into a new chat, then attach or paste the presentation script and/or slide deck after it.

---

You are fact-checking a class presentation (slides and a spoken script) about an NBA game prediction project. Below is a
list of verified facts taken directly from the project's notebook outputs and data files. Treat this list as the
ground truth.

**Your task:** go through the script and slides claim by claim. For every number, name, date, setting or method
description, compare it with the facts below and report:

1. **Contradictions:** the presentation states something that conflicts with a fact below. Quote the presentation, quote the fact, give the fix.
2. **Overclaims:** wording that is stronger than the facts support (e.g. calling a difference significant when the facts say it is within noise, calling after-the-fact predictions "live").
3. **Unverifiable claims:** specific claims that this list does not cover (e.g. details of outside papers). List them separately so they can be checked by hand; do not mark them wrong.
4. **Rounding:** treat a number as correct if it matches the fact after normal rounding (e.g. 0.6748 = 67.5%). Do not flag rounding.

Output a table: `Slide/script location | Presentation says | Fact | Verdict (OK / Contradiction / Overclaim / Unverifiable) | Suggested fix`.
List only problems in the table, then a one-line count of claims checked as OK. Do not rewrite the presentation.

## A. Project and data

- A1. Two students: Christian Marinas and Wade Weston. Course: CSC 4505.
- A2. Task: predict the probability that the **home team** wins an NBA game, using only information available before tip-off.
- A3. Data: Eoin Moore, "Historical NBA Data and Player Box Scores," Kaggle, updated daily. Downloaded with `kagglehub`.
- A4. Game types kept: Regular Season, Playoffs, Play-in, NBA Cup. Excluded: Preseason and All-Star.
- A5. 33,772 completed games, first game Oct 31, 2000, last game Dec 2, 2026 (the notebooks' data snapshot was taken Dec 3, 2026).
- A6. 1,448 games are dropped, almost all because a team had played fewer than 3 games that season (rolling stats need at least 3 earlier games), leaving 32,324 games. Every split uses this rule.
- A7. 2019-20 has only 979 games (COVID-shortened). 2020-21 was mostly played without fans.
- A8. Season naming: "2024" means 2024-25.

## B. Splits (after the 3-game filter)

- B1. Train: 2015-16 to 2023-24, 11,075 games (the full 2000-2023 range has 29,503; the chosen setup trains from 2015).
- B2. Validation: 2024-25, 1,273 games, home win rate 54.8%. All model choices were made here.
- B3. Test: 2025-26, 1,274 games, home win rate 55.3%. Evaluated once at the end.
- B4. 2026-27 (through Dec 2): 274 games, home win rate 52.2%. (Before the filter: 322 games, home win rate 51.6%.)
- B5. No k-fold cross-validation: random folds would put future games in training. Splits are forward in time.
- B6. The model used for 2026-27 (`live_model.joblib`) was **refit on all seasons from 2015-16 through 2025-26** after test evaluation, with recency weights centred on 2025-26. The train/val/test numbers come from the model trained through 2023-24.

## C. Features (28 in the final model)

- C1. All features are home-minus-away differences (`diff_*`) except the back-to-back flags, road-streak counts and playoff flag, which are given separately for home and away.
- C2. Recent form, last **5** games (8 stats): offensive rating, defensive rating, net rating, pace, effective FG%, turnover %, offensive rebound %, free-throw attempt rate. Window 5 was chosen on validation over 10 and 20.
- C3. Season to date: the same 8 stats averaged over the season so far.
- C4. Team strength: win % so far; Elo difference.
- C5. Schedule: rest-day difference (each team's rest capped at 7 days); home back-to-back flag; away back-to-back flag; home and away road games in a row; difference in games played in the last 7 days; playoff flag (Playoffs and Play-in count as playoff games).
- C6. Player availability (3 features, "lagged"): usual minutes missing, number of the team's top-3 players missing, share of usual points missing, all based on **who sat out the team's previous game**. "Usual" = player's average over the team's previous 10 games. Known before tip-off.
- C7. "Oracle" availability uses who actually sat out the game itself (hindsight). It is only an upper-bound experiment and is **never** used by the live model.
- C8. Leakage rules: every feature uses only games completed before the game being predicted (rolling values are shifted by one game). The raw `seasonWins`/`seasonLosses` columns are not used because they include the current game's result.
- C9. Data quirks handled: 2021-22 player rows mostly lacked team IDs (recovered by matching team names); NBA Cup knockout games without decided teams are dropped from the schedule; offensive rebound % is missing for about 10% of team-games.

## D. Elo

- D1. Elo is computed from scratch from the game results in the dataset, using FiveThirtyEight's NBA Elo formula. FiveThirtyEight's published ratings are **not** used.
- D2. Settings: start 1500, K = 20, home-court bonus +100 Elo points, ratings pulled 25% back toward 1500 between seasons, margin-of-victory multiplier ((margin + 3)^0.8) / (7.5 + 0.006 × winner's Elo edge). (FiveThirtyEight reverts toward 1505; otherwise the same.)
- D3. Elo win probability (the "Elo alone" baseline): 1 / (1 + 10^(−(Elo_home + 100 − Elo_away) / 400)).
- D4. Elo is built from 2000-01 onward, so ratings are warmed up before the training seasons.
- D5. The model does not use FiveThirtyEight's later player-based RAPTOR ratings.

## E. Exploratory findings (2000-01 to 2025-26, 33,450 games)

- E1. Home win rate: 59.7% in 2000-01, low point 54.4% in 2020-21, 55.5% in 2025-26. 2000s average about 60.6%; 2021-22 to 2025-26 average about 55.5%.
- E2. Correlation with the home team winning: Elo difference +0.36, season net rating difference +0.34, win % difference +0.30.
- E3. Home win rate by back-to-back situation: home team on a back-to-back 51.8% (2,543 games); both 58.9% (2,250); neither 58.2% (22,066); away team on a back-to-back 63.1% (6,591).
- E4. Home win rate by rest difference (home minus away, capped at ±3): −3: 53.1%, 0: 58.1%, +2: 62.9%.
- E5. Road-trip length alone barely matters, and there is no interaction between road-trip length and back-to-backs (the proposal's rest × road-trip hypothesis was not supported). In the models, the away team being on a back-to-back raises the home win probability by about 6.4-6.5 points (logistic regression) or 0.7-0.9 points (random forest), the same at every road-trip length.

## F. Model selection (all on 2024-25 validation, by log loss)

- F1. Feature sets tried (validation log loss): form 0.6144, form+season 0.6097, form+elo 0.6104, full 0.6085, full+avail 0.6027 (chosen).
- F2. Rolling window: 5 (0.6021, chosen), 10 (0.6027), 20 (0.6026).
- F3. Training start × recency half-life grid: starts 2000/2005/2010/2015 × half-lives 1/2/4/8/none. Chosen: **start 2015, half-life 4 seasons** (val log loss 0.6004). Weights halve every 4 seasons back from 2023-24 (2023-24 = 1.0, 2019-20 = 0.5, 2015-16 = 0.25).
- F4. Why recency weighting: home win rate in the training data (59.0% across 2000-2023) is higher than today's (about 55%), so the unweighted model over-predicted home wins. With features fixed, validation home bias went from +3.3 points (2000 start, no weighting) to +1.4 points (2015, half-life 4).
- F5. Logistic regression: StandardScaler + L2 logistic regression, C chosen from {0.001, 0.01, 0.1, 1, 10}: **C = 10** (C = 1 and 10 tie at 0.6004).
- F6. Random forest: 18 settings tried; chosen max_depth 10, min_samples_leaf 20, max_features "sqrt", 300 trees.
- F7. Neural network (MLP): 12 settings tried; chosen hidden layers (128, 64), alpha (L2) 1.0, ReLU, Adam, early stopping on 10% held out.
- F8. Ensemble: plain average of the three models' probabilities.
- F9. Validation log loss: logistic regression 0.6004, ensemble 0.6026, neural network 0.6032, random forest 0.6084 → **logistic regression chosen** as the live model.
- F10. Logistic regression intercept 0.302 log-odds = 57.5% home win probability for two equal teams.
- F11. Model coefficients overlap (net rating = offensive − defensive rating; Elo, win % and season net rating all measure strength), so individual coefficients can have surprising signs.

## G. Results: validation and test (2025-26)

Accuracy (val / test), then **test** log loss, Brier, AUC:

| Model | Val acc | Test acc | Test log loss | Test Brier | Test AUC |
|---|---|---|---|---|---|
| Always pick home | 54.8% | 55.3% | 0.688 | 0.247 | 0.500 |
| Better record | 64.6% | 67.2% | n/a | n/a | n/a |
| Elo alone | 64.7% | 67.8% | 0.610 | 0.210 | 0.735 |
| Logistic regression (final) | 67.5% | 69.2% | 0.594 | 0.204 | 0.742 |
| Random forest | 66.0% | 69.1% | 0.596 | 0.204 | 0.744 |
| Neural network | 66.7% | 69.8% | 0.594 | 0.203 | 0.746 |
| Ensemble (average) | 66.5% | 69.2% | 0.593 | 0.203 | 0.746 |

- G1. "Always pick home" predicts one constant home win probability for every game (the training home win rate; 0.570 in the model comparison); "Better record" picks the team with the higher win % so far, ties to home (hard picks, so no log loss).
- G2. Logistic regression is +13.9 points of accuracy over always-home on test.
- G3. Margin of error for accuracy on ~1,274 test games: about ±2.5 points (95%). The four models are statistically tied.
- G4. Logistic regression and random forest pick the same winner in 91.8% of test games (disagree on 104 of 1,274); in those 104, logistic regression is right 51.0%, random forest 49.0%. Pairwise agreement: LR–RF 91.8%, LR–NN 94.9%, RF–NN 93.5%; all three agree on 90.1%.
- G5. Home bias on test (mean predicted − actual home rate): logistic regression +0.9 pts, random forest +1.3, neural network +0.8, ensemble +1.0, Elo alone +6.8.
- G6. Logistic regression confusion matrix, test: actual home win → predicted home 554, predicted away 151; actual away win → predicted home 241, predicted away 328. It picked home in 62.4% of games; home teams won 55.3%.
- G7. Precision / recall / F1 on test:

| Model | Home P | Home R | Home F1 | Away P | Away R | Away F1 | Picked home |
|---|---|---|---|---|---|---|---|
| Logistic regression | 0.697 | 0.786 | 0.739 | 0.685 | 0.576 | 0.626 | 62.4% |
| Random forest | 0.689 | 0.804 | 0.742 | 0.694 | 0.550 | 0.614 | 64.6% |
| Neural network | 0.708 | 0.772 | 0.739 | 0.682 | 0.606 | 0.642 | 60.3% |

## H. The two improvements (logistic regression, test 2025-26)

- H1. Original model (form features, window 10, trained 2000-2023 with equal weights, C = 1) vs. improved model: home over-prediction +3.0 → +0.9 points; log loss 0.606 → 0.594; accuracy 68.2% → 69.2%. The improvement combines recency weighting **and** the new features.
- H2. Player availability, logistic regression, test: without availability 68.8% / log loss 0.598; + lagged (previous game) 69.2% / 0.594; + oracle (hindsight) 68.8% / 0.592.
- H3. Bootstrap 95% CIs for adding lagged availability to logistic regression (test): log loss gain +0.0010 to +0.0072 (real); accuracy gain −0.6 to +1.5 points (could be noise).
- H4. At least one team is missing a top-3 player (oracle) in 33% of games. Average usual minutes missing per team: lagged 28.9, oracle 32.9.

## I. Error analysis (logistic regression, test 2025-26)

- I1. Accuracy by final margin: 1-3 pts 58.2% (182 games); 4-6 57.5% (179); 7-10 66.4% (238); 11-15 68.9% (235); 16+ 80.2% (440). 39% of wrong picks were games decided by 6 points or fewer (vs. 28% of all games).
- I2. Accuracy by confidence: 50-55% → 56.5% (232 games); 55-60% → 59.6% (188); 60-65% → 68.4% (193); 65-70% → 67.9% (159); 70-80% → 76.6% (312); 80%+ → 84.2% (190).
- I3. By season phase: games 4-15 67.9% (184); games 16-40 65.2% (379); games 41-82 72.6% (620); playoffs 65.9% (91).
- I4. Away team on a back-to-back (220 games): model expected 60.1% home wins, actual 53.2%. Home on a back-to-back (211): expected 52.4%, actual 50.7%.
- I5. Most confident wrong picks: Feb 5, 2026 Wizards @ Pistons, picked Pistons 89.7%, Wizards won 126-117; Jan 23, 2026 Pacers @ Thunder, Thunder 88.7%, Pacers won 117-114; Dec 27, 2025 Jazz @ Spurs, Spurs 88.4%, Jazz won 127-114; Nov 21, 2025 Nets @ Celtics, Celtics 88.0%, Nets won 113-105.
- I6. Team bias (average predicted win % minus actual win %): most overrated Grizzlies +12.8, Pacers +11.1, Bucks +9.3, Bulls +8.6; most underrated Spurs −8.0, 76ers −8.0, Knicks −7.0, Lakers −6.6.

## J. 2026-27 season

Two separate things. Do not mix them up.

**J-a. After-the-fact check (notebook 06):** the live model scored on 2026-27 games already played when the data was downloaded on Dec 3. These are genuine out-of-sample predictions (the model never saw 2026-27 and every feature is pre-game), but they were **not written down before the games**, so they are not "live" predictions.

- J1. Through Dec 2, 2026, 274 games (3-game filter applied): logistic regression 66.8% (log loss 0.626, Brier 0.216); Elo alone 64.6% (0.653, 0.229); always home 52.2% (0.694, 0.250).
- J2. On all 322 games through Dec 2 (no filter): logistic regression 64.6%, Elo 63.4%, always home 51.6%. On the 48 filtered-out early games: logistic regression 52.1%, Elo 56.2%.
- J3. Logistic regression vs. Elo is **not** a significant difference: ±5.6 points margin of error at 274 games; paired (McNemar) test p ≈ 0.35 (of the 28 games where they disagree, logistic regression was right in 17, Elo in 11).
- J4. With newer data (through Dec 5, 2026): 281 filtered games, logistic regression 66.9%, Elo 64.4%, always home 52.0%. (Only valid if the presentation says "through Dec 5"; the slides use Dec 2.)

**J-b. Live log (`predictions/live_log.csv`):** predictions written down before tip-off.

- J5. Logging started **Dec 3, 2026**. A game's prediction is refreshed on each run until tip-off, then frozen. Only predictions made before tip-off are scored. Times are US Eastern.
- J6. Scored as of Dec 8, 2026 (games Dec 3-7): **18 games, 11 correct (61.1%)**, always-home 50.0%, log loss 0.608, Brier 0.212. 18 games is far too few to draw conclusions.
  - Dec 3-5 (5 of 7 right): right on Heat over Wizards, Cavaliers over Bulls, Trail Blazers over Jazz, Hawks over 76ers, Spurs over Mavericks; wrong on Pistons (54%) losing to Celtics and Trail Blazers (65%) losing to Grizzlies.
  - Dec 6 (4 of 7 right): right on Rockets over Suns, Jazz over Bucks, Timberwolves over Clippers, Nuggets over Kings; wrong on Cavaliers (54%) losing to Magic, Knicks (77%) losing to Wizards, Thunder (52%) losing to Lakers.
  - Dec 7 (2 of 4 right): right on Raptors (63%) over Hornets 117-111, Warriors winning at Pelicans (Pelicans 45%); wrong on Pacers (36%) beating Heat, Bulls (66%) losing to Nets.
- J7. Games from Dec 8 on are logged but not yet scored. If the presentation states a larger live count dated after Dec 8, it cannot be checked against this list (mark Unverifiable, not wrong).

## K. Wording rules to enforce

- K1. Never call the 274-game (or 281-game) result "live" or "predicted before the games"; call it "out-of-sample" or "2026-27 so far". Only the live log (J5-J6) is "live".
- K2. Never say logistic regression "beats" the other models or Elo by a meaningful margin; it is tied with the other models on test and the 2026-27 gap over Elo is not significant. It clearly beats always-home.
- K3. "Replicated FiveThirtyEight's setup" is acceptable; "used FiveThirtyEight's ratings" is wrong.
- K4. "Dropped each team's first 3 games" is an acceptable simplification of A6.
- K5. Any slide that says "trained on 2015-16 to 2023-24" is correct for model selection, but the 2026-27 model was refit through 2025-26 (B6).
