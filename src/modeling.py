"""Shared modeling helpers: data loading, metrics, recency weights, model builders."""

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import DATA_DIR, PROJECT_ROOT, WINDOWS, feature_set

MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_PATH = MODELS_DIR / "config.json"


def all_model_columns():
    cols = set()
    for w in WINDOWS:
        cols.update(feature_set("full", w))
    return sorted(cols)


def load_model_data():
    """Completed games from notebook 01, minus each team's first 3 games of a season.

    The same rows are kept for every feature set and window, so experiments are
    compared on identical games.
    """
    df = pd.read_parquet(DATA_DIR / "games_features.parquet")
    return df.dropna(subset=all_model_columns()).sort_values("gameDate").reset_index(drop=True)


def metrics(y_true, p_home):
    """Accuracy, log loss, Brier score and AUC for home-win probabilities."""
    y = np.asarray(y_true).astype(int)
    p = np.clip(np.asarray(p_home, dtype=float), 1e-6, 1 - 1e-6)
    return {"accuracy": accuracy_score(y, p >= 0.5),
            "log_loss": log_loss(y, p, labels=[0, 1]),
            "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "mean_pred": p.mean(),
            "actual_rate": y.mean(),
            "n": len(y)}


def recency_weights(seasons, half_life=None, last_season=2023):
    """Sample weights that halve every `half_life` seasons back. None = equal weights."""
    if half_life is None:
        return np.ones(len(seasons))
    return 0.5 ** ((last_season - np.asarray(seasons)) / half_life)


def make_logreg(C=1.0):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))


def make_rf(**params):
    defaults = dict(n_estimators=300, n_jobs=-1, random_state=0)
    return RandomForestClassifier(**{**defaults, **params})


def make_mlp(hidden=(64, 32), alpha=1e-3):
    return make_pipeline(StandardScaler(), MLPClassifier(
        hidden_layer_sizes=hidden, alpha=alpha, early_stopping=True,
        validation_fraction=0.1, n_iter_no_change=15, max_iter=500, random_state=0))


def fit(model, X, y, sample_weight=None):
    """Fit a model or pipeline, passing sample weights to the final estimator."""
    if sample_weight is None:
        return model.fit(X, y)
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": sample_weight})
    return model.fit(X, y, sample_weight=sample_weight)


def save_config(cfg):
    MODELS_DIR.mkdir(exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2))


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError("models/config.json not found: run notebooks/03_baselines_logreg.ipynb first.")
    return json.loads(CONFIG_PATH.read_text())


class AverageEnsemble:
    """Averages the home-win probabilities of already-configured models."""

    def __init__(self, models):
        self.models = models

    def fit(self, X, y, sample_weight=None):
        for m in self.models:
            fit(m, X, y, sample_weight)
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)
