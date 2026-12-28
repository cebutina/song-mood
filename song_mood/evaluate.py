"""Predict whole songs and score the predictions."""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score

from song_mood.config import MOODS, NEUTRAL
from song_mood.labels import mood_from_ratings
from song_mood.pieces import all_pieces

SCORES = ["valence_r2", "arousal_r2", "accuracy", "macro_f1", "clear_macro_f1"]
CLEAR = 0.5   # a song is "clear" if both ratings are at least this far from neutral


@torch.no_grad()
def predict_songs(model, mels, batch_size=32):
    """Average the predictions of all pieces in each song. Returns (songs, 2) ratings."""
    model.eval()
    ratings = []
    for batch in mels.split(batch_size):
        pieces = all_pieces(batch).float() / 255
        songs, count = pieces.shape[:2]
        output = model(pieces.flatten(0, 1)).view(songs, count, 2)
        ratings.append(output.mean(dim=1).cpu())
    return torch.cat(ratings).numpy() + NEUTRAL


def macro_f1(true_moods, predicted_moods):
    """Average the F1 of the four moods, so rare moods count as much as common ones."""
    return f1_score(true_moods, predicted_moods, labels=MOODS, average="macro", zero_division=0)


def score(true, predicted):
    """Compare (songs, 2) true and predicted ratings, as numbers and as moods.

    clear_macro_f1 leaves out songs close to a boundary, where the true mood is fuzzy.
    """
    true_moods = np.array([mood_from_ratings(v, a) for v, a in true])
    predicted_moods = np.array([mood_from_ratings(v, a) for v, a in predicted])
    clear = (np.abs(true - NEUTRAL) >= CLEAR).all(axis=1)
    return {
        "valence_r2": r2_score(true[:, 0], predicted[:, 0]),
        "arousal_r2": r2_score(true[:, 1], predicted[:, 1]),
        "accuracy": accuracy_score(true_moods, predicted_moods),
        "macro_f1": macro_f1(true_moods, predicted_moods),
        "clear_macro_f1": macro_f1(true_moods[clear], predicted_moods[clear]),
        "confusion": confusion_matrix(true_moods, predicted_moods, labels=MOODS),
    }


def mean_squared_error(true, predicted):
    return float(np.mean((true - predicted) ** 2))


def print_report(name, result, train_ratings, true_ratings):
    """Print a model's scores next to a "model" that always predicts the average training ratings."""
    guess = np.tile(train_ratings.mean(axis=0), (len(true_ratings), 1))
    table = pd.DataFrame({"always average": score(true_ratings, guess), name: result}).loc[SCORES]
    print("\nValidation songs:")
    print(table.astype(float).round(3))
    print("\nRows are the true mood, columns are the model's guess:")
    print(pd.DataFrame(result["confusion"], index=MOODS, columns=MOODS))
