"""Predict whole songs and score the predictions."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, r2_score

from song_mood.config import MOODS, NEUTRAL
from song_mood.labels import mood_from_ratings
from song_mood.pieces import all_pieces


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


def score(true, predicted):
    """Compare (songs, 2) true and predicted ratings, as numbers and as moods."""
    true_moods = [mood_from_ratings(v, a) for v, a in true]
    predicted_moods = [mood_from_ratings(v, a) for v, a in predicted]
    return {
        "valence_r2": r2_score(true[:, 0], predicted[:, 0]),
        "arousal_r2": r2_score(true[:, 1], predicted[:, 1]),
        "accuracy": accuracy_score(true_moods, predicted_moods),
        "macro_f1": f1_score(true_moods, predicted_moods, labels=MOODS, average="macro", zero_division=0),
        "confusion": confusion_matrix(true_moods, predicted_moods, labels=MOODS),
    }


def mean_squared_error(true, predicted):
    return float(np.mean((true - predicted) ** 2))
