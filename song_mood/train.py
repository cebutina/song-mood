"""Train the baseline CNN and keep the version that does best on validation songs.

Usage: python -m song_mood.train --data FOLDER

The test songs are never used here. They are kept for the final evaluation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from song_mood.config import MOODS, NEUTRAL, SEED
from song_mood.evaluate import mean_squared_error, predict_songs, score
from song_mood.model import MoodCNN
from song_mood.pieces import muffle, random_pieces

PIECES_PER_SONG = 4   # random pieces taken from each song in every epoch
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


def load_split(data, labels, split, device):
    """Return the spectrograms and (songs, 2) true ratings of one group of songs."""
    rows = np.flatnonzero(labels.split == split)
    mels = np.load(data / "mels.npy", mmap_mode="r")[rows]
    ratings = labels.loc[rows, ["valence_mean", "arousal_mean"]].to_numpy(dtype=np.float32)
    return torch.from_numpy(mels).to(device), ratings


def train_one_epoch(model, optimizer, mels, targets):
    """Show the model PIECES_PER_SONG random pieces of every song. Returns the average loss."""
    model.train()
    total = 0
    order = torch.randperm(len(mels)).repeat(PIECES_PER_SONG)
    batches = order.split(BATCH_SIZE)
    for rows in batches:
        rows = rows.to(mels.device)
        pieces = muffle(random_pieces(mels[rows])).float() / 255
        loss = nn.functional.mse_loss(model(pieces), targets[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
    return total / len(batches)


def main():
    parser = argparse.ArgumentParser(description="Train the baseline CNN.")
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv and mels.npy")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("running on", device)

    labels = pd.read_csv(args.data / "labels.csv")
    train_mels, train_ratings = load_split(args.data, labels, "train", device)
    val_mels, val_ratings = load_split(args.data, labels, "val", device)
    targets = torch.from_numpy(train_ratings - NEUTRAL).to(device)

    model = MoodCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    best_loss, history = float("inf"), []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, optimizer, train_mels, targets)
        scheduler.step()
        predicted = predict_songs(model, val_mels)
        val_loss = mean_squared_error(val_ratings, predicted)
        result = score(val_ratings, predicted)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_macro_f1": result["macro_f1"]})
        note = ""
        if val_loss < best_loss:
            best_loss, best_epoch, best_result, note = val_loss, epoch, result, "  <- best so far"
            torch.save(model.state_dict(), args.data / "cnn.pt")
        print(f"epoch {epoch:2d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}"
              f"  val macro F1 {result['macro_f1']:.3f}{note}")
    pd.DataFrame(history).to_csv(args.data / "cnn_history.csv", index=False)

    # A "model" that ignores the music and always predicts the average training ratings
    guess = np.tile(train_ratings.mean(axis=0), (len(val_ratings), 1))
    guess_result = score(val_ratings, guess)
    names = ["valence_r2", "arousal_r2", "accuracy", "macro_f1"]
    table = pd.DataFrame({"always average": guess_result, f"CNN (epoch {best_epoch})": best_result}).loc[names]
    print("\nValidation songs:")
    print(table.astype(float).round(3))
    print("\nRows are the true mood, columns are the CNN's guess:")
    print(pd.DataFrame(best_result["confusion"], index=MOODS, columns=MOODS))
    print("\nsaved", args.data / "cnn.pt")


if __name__ == "__main__":
    main()
