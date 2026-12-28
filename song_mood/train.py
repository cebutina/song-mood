"""Train the CNN on the training songs and score it on the validation songs.

Usage: python -m song_mood.train --data FOLDER [--balance]

The test songs are never used here. They are kept for the final evaluation.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from song_mood.config import NEUTRAL, SEED
from song_mood.evaluate import mean_squared_error, predict_songs, print_report, score
from song_mood.model import MoodCNN
from song_mood.pieces import muffle, random_pieces

PIECES_PER_SONG = 4   # random pieces per song in every epoch (on average, when balancing)
BATCH_SIZE = 32
LEARNING_RATE = 1e-3


def load_split(data, split, device):
    """Return the spectrograms, (songs, 2) true ratings and moods of one group of songs."""
    labels = pd.read_csv(data / "labels.csv")
    rows = np.flatnonzero(labels.split == split)
    mels = np.load(data / "mels.npy", mmap_mode="r")[rows]
    ratings = labels.loc[rows, ["valence_mean", "arousal_mean"]].to_numpy(dtype=np.float32)
    return torch.from_numpy(mels).to(device), ratings, labels.loc[rows, "mood"]


def choose_songs(moods, balance):
    """Return the order in which songs are shown to the CNN in one epoch.

    Normally every song appears PIECES_PER_SONG times. With balance, songs are drawn at
    random so that all four moods appear equally often, and rare moods are repeated more.
    """
    if not balance:
        return torch.cat([torch.randperm(len(moods)) for _ in range(PIECES_PER_SONG)])
    chances = 1 / moods.map(moods.value_counts()).to_numpy()
    return torch.multinomial(torch.from_numpy(chances), len(moods) * PIECES_PER_SONG, replacement=True)


def train_one_epoch(model, optimizer, mels, targets, order):
    """Show the model one random piece for every entry in order. Returns the average loss."""
    model.train()
    total = 0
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


def train_model(train_songs, val_songs, epochs, balance=False, seed=SEED, verbose=True):
    """Train one CNN. Returns the model after the last epoch and its validation scores.

    We keep the last epoch instead of the best one. Picking the epoch that happens to
    score best on the validation songs would make the result look better than it is.
    """
    torch.manual_seed(seed)
    train_mels, train_ratings, train_moods = train_songs
    val_mels, val_ratings, _ = val_songs
    device = train_mels.device
    targets = torch.from_numpy(train_ratings - NEUTRAL).to(device)

    model = MoodCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    for epoch in range(1, epochs + 1):
        order = choose_songs(train_moods, balance)
        train_loss = train_one_epoch(model, optimizer, train_mels, targets, order)
        scheduler.step()
        if verbose:
            val_loss = mean_squared_error(val_ratings, predict_songs(model, val_mels))
            print(f"epoch {epoch:2d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}")
    return model, score(val_ratings, predict_songs(model, val_mels))


def main():
    parser = argparse.ArgumentParser(description="Train the CNN.")
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv and mels.npy")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--balance", action="store_true", help="show all four moods equally often")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("running on", device)
    train_songs = load_split(args.data, "train", device)
    val_songs = load_split(args.data, "val", device)
    model, result = train_model(train_songs, val_songs, args.epochs, args.balance)

    print_report("CNN", result, train_songs[1], val_songs[1])
    output = args.data / ("cnn_balanced.pt" if args.balance else "cnn.pt")
    torch.save(model.state_dict(), output)
    print("\nsaved", output)


if __name__ == "__main__":
    main()
