"""Does showing all moods equally often help with Calm and Intense?

Usage: python -m song_mood.experiment --data FOLDER

Every training run starts from different random numbers, so one run can be lucky.
We train each version three times and compare the averages.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch

from song_mood.config import MOODS
from song_mood.evaluate import SCORES
from song_mood.train import load_split, train_model

SEEDS = [1, 2, 3]


def summarise(runs):
    """Turn a list of runs into a table of "average ± spread" for each version."""
    groups = pd.DataFrame(runs).groupby("version", sort=False)
    mean, spread = groups.mean().T, groups.std().T
    return mean.map("{:.3f}".format) + " ± " + spread.map("{:.3f}".format)


def main():
    parser = argparse.ArgumentParser(description="Compare normal and balanced training.")
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv and mels.npy")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("running on", device)
    train_songs = load_split(args.data, "train", device)
    val_songs = load_split(args.data, "val", device)

    runs = []
    for version in ["normal", "balanced"]:
        for seed in SEEDS:
            _, result = train_model(train_songs, val_songs, args.epochs,
                                    balance=version == "balanced", seed=seed, verbose=False)
            found = result["confusion"].diagonal() / result["confusion"].sum(axis=1)
            runs.append({"version": version, **{name: result[name] for name in SCORES},
                         **{f"{mood} found": share for mood, share in zip(MOODS, found)}})
            print(f"{version}, run {seed}: macro F1 {result['macro_f1']:.3f}", flush=True)

    pd.DataFrame(runs).to_csv(args.data / "balance_experiment.csv", index=False)
    print("\nValidation songs, average of", len(SEEDS), "runs ± spread:")
    print(summarise(runs).to_string())
    print("\nsaved", args.data / "balance_experiment.csv")


if __name__ == "__main__":
    main()
