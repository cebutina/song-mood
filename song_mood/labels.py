"""Turn DEAM ratings into mood labels and split the songs into groups.

Usage: python -m song_mood.labels --annotations FOLDER --data FOLDER
"""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from song_mood.config import NEUTRAL, SEED


def mood_from_ratings(valence, arousal):
    """Map one valence and arousal rating to one of the four moods."""
    if valence >= NEUTRAL:
        return "Happy" if arousal >= NEUTRAL else "Calm"
    return "Intense" if arousal >= NEUTRAL else "Sad"


def load_annotations(folder):
    """Read DEAM's averaged song-level ratings into one table."""
    paths = sorted(Path(folder).rglob("static_annotations_averaged*.csv"))
    if not paths:
        raise FileNotFoundError(f"No static_annotations_averaged*.csv files in {folder}")
    table = pd.concat([pd.read_csv(p, skipinitialspace=True) for p in paths], ignore_index=True)
    table.columns = table.columns.str.strip()
    if not table.song_id.is_unique:
        raise ValueError("A song appears twice in the annotations")

    labels = table[["song_id", "valence_mean", "arousal_mean"]].copy()
    labels["song_id"] = labels.song_id.astype(int)
    labels["mood"] = [mood_from_ratings(v, a) for v, a in zip(labels.valence_mean, labels.arousal_mean)]
    return labels


def add_split(labels):
    """Give each song to train (70%), val (15%) or test (15%), keeping the mood mix.

    Splitting whole songs means pieces of one song never land in two groups.
    """
    train_ids, rest = train_test_split(
        labels.song_id, test_size=0.30, stratify=labels.mood, random_state=SEED
    )
    rest_moods = labels.set_index("song_id").loc[rest, "mood"]
    val_ids, test_ids = train_test_split(rest, test_size=0.50, stratify=rest_moods, random_state=SEED)

    labels = labels.copy()
    labels["split"] = "train"
    labels.loc[labels.song_id.isin(val_ids), "split"] = "val"
    labels.loc[labels.song_id.isin(test_ids), "split"] = "test"
    return labels


def main():
    parser = argparse.ArgumentParser(description="Create labels.csv from the DEAM annotations.")
    parser.add_argument("--annotations", type=Path, required=True, help="folder with the DEAM CSV files")
    parser.add_argument("--data", type=Path, required=True, help="folder to save labels.csv in")
    args = parser.parse_args()

    output = args.data / "labels.csv"
    if output.exists():
        raise SystemExit(f"{output} already exists. Delete it first if you want to make it again.")

    labels = add_split(load_annotations(args.annotations))
    labels.to_csv(output, index=False)
    print(pd.crosstab(labels.split, labels.mood, margins=True))
    print("saved", output)


if __name__ == "__main__":
    main()
