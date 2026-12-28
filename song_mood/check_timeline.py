"""Compare our mood timelines with ratings people gave while listening.

Usage: python -m song_mood.check_timeline --audio FOLDER --data FOLDER

DEAM's listeners also rated the music every half second, starting 15 seconds in. The CNN
never trained on these ratings, only on one overall rating per song. We use validation songs.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from song_mood.audio import load_audio
from song_mood.config import NEUTRAL
from song_mood.timeline import AROUSAL_COLOR, GRID, MUTED, TEXT, VALENCE_COLOR, load_model, mood_timeline

MIN_CHANGE = 0.2        # skip songs where people's ratings barely moved (standard deviation)
FULL_SONG_IDS = 2000    # songs with a higher ID are full songs, the others are 45-second clips


def load_human_ratings(path):
    """Read valence.csv or arousal.csv. Returns {song_id: ratings from 1 to 9, indexed by seconds}."""
    table = pd.read_csv(path, skipinitialspace=True)
    table.columns = table.columns.str.strip()
    table = table.set_index("song_id")
    table.columns = [int(name.removeprefix("sample_").removesuffix("ms")) / 1000 for name in table.columns]
    return {int(song_id): NEUTRAL + 4 * row.dropna() for song_id, row in table.iterrows()}   # was -1 to 1


def compare(human, timeline, name):
    """Measure how well one predicted line follows people's ratings of the same song."""
    predicted = np.interp(human.index, timeline.seconds, timeline[name])
    moves = human.std() >= MIN_CHANGE and predicted.std() > 0
    return {
        "correlation": np.corrcoef(human, predicted)[0, 1] if moves else np.nan,
        "average error": np.abs(human - predicted).mean(),
    }


def summarise(results):
    """One row for each kind of song and rating."""
    rows = []
    for (kind, name), group in results.groupby(["songs", "rating"], sort=False):
        moving = group.correlation.dropna()
        rows.append({
            "songs": kind, "rating": name, "compared": len(group), "with movement": len(moving),
            "typical correlation": moving.median(), "right direction": (moving > 0).mean(),
            "average error": group["average error"].mean(),
        })
    return pd.DataFrame(rows).set_index(["songs", "rating"]).round(2)


def plot_comparison(song_id, timeline, human):
    """Draw people's ratings and the CNN's ratings of one song together."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
    fig.suptitle(f"Song {song_id}: people and CNN", x=0.01, ha="left", color=TEXT, fontweight="bold")
    for ax, (name, color) in zip(axes, {"valence": VALENCE_COLOR, "arousal": AROUSAL_COLOR}.items()):
        ax.plot(human[name].index, human[name], color=MUTED, linewidth=2, linestyle=(0, (4, 2)), label="People")
        ax.plot(timeline.seconds, timeline[name], color=color, linewidth=2, label="CNN")
        ax.set(ylim=(1, 9), yticks=[1, 3, 5, 7, 9], ylabel=name.capitalize())
        ax.legend(loc="upper right", ncols=2, frameon=False, labelcolor=TEXT)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.tick_params(length=0, colors=MUTED)
        ax.yaxis.label.set_color(TEXT)
        ax.spines[:].set_visible(False)
    axes[1].set_xlabel("Time (seconds)", color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Check mood timelines against people's ratings.")
    parser.add_argument("--audio", type=Path, required=True, help="folder with files named SONG_ID.m4a")
    parser.add_argument("--data", type=Path, required=True,
                        help="folder with labels.csv, cnn_balanced.pt and dynamic/valence.csv and arousal.csv")
    args = parser.parse_args()

    human = {name: load_human_ratings(args.data / "dynamic" / f"{name}.csv") for name in ["valence", "arousal"]}
    labels = pd.read_csv(args.data / "labels.csv")
    model = load_model(args.data / "cnn_balanced.pt")

    results, timelines = [], {}
    for song_id in tqdm(labels.song_id[labels.split == "val"]):
        if any(song_id not in ratings for ratings in human.values()):
            continue
        timeline = timelines[song_id] = mood_timeline(model, load_audio(args.audio / f"{song_id}.m4a"))
        kind = "full songs" if song_id > FULL_SONG_IDS else "45 s clips"
        for name, ratings in human.items():
            results.append({"song_id": song_id, "songs": kind, "rating": name,
                            **compare(ratings[song_id], timeline, name)})
    results = pd.DataFrame(results)
    results.to_csv(args.data / "timeline_check.csv", index=False)
    print(summarise(results).to_string())

    # Draw a typical full song, not the best one
    full = results[results.songs == "full songs"].groupby("song_id").correlation.mean().dropna().sort_values()
    if len(full):
        song_id = full.index[len(full) // 2]
        chart = plot_comparison(song_id, timelines[song_id], {name: r[song_id] for name, r in human.items()})
        chart.savefig(args.data / "timeline_check.png", dpi=150)
        print("saved", args.data / "timeline_check.png")


if __name__ == "__main__":
    main()
