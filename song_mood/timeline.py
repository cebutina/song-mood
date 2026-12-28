"""Show how the mood of one song changes over time.

Usage: python -m song_mood.timeline --song FILE --model cnn_balanced.pt --output timeline.png
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from song_mood.audio import load_audio, make_mel, middle_part, to_uint8
from song_mood.config import HOP, MOODS, NEUTRAL, PIECE_FRAMES, SAMPLE_RATE
from song_mood.labels import mood_from_ratings
from song_mood.model import MoodCNN

STEP_FRAMES = 43        # start a new piece about every 2 seconds, so pieces overlap
SMOOTH_PIECES = 5       # average each point with its neighbours (about 10 seconds)
SECONDS_PER_FRAME = HOP / SAMPLE_RATE

VALENCE_COLOR, AROUSAL_COLOR, MOOD_COLOR = "#257de0", "#f47230", "#6a4ce2"
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def load_model(path):
    """Load a trained CNN, ready for predicting."""
    model = MoodCNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def song_pieces(y):
    """Cut a whole song into overlapping pieces. Returns (pieces, 128, PIECE_FRAMES) and start times."""
    shortest = (PIECE_FRAMES - 1) * HOP
    if len(y) < shortest:
        y = middle_part(y, shortest)      # adds silence to very short recordings
    mel = torch.from_numpy(to_uint8(make_mel(y)))
    pieces = mel.unfold(1, PIECE_FRAMES, STEP_FRAMES).permute(1, 0, 2)
    return pieces, np.arange(len(pieces)) * STEP_FRAMES * SECONDS_PER_FRAME


@torch.no_grad()
def mood_timeline(model, y, batch_size=64):
    """Predict valence, arousal and mood through a song. Returns one row per piece."""
    pieces, starts = song_pieces(y)
    ratings = torch.cat([model(batch.float() / 255) for batch in pieces.split(batch_size)]).numpy() + NEUTRAL
    timeline = pd.DataFrame(ratings, columns=["valence", "arousal"])
    timeline = timeline.rolling(SMOOTH_PIECES, center=True, min_periods=1).mean()
    timeline.insert(0, "seconds", starts + PIECE_FRAMES * SECONDS_PER_FRAME / 2)   # middle of the piece
    timeline["mood"] = [mood_from_ratings(v, a) for v, a in zip(timeline.valence, timeline.arousal)]
    return timeline


def plot_timeline(timeline, title):
    """Draw the ratings as lines, with the mood at each moment underneath."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, height_ratios=[2, 1],
                                      constrained_layout=True)
    top.axhline(NEUTRAL, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    top.annotate("neutral", (1, NEUTRAL), xycoords=("axes fraction", "data"), xytext=(6, 0),
                 textcoords="offset points", va="center", color=MUTED)
    top.plot(timeline.seconds, timeline.valence, color=VALENCE_COLOR, linewidth=2,
             label="Valence (negative to positive)")
    top.plot(timeline.seconds, timeline.arousal, color=AROUSAL_COLOR, linewidth=2,
             label="Arousal (quiet to energetic)")
    top.set(ylim=(1, 9), yticks=[1, 3, 5, 7, 9], ylabel="Rating (1 to 9)")
    top.set_title(title, loc="left", color=TEXT, fontweight="bold", pad=30)
    top.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=2, frameon=False, labelcolor=TEXT, borderaxespad=0.2)

    step = STEP_FRAMES * SECONDS_PER_FRAME
    width = step * 1.03                   # a tiny overlap hides gaps between neighbouring blocks
    for row, mood in enumerate(MOODS):
        times = timeline.seconds[timeline.mood == mood]
        bottom.broken_barh([(t - step / 2, width) for t in times], (row - 0.35, 0.7), color=MOOD_COLOR, linewidth=0)
    bottom.set(yticks=range(len(MOODS)), yticklabels=MOODS, ylim=(len(MOODS) - 0.5, -0.5))
    bottom.xaxis.set_major_formatter(lambda t, _: f"{int(t) // 60}:{int(t) % 60:02d}")
    bottom.xaxis.set_major_locator(plt.MaxNLocator(10, steps=[1, 1.5, 2, 3, 6, 10], integer=True))
    bottom.set_xlabel("Time (minutes:seconds)")

    for ax in (top, bottom):
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors=MUTED)
        ax.xaxis.label.set_color(MUTED)
        ax.yaxis.label.set_color(MUTED)
        ax.spines[:].set_visible(False)
    return fig


def main():
    parser = argparse.ArgumentParser(description="Draw the mood timeline of one song.")
    parser.add_argument("--song", type=Path, required=True, help="any audio file")
    parser.add_argument("--model", type=Path, required=True, help="trained CNN, such as cnn_balanced.pt")
    parser.add_argument("--output", type=Path, default=Path("timeline.png"))
    args = parser.parse_args()

    timeline = mood_timeline(load_model(args.model), load_audio(args.song))
    plot_timeline(timeline, f"Mood timeline: {args.song.stem}").savefig(args.output, dpi=150)

    valence, arousal = timeline.valence.mean(), timeline.arousal.mean()
    print(f"whole song: {mood_from_ratings(valence, arousal)} (valence {valence:.1f}, arousal {arousal:.1f})")
    print("share of the song in each mood:")
    print((timeline.mood.value_counts(normalize=True) * 100).round().astype(int).astype(str).add(" %").to_string())
    print("saved", args.output)


if __name__ == "__main__":
    main()
