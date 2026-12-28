"""Convert every song in labels.csv to a spectrogram and save them together.

Usage: python -m song_mood.spectrograms --audio FOLDER --data FOLDER
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from song_mood.audio import song_to_mel


def main():
    parser = argparse.ArgumentParser(description="Create mels.npy from the audio files.")
    parser.add_argument("--audio", type=Path, required=True, help="folder with files named SONG_ID.m4a")
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv, where mels.npy is saved")
    args = parser.parse_args()

    labels = pd.read_csv(args.data / "labels.csv")
    paths = [args.audio / f"{song_id}.m4a" for song_id in labels.song_id]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} audio files are missing, such as {missing[:5]}")

    # Row i of mels.npy belongs to row i of labels.csv
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        mels = np.stack(list(tqdm(pool.map(song_to_mel, paths), total=len(paths))))

    output = args.data / "mels.npy"
    np.save(output, mels)
    print("saved", output, mels.shape)


if __name__ == "__main__":
    main()
