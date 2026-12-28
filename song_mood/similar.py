"""Find the songs in a library that sound most like a given song.

Usage: python -m song_mood.similar --data FOLDER

Run like this, it checks whether the recommendations are better than random picks.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from song_mood.audio import song_to_mel
from song_mood.pieces import all_pieces
from song_mood.timeline import load_model

COUNT = 5   # recommendations per song


@torch.no_grad()
def cnn_features(model, mels, batch_size=32):
    """Describe each song with the CNN's 256 numbers, averaged over its pieces. mels: (songs, 128, time)."""
    device = next(model.parameters()).device
    features = []
    for start in range(0, len(mels), batch_size):
        batch = torch.from_numpy(np.array(mels[start:start + batch_size])).to(device)
        pieces = all_pieces(batch).float() / 255
        songs, count = pieces.shape[:2]
        features.append(model.features(pieces.flatten(0, 1)).view(songs, count, -1).mean(dim=1).cpu())
    return torch.cat(features).numpy()


def cosine_similarity(queries, library):
    """Compare every query with every library song. 1 is the same direction, 0 is unrelated.

    Subtracting the library's average first matters: without it, all songs share the
    same large common part and every similarity comes out close to 1.
    """
    mean, spread = library.mean(axis=0), library.std(axis=0) + 1e-6
    queries, library = (queries - mean) / spread, (library - mean) / spread
    queries = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    library = library / np.linalg.norm(library, axis=1, keepdims=True)
    return queries @ library.T


def most_similar(queries, library, count=COUNT):
    """Return the rows of the `count` most similar library songs for each query, best first."""
    return np.argsort(-cosine_similarity(queries, library), axis=1)[:, :count]


def recommend(song, data, count=COUNT):
    """Recommend songs from the DEAM library for any audio file. Returns a table, best first."""
    labels = pd.read_csv(data / "labels.csv")
    library = np.load(data / "library_features.npy")
    query = cnn_features(load_model(data / "cnn_balanced.pt"), song_to_mel(song)[None])
    similarity = cosine_similarity(query, library)[0]
    best = np.argsort(-similarity)[:count]
    return labels.loc[best, ["song_id", "mood", "valence_mean", "arousal_mean"]].assign(similarity=similarity[best])


def check(name, queries, library, query_labels, library_labels):
    """Measure how close the recommended songs are in mood to the songs they were picked for."""
    columns = ["valence_mean", "arousal_mean"]
    gaps = query_labels[columns].to_numpy()[:, None] - library_labels[columns].to_numpy()[None]
    distance = np.linalg.norm(gaps, axis=2)
    same_mood = query_labels.mood.to_numpy()[:, None] == library_labels.mood.to_numpy()[None]
    if queries is None:                                   # random picks: the average over the whole library
        return {"method": name, "mood distance": distance.mean(), "same mood": same_mood.mean()}
    best = most_similar(queries, library)
    return {"method": name, "mood distance": np.take_along_axis(distance, best, axis=1).mean(),
            "same mood": np.take_along_axis(same_mood, best, axis=1).mean()}


def main():
    parser = argparse.ArgumentParser(description="Build the song library and check the recommendations.")
    parser.add_argument("--data", type=Path, required=True,
                        help="folder with labels.csv, mels.npy, cnn_balanced.pt and clap_embeddings.npy")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(args.data / "cnn_balanced.pt").to(device)
    cnn = cnn_features(model, np.load(args.data / "mels.npy", mmap_mode="r"))
    np.save(args.data / "library_features.npy", cnn)      # row i belongs to row i of labels.csv
    clap = np.load(args.data / "clap_embeddings.npy").mean(axis=1)

    # Pick songs for the validation songs out of the training songs
    labels = pd.read_csv(args.data / "labels.csv")
    val, train = (labels.split == "val").to_numpy(), (labels.split == "train").to_numpy()
    groups = labels[val], labels[train]
    table = pd.DataFrame([
        check("random picks", None, None, *groups),
        check("CNN features", cnn[val], cnn[train], *groups),
        check("CLAP features", clap[val], clap[train], *groups),
    ])
    print(table.set_index("method").round(2).to_string())
    print("saved", args.data / "library_features.npy")


if __name__ == "__main__":
    main()
