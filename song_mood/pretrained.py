"""Compare our CNN with CLAP, a large model already trained on lots of music.

Usage: python -m song_mood.pretrained --audio FOLDER --data FOLDER

CLAP itself is not changed. It turns each piece of a song into 512 numbers, and we
train only a small linear model that maps those numbers to valence and arousal.
"""

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm
from transformers import ClapAudioModelWithProjection, ClapFeatureExtractor

from song_mood.audio import load_audio, middle_part
from song_mood.evaluate import print_report, score

MODEL_NAME = "laion/larger_clap_music"
CLAP_RATE = 48000        # CLAP expects 48,000 samples per second
PIECE_SECONDS = 10       # and pieces of 10 seconds
PIECES = 4               # 40 seconds from the middle of each song


def song_pieces(path):
    """Cut the middle of a song into PIECES pieces: (PIECES, samples)."""
    samples = PIECES * PIECE_SECONDS * CLAP_RATE
    return middle_part(load_audio(path, CLAP_RATE), samples).reshape(PIECES, -1)


@torch.no_grad()
def embed_songs(paths, extractor, model, batch_size=8):
    """Turn every song into (PIECES, 512) numbers. Returns (songs, PIECES, 512)."""
    def prepare(path):
        return extractor(list(song_pieces(path)), sampling_rate=CLAP_RATE, return_tensors="pt")["input_features"]

    embeddings = []
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        for start in tqdm(range(0, len(paths), batch_size)):
            inputs = torch.cat(list(pool.map(prepare, paths[start:start + batch_size])))
            output = model(input_features=inputs.to(model.device)).audio_embeds
            output = torch.nn.functional.normalize(output, dim=-1)
            embeddings.append(output.view(-1, PIECES, output.shape[-1]).cpu())
    return torch.cat(embeddings).numpy()


def train_head(embeddings, ratings):
    """Fit a linear model from song embeddings to (valence, arousal).

    RidgeCV picks how strongly to simplify the model using the training songs only.
    """
    head = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 5, 21)))
    return head.fit(embeddings.mean(axis=1), ratings)


def main():
    parser = argparse.ArgumentParser(description="Compare the CNN with a pretrained model.")
    parser.add_argument("--audio", type=Path, required=True, help="folder with files named SONG_ID.m4a")
    parser.add_argument("--data", type=Path, required=True, help="folder with labels.csv")
    args = parser.parse_args()

    labels = pd.read_csv(args.data / "labels.csv")
    saved = args.data / "clap_embeddings.npy"
    if not saved.exists():
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print("running on", device)
        extractor = ClapFeatureExtractor.from_pretrained(MODEL_NAME)
        model = ClapAudioModelWithProjection.from_pretrained(MODEL_NAME).to(device).eval()
        paths = [args.audio / f"{song_id}.m4a" for song_id in labels.song_id]
        np.save(saved, embed_songs(paths, extractor, model))
    embeddings = np.load(saved)   # row i belongs to row i of labels.csv

    ratings = labels[["valence_mean", "arousal_mean"]].to_numpy()
    train, val = (labels.split == "train").to_numpy(), (labels.split == "val").to_numpy()
    head = train_head(embeddings[train], ratings[train])
    joblib.dump(head, args.data / "clap_head.joblib")

    # Unlike the CNN, this model is linear, so averaging before or after predicting is the same
    predicted = head.predict(embeddings[val].mean(axis=1))
    print_report("CLAP + linear", score(ratings[val], predicted), ratings[train], ratings[val])
    print("\nsaved", args.data / "clap_head.joblib")


if __name__ == "__main__":
    main()
