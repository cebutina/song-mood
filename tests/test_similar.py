import numpy as np
import pandas as pd

from song_mood.config import FRAMES, N_MELS
from song_mood.model import MoodCNN
from song_mood.similar import check, cnn_features, cosine_similarity, most_similar

LIBRARY = np.random.default_rng(0).normal(10, 1, (50, 8))


def test_a_song_is_most_similar_to_itself():
    assert most_similar(LIBRARY[[7, 3]], LIBRARY)[:, 0].tolist() == [7, 3]


def test_similarity_ignores_what_all_songs_share():
    similarity = cosine_similarity(LIBRARY, LIBRARY)
    assert np.allclose(similarity.diagonal(), 1)
    assert abs(similarity[~np.eye(50, dtype=bool)].mean()) < 0.1


def test_check_rewards_songs_with_the_same_mood():
    labels = pd.DataFrame({"valence_mean": [8.0] * 10 + [2.0] * 10, "arousal_mean": 5.0,
                           "mood": ["Happy"] * 10 + ["Intense"] * 10})
    features = np.random.default_rng(1).normal(0, 0.1, (20, 4)) + np.where(np.arange(20) < 10, 1, -1)[:, None]
    assert check("features", features, features, labels, labels)["same mood"] == 1
    assert check("random", None, None, labels, labels)["same mood"] == 0.5


def test_features_have_one_row_per_song():
    mels = np.zeros((3, N_MELS, FRAMES), dtype=np.uint8)
    assert cnn_features(MoodCNN().eval(), mels, batch_size=2).shape == (3, 256)
