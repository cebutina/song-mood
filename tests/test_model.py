import numpy as np
import torch

from song_mood.config import FRAMES, N_MELS, PIECE_FRAMES
from song_mood.evaluate import predict_songs, score
from song_mood.model import MoodCNN
from song_mood.pieces import all_pieces, muffle, random_pieces


def test_model_gives_two_ratings_and_256_features():
    pieces = torch.rand(3, N_MELS, PIECE_FRAMES)
    model = MoodCNN()
    assert model(pieces).shape == (3, 2)
    assert model.features(pieces).shape == (3, 256)


def test_pieces_come_from_the_right_place():
    mels = torch.arange(FRAMES).repeat(2, N_MELS, 1)
    pieces = all_pieces(mels)
    assert pieces.shape == (2, FRAMES // PIECE_FRAMES, N_MELS, PIECE_FRAMES)
    assert pieces[0, 1, 0, 0] == PIECE_FRAMES
    piece = random_pieces(mels)[0, 0]
    assert torch.equal(piece, torch.arange(piece[0], piece[0] + PIECE_FRAMES))


def test_muffle_only_silences_high_rows():
    pieces = torch.ones(20, N_MELS, PIECE_FRAMES)
    muffled = muffle(pieces, chance=1.0)
    assert (muffled[:, :70] == 1).all()
    assert (muffled[:, -1] == 0).all()
    assert (pieces == 1).all()


def test_predict_songs_returns_one_row_per_song():
    mels = torch.randint(0, 256, (3, N_MELS, FRAMES), dtype=torch.uint8)
    assert predict_songs(MoodCNN(), mels, batch_size=2).shape == (3, 2)


def test_perfect_predictions_get_perfect_scores():
    ratings = np.array([[8, 8], [8, 2], [2, 8], [2, 2]], dtype=np.float32)
    result = score(ratings, ratings)
    assert result["accuracy"] == result["macro_f1"] == result["valence_r2"] == 1
