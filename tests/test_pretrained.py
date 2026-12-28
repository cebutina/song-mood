import numpy as np

from song_mood import pretrained


def test_song_pieces_are_cut_in_order(monkeypatch):
    samples = pretrained.PIECES * pretrained.PIECE_SECONDS * pretrained.CLAP_RATE
    monkeypatch.setattr(pretrained, "load_audio", lambda path, rate: np.arange(samples))
    pieces = pretrained.song_pieces("any.m4a")
    assert pieces.shape == (pretrained.PIECES, samples // pretrained.PIECES)
    assert pieces[1, 0] == samples // pretrained.PIECES


def test_head_learns_a_simple_pattern():
    random = np.random.default_rng(0)
    embeddings = random.normal(size=(200, pretrained.PIECES, 8))
    ratings = embeddings.mean(axis=1)[:, :2] + 5
    predicted = pretrained.train_head(embeddings, ratings).predict(embeddings.mean(axis=1))
    assert np.abs(predicted - ratings).max() < 0.1
