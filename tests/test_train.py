import pandas as pd

from song_mood.experiment import summarise
from song_mood.train import PIECES_PER_SONG, choose_songs

MOODS = pd.Series(["Sad"] * 900 + ["Calm"] * 100)


def test_normal_training_shows_every_song_equally_often():
    order = pd.Series(choose_songs(MOODS, balance=False).numpy())
    assert (order.value_counts() == PIECES_PER_SONG).all()
    assert len(order) == len(MOODS) * PIECES_PER_SONG


def test_balanced_training_shows_every_mood_equally_often():
    shown = MOODS.iloc[choose_songs(MOODS, balance=True).numpy()]
    assert len(shown) == len(MOODS) * PIECES_PER_SONG
    assert abs((shown == "Calm").mean() - 0.5) < 0.05


def test_summary_averages_the_runs_of_each_version():
    runs = [{"version": "normal", "macro_f1": 0.4}, {"version": "normal", "macro_f1": 0.6}]
    assert summarise(runs).loc["macro_f1", "normal"] == "0.500 ± 0.141"
