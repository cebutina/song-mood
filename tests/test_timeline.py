import numpy as np
import torch

from song_mood.config import NEUTRAL, SAMPLE_RATE
from song_mood.timeline import mood_timeline, plot_timeline


class LoudnessModel(torch.nn.Module):
    """A stand-in for the CNN: louder pieces get higher ratings."""

    def forward(self, pieces):
        level = pieces.mean(dim=(1, 2)) * 8 - 4
        return torch.stack([level, level], dim=1)


def noise(seconds, volume):
    return np.random.default_rng(0).normal(0, volume, int(seconds * SAMPLE_RATE)).astype(np.float32)


def test_timeline_follows_a_change_in_the_song():
    y = np.concatenate([noise(40, 0.0001), noise(40, 0.5)])
    timeline = mood_timeline(LoudnessModel(), y)
    assert (timeline.mood[timeline.seconds < 30] == "Sad").all()
    assert (timeline.mood[timeline.seconds > 50] == "Happy").all()
    assert timeline.seconds.between(0, 80).all()


def test_timeline_handles_very_short_recordings():
    timeline = mood_timeline(LoudnessModel(), noise(2, 0.5))
    assert len(timeline) == 1
    assert np.isfinite(timeline.valence).all()
    assert plot_timeline(timeline, "short") is not None
