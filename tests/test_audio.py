import numpy as np

from song_mood.audio import make_mel, middle_part, to_uint8
from song_mood.config import FRAMES, HOP, N_MELS, SAMPLE_RATE


def test_middle_part_crops_long_audio_and_pads_short_audio():
    assert middle_part(np.arange(10), 4).tolist() == [3, 4, 5, 6]
    assert middle_part(np.ones(2), 4).tolist() == [1, 1, 0, 0]


def test_spectrogram_has_the_right_shape_and_range():
    time = np.arange((FRAMES - 1) * HOP) / SAMPLE_RATE
    mel = to_uint8(make_mel(np.sin(2 * np.pi * 440 * time).astype(np.float32)))
    assert mel.shape == (N_MELS, FRAMES)
    assert mel.dtype == np.uint8
    assert mel.max() == 255


def test_higher_notes_appear_in_higher_rows():
    time = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    low, high = (make_mel(np.sin(2 * np.pi * hz * time)).mean(axis=1).argmax() for hz in (220, 3000))
    assert low < high
