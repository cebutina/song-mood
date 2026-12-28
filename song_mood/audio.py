"""Load audio files and turn them into Mel spectrograms."""

import subprocess

import librosa
import numpy as np

from song_mood.config import FRAMES, HOP, N_FFT, N_MELS, SAMPLE_RATE, TOP_DB


def load_audio(path, sample_rate=SAMPLE_RATE):
    """Read any audio file as one mono channel."""
    command = ["ffmpeg", "-v", "error", "-i", str(path),
               "-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"]
    raw = subprocess.run(command, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


def middle_part(y, length):
    """Keep the middle `length` samples, adding silence if the audio is shorter."""
    start = max(0, (len(y) - length) // 2)
    y = y[start:start + length]
    return np.pad(y, (0, length - len(y)))


def make_mel(y):
    """Turn audio into a Mel spectrogram from -TOP_DB to 0 dB, where 0 is the loudest point."""
    power = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    return librosa.power_to_db(power, ref=np.max, top_db=TOP_DB)


def to_uint8(mel_db):
    """Store decibels as whole numbers from 0 to 255, which takes a quarter of the space."""
    return np.round((mel_db + TOP_DB) / TOP_DB * 255).astype(np.uint8)


def song_to_mel(path):
    """Convert one audio file to a (N_MELS, FRAMES) picture."""
    samples = (FRAMES - 1) * HOP
    return to_uint8(make_mel(middle_part(load_audio(path), samples)))
