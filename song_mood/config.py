"""Settings shared by every step, so they are only written down once."""

SAMPLE_RATE = 22050   # audio samples per second
N_FFT = 2048          # samples per analysis window (about 93 ms)
HOP = 1024            # samples between columns (about 22 columns per second)
N_MELS = 128          # pitch rows
FRAMES = 960          # columns per song (about 44.6 seconds)
PIECE_FRAMES = 128    # columns the CNN sees at once (about 6 seconds)
TOP_DB = 80           # anything this far below the loudest point is silence

NEUTRAL = 5           # middle of DEAM's 1-9 rating scale
MOODS = ["Happy", "Calm", "Intense", "Sad"]
SEED = 42             # makes the split repeatable
