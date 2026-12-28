# Song Mood

Guess how a song's mood (Happy, Sad, Calm or Intense) changes over time from its raw audio.

**Status:** data preparation is done and the baseline CNN is trained and compared with a pretrained model. It can also draw a mood timeline for any song.

## How it works so far

1. **Labels:** DEAM rates each song from 1 to 9 for valence (negative to positive) and arousal (quiet to energetic). Splitting both at 5 gives the four moods.
2. **Split:** whole songs go to training (70%), validation (15%) or test (15%), with the same mood mix in each.
3. **Spectrograms:** about 45 seconds from the middle of each song becomes a 128 x 960 Mel spectrogram.
4. **Baseline CNN:** looks at pieces of about 6 seconds and predicts valence and arousal. A song's prediction is the average of its pieces, which is then turned into a mood.
5. **Mood timeline:** the CNN rates a new piece about every 2 seconds, and the ratings are smoothed over about 10 seconds.

| Split | Calm | Happy | Intense | Sad | All |
|---|---|---|---|---|---|
| Train | 168 | 453 | 160 | 480 | 1,261 |
| Validation | 36 | 97 | 34 | 103 | 270 |
| Test | 36 | 97 | 35 | 103 | 271 |

## Results on validation songs

| Model | Valence R² | Arousal R² | Accuracy | Macro F1 |
|---|---|---|---|---|
| Always predict the average | 0.00 | 0.00 | 0.381 | 0.138 |
| Baseline CNN | 0.537 | 0.605 | 0.663 | 0.469 |
| CLAP + linear model | 0.344 | 0.339 | 0.626 | 0.467 |

**Balanced training** shows all four moods equally often. Average of three runs each:

| Training | Valence R² | Arousal R² | Accuracy | Macro F1 | Calm found | Intense found |
|---|---|---|---|---|---|---|
| Normal | 0.537 | 0.609 | 0.669 | 0.465 | 13% | 8% |
| Balanced | 0.497 | 0.600 | 0.654 | 0.503 | 21% | 19% |

We use balanced training. Calm and Intense are still the hardest moods: most of these songs are missed.

**Mood timeline** compared with people's half-second ratings, for songs where those ratings moved:

| Songs | Rating | Songs with movement | Typical correlation | Right direction |
|---|---|---|---|---|
| 45-second clips | Valence | 45 | 0.39 | 67% |
| 45-second clips | Arousal | 71 | 0.63 | 65% |
| Full songs | Valence | 9 | -0.10 | 44% |
| Full songs | Arousal | 12 | 0.48 | 83% |

The timeline follows changes in energy fairly well. Changes in valence within a full song are not reliable.

The test songs have not been used yet.

## Files

| File | What it does |
|---|---|
| `song_mood/config.py` | Settings used everywhere |
| `song_mood/labels.py` | Makes mood labels and the split |
| `song_mood/audio.py` | Loads audio and makes spectrograms |
| `song_mood/spectrograms.py` | Converts the whole dataset |
| `song_mood/pieces.py` | Cuts spectrograms into short pieces |
| `song_mood/model.py` | The CNN |
| `song_mood/train.py` | Trains the CNN |
| `song_mood/pretrained.py` | Compares the CNN with a pretrained model (CLAP) |
| `song_mood/timeline.py` | Draws how a song's mood changes over time |
| `song_mood/similar.py` | Finds the most similar songs in a library |
| `song_mood/check_timeline.py` | Compares timelines with people's moment-by-moment ratings |
| `song_mood/player.py` | Plays a song with a marker on its timeline, in a notebook |
| `song_mood/experiment.py` | Tests whether balanced training helps rare moods |
| `song_mood/evaluate.py` | Predicts whole songs and scores them |
| `notebooks/colab.ipynb` | Runs the project on Google Colab |
| `tests/` | Automatic checks |

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org/).

```bash
pip install -r requirements.txt
python -m pytest
python -m song_mood.labels --annotations path/to/DEAM_Annotations --data path/to/data
python -m song_mood.spectrograms --audio path/to/audio --data path/to/data
python -m song_mood.train --data path/to/data --balance
python -m song_mood.timeline --song song.mp3 --model path/to/data/cnn_balanced.pt
python -m song_mood.check_timeline --audio path/to/audio --data path/to/data
python -m song_mood.similar --data path/to/data
python -m song_mood.experiment --data path/to/data
python -m song_mood.pretrained --audio path/to/audio --data path/to/data
```

The audio files must be named by song ID, such as `115.m4a`. We converted DEAM's MP3 files to mono 22,050 Hz `.m4a` to save space.

## Data

The songs, labels and spectrograms are not in this repository. Get the dataset from the [DEAM page](https://cvml.unige.ch/databases/DEAM/).
