import pandas as pd
import pytest

from song_mood.labels import add_split, load_annotations, mood_from_ratings


@pytest.mark.parametrize("valence, arousal, mood", [
    (8, 8, "Happy"), (8, 2, "Calm"), (2, 8, "Intense"), (2, 2, "Sad"), (5, 5, "Happy"),
])
def test_mood_from_ratings(valence, arousal, mood):
    assert mood_from_ratings(valence, arousal) == mood


def test_load_annotations_joins_files_and_cleans_column_names(tmp_path):
    header = "song_id, valence_mean, arousal_mean\n"
    (tmp_path / "static_annotations_averaged_songs_1_2000.csv").write_text(header + "2, 3.1, 3.0\n")
    (tmp_path / "static_annotations_averaged_songs_2000_2058.csv").write_text(header + "2001, 7.0, 6.5\n")
    labels = load_annotations(tmp_path)
    assert labels.song_id.tolist() == [2, 2001]
    assert labels.mood.tolist() == ["Sad", "Happy"]


def test_split_keeps_every_song_once_and_is_repeatable():
    labels = pd.DataFrame({"song_id": range(400), "mood": ["Happy", "Sad", "Calm", "Intense"] * 100})
    split = add_split(labels)
    assert split.split.value_counts().to_dict() == {"train": 280, "val": 60, "test": 60}
    assert split.groupby("split").mood.nunique().eq(4).all()
    assert split.equals(add_split(labels))
