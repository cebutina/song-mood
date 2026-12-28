import numpy as np
import pandas as pd
import pytest

from song_mood.check_timeline import compare, load_human_ratings, summarise

SECONDS = np.arange(15, 45, 0.5)
RISING = pd.DataFrame({"seconds": [0, 50], "valence": [3.0, 7.0]})


def test_human_ratings_are_rescaled_and_gaps_removed(tmp_path):
    path = tmp_path / "valence.csv"
    path.write_text("song_id, sample_15000ms, sample_15500ms\n2, -1, 0.5\n3, 0,\n")
    ratings = load_human_ratings(path)
    assert ratings[2].to_dict() == {15.0: 1.0, 15.5: 7.0}
    assert ratings[3].to_dict() == {15.0: 5.0}


@pytest.mark.parametrize("direction", [1, -1])
def test_correlation_shows_whether_the_lines_move_together(direction):
    human = pd.Series(5 + direction * np.linspace(-2, 2, len(SECONDS)), index=SECONDS)
    assert compare(human, RISING, "valence")["correlation"] == pytest.approx(direction)


def test_songs_without_movement_get_no_correlation():
    human = pd.Series(5.0, index=SECONDS)
    result = compare(human, RISING, "valence")
    assert np.isnan(result["correlation"])
    table = summarise(pd.DataFrame([{"songs": "clips", "rating": "valence", **result}]))
    assert table["with movement"].iloc[0] == 0
