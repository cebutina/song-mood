import subprocess

import pandas as pd

from song_mood.player import player_page


def test_page_contains_the_chart_and_the_sound(tmp_path):
    song = tmp_path / "beep.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=440:d=3", str(song)], check=True)
    timeline = pd.DataFrame({"seconds": [1.0, 2.0], "valence": [4, 6], "arousal": [4, 6], "mood": ["Sad", "Happy"]})
    page = player_page(song, timeline)
    assert "data:image/png;base64,iVBOR" in page
    assert len(page) > 20_000
    assert "{" + "sound}" not in page
