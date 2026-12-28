"""Play a song in a notebook while a marker moves along its mood timeline."""

import base64
import io
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt

from song_mood.audio import load_audio
from song_mood.timeline import load_model, mood_timeline, plot_timeline

PAGE = """
<div style="position:relative; width:900px; background:#fff">
  <img src="data:image/png;base64,{picture}" style="width:100%; display:block">
  <div id="marker" style="position:absolute; top:12%; bottom:10%; width:2px; background:#191919"></div>
</div>
<audio id="player" controls style="width:900px" src="data:audio/mpeg;base64,{sound}"></audio>
<script>
  const player = document.getElementById("player"), marker = document.getElementById("marker");
  function move() {{
    const share = (player.currentTime - {first}) / ({last} - {first});
    marker.style.left = ({left} + share * {width}) * 100 + "%";
    requestAnimationFrame(move);
  }}
  move();
</script>
"""


def encode(data):
    """Turn a file's bytes into text that can sit inside a web page."""
    return base64.b64encode(data).decode()


def player_page(song, timeline):
    """Build a small web page with the chart, the sound and the moving marker."""
    fig = plot_timeline(timeline, f"Mood timeline: {Path(song).stem}")
    picture = io.BytesIO()
    fig.savefig(picture, dpi=110)
    chart = fig.axes[0].get_position()        # where the chart sits inside the picture
    first, last = fig.axes[0].get_xlim()      # the times at its left and right edges
    plt.close(fig)

    command = ["ffmpeg", "-v", "error", "-i", str(song), "-vn", "-b:a", "96k", "-f", "mp3", "-"]
    sound = subprocess.run(command, capture_output=True, check=True).stdout
    return PAGE.format(picture=encode(picture.getvalue()), sound=encode(sound),
                       first=first, last=last, left=chart.x0, width=chart.width)


def show_song(song, model_path):
    """Predict a song's mood timeline, print its range and show the player."""
    from IPython.display import HTML, display   # only needed in notebooks

    timeline = mood_timeline(load_model(model_path), load_audio(song))
    for name in ["valence", "arousal"]:
        print(f"{name}: lowest {timeline[name].min():.1f}, highest {timeline[name].max():.1f}")
    display(HTML(player_page(song, timeline)))
