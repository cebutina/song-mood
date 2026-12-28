"""The baseline CNN: looks at a piece of a spectrogram, predicts valence and arousal."""

from torch import nn


def conv_block(channels_in, channels_out):
    """Find patterns with small filters, then halve the picture's height and width."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class MoodCNN(nn.Module):
    """Input: (batch, 128, time) values from 0 to 1. Output: (batch, 2) ratings minus 5."""

    def __init__(self):
        super().__init__()
        self.blocks = nn.Sequential(
            conv_block(1, 32),
            conv_block(32, 64),
            conv_block(64, 128),
            conv_block(128, 256),
        )
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(256, 2)

    def features(self, pieces):
        """Summarise each piece as 256 numbers. Similar songs will be found with these."""
        maps = self.blocks(pieces.unsqueeze(1))
        return maps.mean(dim=(2, 3))

    def forward(self, pieces):
        return self.output(self.dropout(self.features(pieces)))
