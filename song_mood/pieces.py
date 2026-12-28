"""Cut spectrograms into short pieces for training and testing."""

import torch

from song_mood.config import PIECE_FRAMES


def random_pieces(mels):
    """Cut one piece from a random place in each song. mels: (songs, 128, time)."""
    starts = torch.randint(0, mels.shape[2] - PIECE_FRAMES + 1, (len(mels),)).tolist()
    return torch.stack([mel[:, s:s + PIECE_FRAMES] for mel, s in zip(mels, starts)])


def all_pieces(mels):
    """Cut each song into pieces side by side: (songs, pieces, 128, PIECE_FRAMES)."""
    return mels.unfold(2, PIECE_FRAMES, PIECE_FRAMES).permute(0, 2, 1, 3)


def muffle(pieces, chance=0.3, lowest_row=70):
    """Silence the high pitches of some pieces, like an old or muffled recording.

    More sad songs than happy ones are muffled in DEAM. Muffling songs of every mood
    stops the CNN from using recording quality as a shortcut.
    """
    pieces = pieces.clone()
    for i in torch.nonzero(torch.rand(len(pieces)) < chance).flatten().tolist():
        cutoff = int(torch.randint(lowest_row, pieces.shape[1], (1,)))
        pieces[i, cutoff:] = 0
    return pieces
