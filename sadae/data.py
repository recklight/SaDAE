"""GPU-resident training frames, with the +-context window gathered per batch.

For every utterance the result equals
``kudio.stack_context(frames, context, pad='edge')`` (tests/test_context.py),
without ever building the (frames x 2,827) matrix. ``kudio.ContextFrames`` does
the same on the CPU; this keeps the frames on the GPU so a batch is gathered
there instead of being copied over every step.
"""
from __future__ import annotations

from typing import Iterator, Optional, Tuple

import numpy as np
import torch


class FrameBank:
    """Frames of many utterances in one tensor, windowed on demand.

    A window never crosses into a neighbouring utterance: indices are clamped
    to the utterance's own first and last frame, which is what edge padding
    means. (The MATLAB pipeline built its windows over all utterances joined
    end to end, so its windows did cross.)
    """

    def __init__(self, frames: np.ndarray, offsets: np.ndarray, context: int,
                 device: torch.device | str = "cpu"):
        offsets = np.asarray(offsets, dtype=np.int64)
        if offsets[0] != 0 or offsets[-1] != len(frames):
            raise ValueError("offsets must run from 0 to len(frames)")
        lengths = np.diff(offsets)
        self.x = torch.as_tensor(np.ascontiguousarray(frames, dtype=np.float32), device=device)
        self.first = torch.as_tensor(np.repeat(offsets[:-1], lengths), device=device)
        self.last = torch.as_tensor(np.repeat(offsets[1:] - 1, lengths), device=device)
        self.shifts = torch.arange(-context, context + 1, device=device)
        self.context = context

    def __len__(self) -> int:
        return self.x.shape[0]

    @property
    def dim(self) -> int:
        """Width of one window: ``bins * (2 * context + 1)``."""
        return self.x.shape[1] * len(self.shifts)

    def windows(self, idx: torch.Tensor, shifts: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``(len(idx), dim)``: each frame with its neighbours, oldest first.

        *shifts* (from :meth:`make_shifts`) gives another window than the bank's
        own ``+-context``, e.g. a longer or a past-only one for the DAE while the
        SFE keeps the window it was trained on.
        """
        shifts = self.shifts if shifts is None else shifts
        j = idx[:, None] + shifts[None, :]
        j = torch.minimum(torch.maximum(j, self.first[idx, None]), self.last[idx, None])
        return self.x[j].reshape(len(idx), -1)

    def make_shifts(self, past: int, future: int) -> torch.Tensor:
        """Offsets of a window of *past* frames before and *future* after each frame."""
        if past < 0 or future < 0:
            raise ValueError(f"past and future must be >= 0, got {past}, {future}")
        return torch.arange(-past, future + 1, device=self.x.device)


def split_frames(n: int, val_fraction: float, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """Random frame-level train / validation split.

    Random rather than Keras' ``validation_split`` (the *last* 2 %): the last
    frames all belong to the last few speakers, whom the SFE then never trains
    on, which made the original checkpoint selection meaningless.

    Both sides still come from the same utterances, and neighbouring frames
    share a context window, so this measures fit rather than generalisation --
    see :func:`split_utterances`.
    """
    perm = np.random.default_rng(seed).permutation(n)
    n_val = int(round(n * val_fraction))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])


def split_utterances(offsets: np.ndarray, val_fraction: float, seed: int,
                     versions: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out whole clean utterances, with every noisy version of them.

    No validation frame then shares an utterance -- or a context window -- with
    a training frame, so the validation loss reflects unseen speech rather than
    how well the model fitted the frames around it.

    *offsets* describes the F clean frames; the returned indices address the
    ``versions * F`` noisy rows of :class:`sadae.features.FrameSet`.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    n = int(offsets[-1])
    is_val = np.zeros(n, dtype=bool)
    for u in held_out_utterances(len(offsets) - 1, val_fraction, seed):
        is_val[offsets[u]:offsets[u + 1]] = True
    is_val = np.tile(is_val, versions)
    idx = np.arange(len(is_val))
    return idx[~is_val], idx[is_val]


def held_out_utterances(n_utt: int, val_fraction: float, seed: int) -> np.ndarray:
    """Indices of the clean utterances :func:`split_utterances` holds out."""
    n_val = max(1, int(round(n_utt * val_fraction)))
    return np.random.default_rng(seed).permutation(n_utt)[:n_val]


def chunks(idx: torch.Tensor, first: torch.Tensor, last: torch.Tensor, length: int,
           n_seq: int, generator: Optional[torch.Generator] = None
           ) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
    """Runs of *length* consecutive frames inside one utterance, *n_seq* per batch.

    *first* / *last* give every row's utterance boundaries (:class:`FrameBank`).
    With a *generator* (training) there is one run per *length* frames of *idx*,
    anchored at shuffled frames and moved back so it ends inside the utterance.
    Without one (validation) runs start at every *length*-th frame of each
    utterance, so every frame of *idx* is covered exactly once.

    Yields ``(positions, valid)``, both ``(n, length)``: an utterance shorter than
    *length* repeats its last frame, and those positions are not valid.
    """
    if generator is not None:
        perm = torch.randperm(len(idx), generator=generator).to(idx.device)
        start = idx[perm[:max(1, len(idx) // length)]]
        start = torch.minimum(start, torch.maximum(first[start], last[start] - length + 1))
    else:
        start = idx[(idx - first[idx]) % length == 0]
    steps = torch.arange(length, device=idx.device)
    for s in range(0, len(start), n_seq):
        a = start[s:s + n_seq]
        pos = a[:, None] + steps[None, :]
        end = last[a][:, None]
        yield torch.minimum(pos, end), pos <= end


def batches(idx: torch.Tensor, batch_size: int,
            generator: Optional[torch.Generator] = None) -> Iterator[torch.Tensor]:
    """Mini-batches of *idx*; shuffled when a *generator* is given."""
    if generator is not None:
        idx = idx[torch.randperm(len(idx), generator=generator).to(idx.device)]
    for start in range(0, len(idx), batch_size):
        yield idx[start:start + batch_size]
