"""SpecAugment for batches of context windows, on the GPU.

``kudio.spec_augment`` masks one numpy spectrogram at a time; the SFE trains on
batches of 5,120 windows already on the GPU, so this does the same masking
there, a different mask per window. A candidate for kudio (a batched torch
form of ``spec_augment``).
"""
from __future__ import annotations

import torch


def mask_windows(x: torch.Tensor, n_frames: int, freq_width: int = 0,
                 time_width: int = 0) -> torch.Tensor:
    """Mask a band of bins and a run of frames in every window of *x*.

    *x* is ``(batch, n_frames * bins)``, standardised, so the masked value 0
    is the training mean. Per window, one band of up to *freq_width* bins is
    masked across all frames and one run of up to *time_width* frames across
    all bins -- widths drawn uniformly from 0, as in ``kudio.spec_augment``.
    """
    if not freq_width and not time_width:
        return x
    b, dim = x.shape
    bins = dim // n_frames
    v = x.view(b, n_frames, bins)
    if freq_width:
        v = v.masked_fill(_band(b, bins, freq_width, x.device)[:, None, :], 0.0)
    if time_width:
        v = v.masked_fill(_band(b, n_frames, time_width, x.device)[:, :, None], 0.0)
    return v.reshape(b, dim)


def _band(rows: int, length: int, max_width: int, device) -> torch.Tensor:
    """``(rows, length)`` bool: per row, a run of 0..max_width True values."""
    width = torch.randint(0, min(max_width, length) + 1, (rows, 1), device=device)
    start = (torch.rand(rows, 1, device=device) * (length - width + 1)).long()
    pos = torch.arange(length, device=device)[None, :]
    return (pos >= start) & (pos < start + width)
