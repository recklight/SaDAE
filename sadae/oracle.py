"""Oracle upper bounds with the noisy phase: what a perfect network could reach.

The networks only change the log-power spectrum and keep the noisy phase, so
even a perfect one is bounded. Two bounds, both from the clean and the noisy
log10 power spectra S and Y of the same file (same STFT as the networks):

``oracle_mask``  min(Y, S): the best gain of at most 0 dB per bin, which is
                 the output range of ``model.output: mask`` (Y plus the log10
                 of a sigmoid power mask) and the log-MSE optimum within it
``oracle_lps``   S: the clean log-power spectrum itself, the target of
                 ``model.output: mapping``

Both are recombined with the noisy phase and inverted like an enhanced
spectrum (``sadae.enhance``). No training and no model files are needed.
"""
from __future__ import annotations

import numpy as np

from sadae.config import Config
from sadae.features import logspec, make_stft

KINDS = ("oracle_mask", "oracle_lps")


class Oracle:
    def __init__(self, cfg: Config, kind: str):
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        self.kind = kind
        self.stft = make_stft(cfg)

    def target(self, noisy: np.ndarray, clean: np.ndarray) -> np.ndarray:
        """``(frames, bins)`` oracle log10 power spectrum of *noisy*."""
        y, s = logspec(self.stft, noisy), logspec(self.stft, clean)
        if y.shape != s.shape:
            raise ValueError(f"clean and noisy differ in length: {s.shape} vs {y.shape}")
        return np.minimum(y, s) if self.kind == "oracle_mask" else s

    def __call__(self, noisy: np.ndarray, clean: np.ndarray) -> np.ndarray:
        target = self.target(noisy, clean).astype(np.float64)
        return self.stft.inverse(noisy, target).astype(np.float32)
