"""MP-SENet: magnitude and phase spectra denoised in parallel.

Lu, Ai & Ling, "MP-SENet: A Speech Enhancement Model with Parallel Denoising of
Magnitude and Phase Spectra", Interspeech 2023, and "Explicit Estimation of
Magnitude and Phase Spectra in Parallel for High-Quality Speech Enhancement",
Neural Networks 189 (2025). A state-of-the-art baseline on VoiceBank+DEMAND.

Adapted from https://github.com/yxlu-0102/MP-SENet (``models/model.py``,
``models/transformer.py``, ``models/discriminator.py``, ``dataset.py``,
``utils.py``), Copyright (c) 2023 Yexin Lu, MIT License -- the full notice is in
``LICENSES/MP-SENet.txt``. Module names and layouts are kept, so the authors'
checkpoints load as they are (:func:`load_upstream`); changes:

* ``batch_first`` of the attention (and ``rnn_batch_first`` of the GRU): the upstream code builds
  ``nn.MultiheadAttention`` without ``batch_first`` but feeds it
  ``(batch * F, T, C)``, so its "time" transformer attends across frequency
  (and across the utterances of a batch) and its "frequency" transformer across
  time. The authors' README recommends ``batch_first=True`` for retraining. The
  published checkpoints need ``False`` (the default here, as upstream).
* attention runs with ``need_weights=False`` (same output, no T x T weight
  matrix kept, which the CPU evaluation of long utterances needs);
* the PESQ targets of the metric discriminator come from a process pool
  (:class:`BatchPESQ`) instead of joblib, and the conformer variant (unused by
  MP-SENet) is left out.
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

#: the published configuration (``config.json``); ``batch_first`` is ours
HPARAMS = {"dense_channel": 64, "num_tsblocks": 4, "n_fft": 400, "hop_size": 100,
           "win_size": 400, "compress_factor": 0.3, "beta": 2.0, "batch_first": False,
           "rnn_batch_first": False, "grad_checkpoint": False}


# --- spectra ---------------------------------------------------------------------

def mag_pha_stft(y: torch.Tensor, n_fft: int = 400, hop_size: int = 100, win_size: int = 400,
                 compress_factor: float = 0.3, center: bool = True):
    """``(compressed magnitude, phase, compressed complex)`` of waveforms ``(B, N)``,
    each ``(B, F, T)`` (the complex one ``(B, F, T, 2)``), with the upstream epsilons."""
    window = torch.hann_window(win_size, device=y.device)
    spec = torch.view_as_real(torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size,
                                         window=window, center=center, pad_mode="reflect",
                                         normalized=False, return_complex=True))
    mag = torch.sqrt(spec.pow(2).sum(-1) + 1e-9)
    pha = torch.atan2(spec[..., 1] + 1e-10, spec[..., 0] + 1e-5)
    mag = torch.pow(mag, compress_factor)
    com = torch.stack((mag * torch.cos(pha), mag * torch.sin(pha)), dim=-1)
    return mag, pha, com


def mag_pha_istft(mag: torch.Tensor, pha: torch.Tensor, n_fft: int = 400, hop_size: int = 100,
                  win_size: int = 400, compress_factor: float = 0.3, center: bool = True,
                  length: Optional[int] = None) -> torch.Tensor:
    """Waveforms from a compressed magnitude and a phase (inverse of :func:`mag_pha_stft`)."""
    mag = torch.pow(mag, 1.0 / compress_factor)
    com = torch.complex(mag * torch.cos(pha), mag * torch.sin(pha))
    window = torch.hann_window(win_size, device=com.device)
    return torch.istft(com, n_fft, hop_length=hop_size, win_length=win_size, window=window,
                       center=center, length=length)


# --- generator -------------------------------------------------------------------

class LearnableSigmoid1d(nn.Module):
    def __init__(self, in_features: int, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class LearnableSigmoid2d(nn.Module):
    def __init__(self, in_features: int, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.slope = nn.Parameter(torch.ones(in_features, 1))

    def forward(self, x):
        return self.beta * torch.sigmoid(self.slope * x)


class SPConvTranspose2d(nn.Module):
    """Sub-pixel upsampling along frequency by *r*."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size, r: int = 1):
        super().__init__()
        self.pad1 = nn.ConstantPad2d((1, 1, 0, 0), value=0.0)
        self.out_channels = out_channels
        self.conv = nn.Conv2d(in_channels, out_channels * r, kernel_size=kernel_size, stride=(1, 1))
        self.r = r

    def forward(self, x):
        out = self.conv(self.pad1(x))
        b, c, h, w = out.shape
        out = out.view((b, self.r, c // self.r, h, w)).permute(0, 2, 3, 4, 1)
        return out.contiguous().view((b, c // self.r, h, -1))


class DenseBlock(nn.Module):
    """Densely connected, time-dilated (1, 2, 4, 8) causal-in-time 2-D convolutions."""

    def __init__(self, channels: int, kernel_size=(2, 3), depth: int = 4):
        super().__init__()
        self.depth = depth
        self.dense_block = nn.ModuleList([])
        for i in range(depth):
            dil = 2 ** i
            self.dense_block.append(nn.Sequential(
                nn.ConstantPad2d((1, 1, dil, 0), value=0.0),
                nn.Conv2d(channels * (i + 1), channels, kernel_size, dilation=(dil, 1)),
                nn.InstanceNorm2d(channels, affine=True),
                nn.PReLU(channels)))

    def forward(self, x):
        skip = x
        for layer in self.dense_block:
            x = layer(skip)
            skip = torch.cat([x, skip], dim=1)
        return x


class DenseEncoder(nn.Module):
    def __init__(self, channels: int, in_channel: int):
        super().__init__()
        self.dense_conv_1 = nn.Sequential(
            nn.Conv2d(in_channel, channels, (1, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))
        self.dense_block = DenseBlock(channels, depth=4)
        self.dense_conv_2 = nn.Sequential(
            nn.Conv2d(channels, channels, (1, 3), (1, 2), padding=(0, 1)),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))

    def forward(self, x):                                   # [B, 2, T, F]
        return self.dense_conv_2(self.dense_block(self.dense_conv_1(x)))   # [B, C, T, F//2+1]


class MaskDecoder(nn.Module):
    def __init__(self, channels: int, n_fft: int, beta: float, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.mask_conv = nn.Sequential(
            SPConvTranspose2d(channels, channels, (1, 3), 2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels),
            nn.Conv2d(channels, out_channel, (1, 2)))
        self.lsigmoid = LearnableSigmoid2d(n_fft // 2 + 1, beta=beta)

    def forward(self, x):
        x = self.mask_conv(self.dense_block(x))
        return self.lsigmoid(x.permute(0, 3, 2, 1).squeeze(-1))   # [B, F, T]


class PhaseDecoder(nn.Module):
    def __init__(self, channels: int, out_channel: int = 1):
        super().__init__()
        self.dense_block = DenseBlock(channels, depth=4)
        self.phase_conv = nn.Sequential(
            SPConvTranspose2d(channels, channels, (1, 3), 2),
            nn.InstanceNorm2d(channels, affine=True),
            nn.PReLU(channels))
        self.phase_conv_r = nn.Conv2d(channels, out_channel, (1, 2))
        self.phase_conv_i = nn.Conv2d(channels, out_channel, (1, 2))

    def forward(self, x):
        x = self.phase_conv(self.dense_block(x))
        x = torch.atan2(self.phase_conv_i(x), self.phase_conv_r(x))
        return x.permute(0, 3, 2, 1).squeeze(-1)            # [B, F, T]


class FFN(nn.Module):
    def __init__(self, d_model: int, bidirectional: bool = True, dropout: float = 0.0,
                 batch_first: bool = False):
        super().__init__()
        self.gru = nn.GRU(d_model, d_model * 2, 1, bidirectional=bidirectional,
                          batch_first=batch_first)
        self.linear = nn.Linear(d_model * 2 * (2 if bidirectional else 1), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        self.gru.flatten_parameters()
        x, _ = self.gru(x)
        return self.linear(self.dropout(F.leaky_relu(x)))


class TransformerBlock(nn.Module):
    """Pre-norm attention + bidirectional-GRU feed-forward, as upstream.

    *batch_first* goes to the attention, *rnn_batch_first* to the GRU; upstream
    both are False, so both run over the first axis of ``(batch * F, T, C)``.
    """

    def __init__(self, d_model: int, n_heads: int, bidirectional: bool = True,
                 dropout: float = 0.0, batch_first: bool = False, rnn_batch_first: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout,
                                               batch_first=batch_first)
        self.dropout1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, bidirectional=bidirectional, batch_first=rnn_batch_first)
        self.dropout2 = nn.Dropout(dropout)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, x):
        xt = self.norm1(x)
        xt, _ = self.attention(xt, xt, xt, need_weights=False)
        x = x + self.dropout1(xt)
        x = x + self.dropout2(self.ffn(self.norm2(x)))
        return self.norm3(x)


class TSTransformerBlock(nn.Module):
    def __init__(self, channels: int, batch_first: bool = False, rnn_batch_first: bool = False):
        super().__init__()
        self.time_transformer = TransformerBlock(channels, 4, batch_first=batch_first,
                                                 rnn_batch_first=rnn_batch_first)
        self.freq_transformer = TransformerBlock(channels, 4, batch_first=batch_first,
                                                 rnn_batch_first=rnn_batch_first)

    def forward(self, x):
        b, c, t, f = x.size()
        x = x.permute(0, 3, 2, 1).contiguous().view(b * f, t, c)
        x = self.time_transformer(x) + x
        x = x.view(b, f, t, c).permute(0, 2, 1, 3).contiguous().view(b * t, f, c)
        x = self.freq_transformer(x) + x
        return x.view(b, t, f, c).permute(0, 3, 1, 2)


class MPNet(nn.Module):
    """The MP-SENet generator: noisy (compressed magnitude, phase) -> denoised
    ``(magnitude, phase, complex)``, each ``(B, F, T)``."""

    def __init__(self, dense_channel: int = 64, num_tsblocks: int = 4, n_fft: int = 400,
                 beta: float = 2.0, batch_first: bool = False, rnn_batch_first: bool = False,
                 grad_checkpoint: bool = False, **_ignored):
        super().__init__()
        self.num_tscblocks = num_tsblocks
        #: recompute each stage's activations in the backward pass instead of
        #: keeping them (same gradients, ~1/3 more compute): at batch 4 x 2 s the
        #: stored activations exceed a 12 GB card, which Windows then pages
        self.grad_checkpoint = grad_checkpoint
        self.dense_encoder = DenseEncoder(dense_channel, in_channel=2)
        self.TSTransformer = nn.ModuleList(
            [TSTransformerBlock(dense_channel, batch_first, rnn_batch_first) for _ in range(num_tsblocks)])
        self.mask_decoder = MaskDecoder(dense_channel, n_fft, beta, out_channel=1)
        self.phase_decoder = PhaseDecoder(dense_channel, out_channel=1)

    def forward(self, noisy_amp, noisy_pha):
        x = torch.stack((noisy_amp, noisy_pha), dim=-1).permute(0, 3, 2, 1)   # [B, 2, T, F]
        run = self._checkpointed if self.grad_checkpoint and self.training else (lambda f, a: f(a))
        x = run(self.dense_encoder, x)
        for block in self.TSTransformer:
            x = run(block, x)
        amp = noisy_amp * run(self.mask_decoder, x)
        pha = run(self.phase_decoder, x)
        com = torch.stack((amp * torch.cos(pha), amp * torch.sin(pha)), dim=-1)
        return amp, pha, com

    @staticmethod
    def _checkpointed(module, x):
        from torch.utils.checkpoint import checkpoint
        return checkpoint(module, x, use_reentrant=False)


# --- discriminator and losses ----------------------------------------------------

class MetricDiscriminator(nn.Module):
    """Predicts the (normalised) wide-band PESQ of an enhanced magnitude against the clean one."""

    def __init__(self, dim: int = 16, in_channel: int = 2):
        super().__init__()
        sn = nn.utils.spectral_norm
        self.layers = nn.Sequential(
            sn(nn.Conv2d(in_channel, dim, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim, affine=True), nn.PReLU(dim),
            sn(nn.Conv2d(dim, dim * 2, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 2, affine=True), nn.PReLU(dim * 2),
            sn(nn.Conv2d(dim * 2, dim * 4, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 4, affine=True), nn.PReLU(dim * 4),
            sn(nn.Conv2d(dim * 4, dim * 8, (4, 4), (2, 2), (1, 1), bias=False)),
            nn.InstanceNorm2d(dim * 8, affine=True), nn.PReLU(dim * 8),
            nn.AdaptiveMaxPool2d(1), nn.Flatten(),
            sn(nn.Linear(dim * 8, dim * 4)), nn.Dropout(0.3), nn.PReLU(dim * 4),
            sn(nn.Linear(dim * 4, 1)), LearnableSigmoid1d(1))

    def forward(self, x, y):
        return self.layers(torch.stack((x, y), dim=1))


def anti_wrapping(x: torch.Tensor) -> torch.Tensor:
    """``|x - 2 pi round(x / 2 pi)|``: the distance of a phase difference to the nearest multiple of 2 pi."""
    return torch.abs(x - torch.round(x / (2 * math.pi)) * 2 * math.pi)


def phase_losses(phase_r: torch.Tensor, phase_g: torch.Tensor):
    """Instantaneous phase, group delay (along frequency) and instantaneous
    angular frequency (along time) losses, each anti-wrapped; phases ``(B, F, T)``."""
    ip = torch.mean(anti_wrapping(phase_r - phase_g))
    gd = torch.mean(anti_wrapping(torch.diff(phase_r, dim=1) - torch.diff(phase_g, dim=1)))
    iaf = torch.mean(anti_wrapping(torch.diff(phase_r, dim=2) - torch.diff(phase_g, dim=2)))
    return ip, gd, iaf


def _pesq_wb(args) -> float:
    ref, deg, sr = args
    from pesq import pesq
    try:
        return pesq(sr, ref, deg, "wb")
    except Exception:                                       # silent segments
        return -1.0


class BatchPESQ:
    """Wide-band PESQ of a batch in worker processes, normalised to [0, 1] as
    the discriminator's target (``(pesq - 1) / 3.5``); ``None`` if any fails.
    ``workers=0`` scores in this process."""

    def __init__(self, workers: int = 4, sr: int = 16000):
        self.sr = sr
        self.pool = ProcessPoolExecutor(workers) if workers else None

    def scores(self, refs: Sequence[np.ndarray], degs: Sequence[np.ndarray]) -> np.ndarray:
        """Raw wide-band PESQ of each pair (-1 where it fails)."""
        jobs = [(r, d, self.sr) for r, d in zip(refs, degs)]
        return np.array(list(self.pool.map(_pesq_wb, jobs) if self.pool else map(_pesq_wb, jobs)))

    def __call__(self, refs: Sequence[np.ndarray], degs: Sequence[np.ndarray]) -> Optional[torch.Tensor]:
        scores = self.scores(refs, degs)
        if (scores == -1).any():
            return None
        return torch.from_numpy((scores - 1) / 3.5).float()

    def close(self):
        if self.pool:
            self.pool.shutdown()


# --- checkpoints and inference ---------------------------------------------------

def build(hparams: Optional[Dict] = None) -> MPNet:
    h = {**HPARAMS, **(hparams or {})}
    return MPNet(**h)


def load_upstream(path, batch_first: bool = False) -> Dict:
    """An upstream generator checkpoint (``{'generator': state_dict}``) as ours,
    read with ``weights_only`` so no pickled code runs."""
    state = torch.load(path, map_location="cpu", weights_only=True)["generator"]
    return {"hparams": {**HPARAMS, "batch_first": batch_first}, "generator": state}


def load(path, device=None):
    """``(model in eval mode, hparams)`` from one of our ``mpsenet.pt`` checkpoints."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build(ckpt["hparams"])
    model.load_state_dict(ckpt["generator"])
    return model.to(device or "cpu").eval(), {**HPARAMS, **ckpt["hparams"]}


class Enhancer:
    """Noisy waveform -> enhanced waveform, normalised as upstream: the input is
    scaled to unit RMS and the output scaled back."""

    def __init__(self, path, device: Optional[torch.device] = None):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model, self.h = load(path, self.device)

    @torch.no_grad()
    def __call__(self, noisy: np.ndarray) -> np.ndarray:
        h = self.h
        y = torch.as_tensor(np.asarray(noisy, dtype=np.float32), device=self.device)
        norm = torch.sqrt(len(y) / torch.sum(y ** 2))
        mag, pha, _ = mag_pha_stft((y * norm)[None], h["n_fft"], h["hop_size"], h["win_size"],
                                   h["compress_factor"])
        amp_g, pha_g, _ = self.model(mag, pha)
        out = mag_pha_istft(amp_g, pha_g, h["n_fft"], h["hop_size"], h["win_size"],
                            h["compress_factor"], length=len(y))
        return (out[0] / norm).cpu().numpy().astype(np.float64)


def checkpoint_path(run_dir: Path) -> Path:
    return Path(run_dir) / "mpsenet.pt"
