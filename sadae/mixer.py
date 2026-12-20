"""Fresh noisy mixtures on the GPU (dynamic mixing).

``kudio.Synthesizer`` writes a fixed set of mixtures; training on them for 40
epochs shows a network the same noise crops at the same SNRs every epoch.
Here the clean waveforms and the noise recordings stay on the GPU, and every
call draws a new noise, crop and SNR for each utterance, then writes the
standardised log-power frames of the mixture -- exactly what
``kudio.Synthesizer`` + ``kudio.STFT.forward`` + ``kudio.Standardizer`` would
have produced for that draw:

* mixing follows the Synthesizer: the crop's DC is removed and it is scaled
  so clean power / noise power is the SNR, both over the whole utterance;
* features follow ``kudio.STFT.forward``: librosa's centred, zero-padded
  STFT with a periodic Hamming window, then ``log10 |X + eps|^2``.

``tests/test_mixer.py`` checks both against kudio. A candidate for kudio: a
torch backend for STFT features and in-memory mixing.
"""
from __future__ import annotations

from typing import Dict, Sequence

import kudio
import numpy as np
import torch

#: what kudio adds to the complex STFT before taking the log
_EPS = 2.220446049250313e-16


class Mixer:
    """Draws noisy versions of a fixed set of clean utterances.

    :param clean: waveforms, in the order their frames sit in the output
    :param frame_rows: first output row of each utterance's frames
    :param noises: noise waveforms to draw from (each at least as long as the
        longest utterance is not required: shorter ones are tiled, as kudio does)
    :param snrs: SNRs (dB) to draw from
    """

    def __init__(self, clean: Sequence[np.ndarray], frame_rows: Sequence[int],
                 noises: Sequence[np.ndarray], snrs: Sequence[float], stft: kudio.STFT,
                 std: kudio.Standardizer, device, group: int = 128):
        if len(clean) != len(frame_rows):
            raise ValueError("one frame row per clean utterance")
        self.device = torch.device(device)
        self.n_fft, self.hop, self.win = stft.n_fft, stft.hop_length, stft.win_length
        if stft.window != "hamming" or self.win != self.n_fft:
            raise NotImplementedError("only kudio's default hamming window of n_fft samples")
        self.window = torch.hamming_window(self.n_fft, periodic=True, dtype=torch.float32,
                                           device=self.device)
        lengths = np.array([len(c) for c in clean], dtype=np.int64)
        self.lengths = torch.as_tensor(lengths, device=self.device)
        self.wave = torch.as_tensor(np.concatenate(clean).astype(np.float32), device=self.device)
        self.wave_start = torch.as_tensor(np.concatenate([[0], np.cumsum(lengths)[:-1]]),
                                          device=self.device)
        self.power = torch.as_tensor([np.mean(np.asarray(c, np.float64) ** 2) for c in clean],
                                     device=self.device)
        n_len = np.array([len(n) for n in noises], dtype=np.int64)
        self.noise = torch.as_tensor(np.concatenate(noises).astype(np.float32), device=self.device)
        self.noise_start = torch.as_tensor(np.concatenate([[0], np.cumsum(n_len)[:-1]]),
                                           device=self.device)
        self.noise_len = torch.as_tensor(n_len, device=self.device)
        self.snrs = torch.as_tensor(np.asarray(snrs, np.float64), device=self.device)
        self.mean = torch.as_tensor(std.mean, dtype=torch.float32, device=self.device)
        self.scale = torch.as_tensor(std.std, dtype=torch.float32, device=self.device)

        # utterances of similar length share a batched STFT
        n_frames = 1 + lengths // self.hop
        order = np.argsort(lengths, kind="stable")
        self.groups = []
        for i in range(0, len(order), group):
            g = order[i:i + group]
            t = [np.arange(n) for n in n_frames[g]]
            self.groups.append((
                torch.as_tensor(g, device=self.device),
                # where each kept frame comes from (row in group, frame) ...
                torch.as_tensor(np.repeat(np.arange(len(g)), n_frames[g]), device=self.device),
                torch.as_tensor(np.concatenate(t), device=self.device),
                # ... and where it goes
                torch.as_tensor(np.concatenate([np.asarray(frame_rows)[u] + tt
                                                for u, tt in zip(g, t)]), device=self.device)))

    def __len__(self) -> int:
        return len(self.lengths)

    def draw(self, generator: torch.Generator) -> Dict[str, torch.Tensor]:
        """A random noise, SNR and crop start for every utterance."""
        n = len(self)
        noise = torch.randint(len(self.noise_len), (n,), generator=generator).to(self.device)
        snr = self.snrs[torch.randint(len(self.snrs), (n,), generator=generator).to(self.device)]
        span = (self.noise_len[noise] - self.lengths).clamp_min(0) + 1
        start = (torch.rand(n, generator=generator, dtype=torch.float64).to(self.device)
                 * span).long().clamp_max(span - 1)
        return {"noise": noise, "snr": snr, "start": start}

    @torch.no_grad()
    def mix_into(self, out: torch.Tensor, draws: Dict[str, torch.Tensor]) -> None:
        """Write the standardised log-power frames of every mixture into *out*."""
        for g, src_row, src_frame, dst in self.groups:
            out[dst] = self._frames(g, draws)[src_row, src_frame]

    @torch.no_grad()
    def waveforms(self, idx: Sequence[int], draws: Dict[str, torch.Tensor]):
        """The mixtures of utterances *idx*, as numpy arrays (for checks)."""
        g = torch.as_tensor(np.asarray(idx), device=self.device)
        mix, n = self._mix(g, draws)
        return [m[:k].cpu().numpy() for m, k in zip(mix, n.tolist())]

    def _mix(self, g: torch.Tensor, draws):
        n = self.lengths[g]
        t = torch.arange(int(n.max()), device=self.device)
        valid = t[None, :] < n[:, None]
        clean = self.wave[(self.wave_start[g, None] + t).clamp_max(len(self.wave) - 1)] * valid
        k = draws["noise"][g]
        pos = (draws["start"][g, None] + t) % self.noise_len[k, None]      # tiles if short
        seg = self.noise[self.noise_start[k, None] + pos].double() * valid
        seg = (seg - seg.sum(1, keepdim=True) / n[:, None]) * valid       # kudio removes the DC
        var = (seg ** 2).sum(1) / n
        gain = torch.sqrt(self.power[g] / 10 ** (draws["snr"][g] / 10) / var)
        return (clean.double() + gain[:, None] * seg).float(), n

    def _frames(self, g: torch.Tensor, draws) -> torch.Tensor:
        """``(len(g), frames, bins)`` standardised log10 power of the mixtures."""
        mix, _ = self._mix(g, draws)
        spec = torch.stft(mix, self.n_fft, self.hop, self.win, self.window, center=True,
                          pad_mode="constant", return_complex=True)
        logpow = torch.log10((spec + _EPS).abs() ** 2).transpose(1, 2)
        return (logpow - self.mean) / self.scale
