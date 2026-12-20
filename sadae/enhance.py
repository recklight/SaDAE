"""Noisy waveform -> enhanced waveform with a trained DDAE or SpE-DDAE.

Paper Fig. 1: log-power spectrum -> context window -> network -> enhanced
log-power spectrum, recombined with the *noisy* phase and inverted. Every step
outside the networks is kudio.
"""
from __future__ import annotations

from typing import Optional

import kudio
import numpy as np
import torch

from sadae.config import Config
from sadae.features import logspec, make_stft
from sadae.speaker import pool, speech_weight
from sadae.train import load_model, standardizer_path


class Enhancer:
    def __init__(self, cfg: Config, kind: str, device: Optional[torch.device] = None):
        if kind not in ("spe", "ddae"):
            raise ValueError(f"kind must be 'spe' or 'ddae', got {kind!r}")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.stft = make_stft(cfg)
        self.context = cfg.features.context
        self.std = kudio.Standardizer.load(standardizer_path(cfg))
        self.dae, ckpt = load_model(cfg.run_dir / f"{kind}.pt", self.device)
        self.sfe = load_model(cfg.sfe_path, self.device)[0] if kind == "spe" else None
        # how the model was trained to receive its speaker feature; checkpoints
        # from before pooling existed were all per frame
        self.pooling = ckpt.get("speaker_pooling") or "frame"
        # the DAE's own window (frames before / after); older checkpoints used the SFE's
        self.dae_context = tuple(ckpt.get("dae_context") or (self.context, self.context))

    def windows(self, y: np.ndarray) -> torch.Tensor:
        """Standardised +-context windows of waveform *y*, the SFE's input."""
        return self._stack(self.std.transform(logspec(self.stft, y)))

    def _stack(self, z: np.ndarray, past: Optional[int] = None,
               future: Optional[int] = None) -> torch.Tensor:
        """Windows of standardised frames *z*: +-context, or *past* / *future* frames.

        kudio stacks symmetric windows only; a lopsided one is the matching slice
        of the symmetric window that covers it (edge padding is the same).
        """
        if past is None or (past, future) == (self.context, self.context):
            x = kudio.stack_context(z, self.context, pad="edge")
        else:
            c = max(past, future)
            x = kudio.stack_context(z, c, pad="edge")
            x = np.ascontiguousarray(x[:, (c - past) * z.shape[1]:(c + future + 1) * z.shape[1]])
        return torch.from_numpy(x).to(self.device)

    @torch.no_grad()
    def speaker_vector(self, y: np.ndarray) -> torch.Tensor:
        """The pooled speaker feature (d-vector) of waveform *y*."""
        if self.sfe is None:
            raise ValueError("a DDAE has no speaker feature")
        emb, logits = self.sfe.features(self.windows(y))
        return pool(emb, speech_weight(logits))[0]

    @torch.no_grad()
    def __call__(self, noisy: np.ndarray, speaker_wave: Optional[np.ndarray] = None,
                 speaker_vec=None) -> np.ndarray:
        """Enhance *noisy*.

        A SaDAE takes its speaker feature from *noisy* itself, unless
        *speaker_wave* (another recording, pooled the same way) or *speaker_vec*
        (a pooled feature) is given -- the swap tests of ``sadae.swap``.
        """
        z = self.std.transform(logspec(self.stft, noisy))
        x = self._stack(z)
        x_dae = x if self.dae_context == (self.context, self.context) else \
            self._stack(z, *self.dae_context)
        speaker = None
        if self.sfe is not None:
            if speaker_wave is None and speaker_vec is None:
                emb, logits = self.sfe.features(x)
                speaker = emb if self.pooling == "frame" else \
                    pool(emb, speech_weight(logits)).expand(len(x), -1)
            elif self.pooling == "frame":
                raise ValueError("a per-frame speaker feature cannot come from another recording")
            else:
                vec = self.speaker_vector(speaker_wave) if speaker_vec is None else \
                    torch.as_tensor(speaker_vec, dtype=torch.float32, device=self.device)
                speaker = vec[None].expand(len(x), -1)
        elif speaker_wave is not None or speaker_vec is not None:
            raise ValueError("a DDAE takes no speaker feature")
        enhanced = self.dae(x_dae, speaker).cpu().numpy().astype(np.float64)
        return self.stft.inverse(noisy, enhanced).astype(np.float32)
