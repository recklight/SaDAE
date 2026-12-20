"""Speaker features for the SpE-DDAE: per frame (the paper), or pooled per utterance.

The paper motivates the SFE with d-vector speaker verification (its ref. [32]),
where the speaker representation is the last hidden layer *averaged over the
utterance*. Fed frame by frame, as in the paper, the feature also carries what
is said in that frame. That is why a SpE-DDAE trained on frame features
collapses when given any per-utterance summary instead, and why, with an SFE
that memorises its training utterances, it hurts on unseen speech; both showed
up in our ablations on TIMIT.

Pooling uses the SFE's own non-speech class (the paper's "+1" output) as the
voice-activity detector: each frame counts by its speech probability
``1 - p(non-speech)``. That needs nothing but the noisy input, so training and
enhancement pool exactly the same way.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F

POOLING = ("frame", "utterance")

#: below this total speech weight an utterance falls back to a plain mean
_MIN_WEIGHT = 1e-6


def speech_weight(logits: torch.Tensor) -> torch.Tensor:
    """``(frames,)`` probability that each frame is speech: 1 - p(class 0)."""
    return 1.0 - F.softmax(logits.float(), dim=-1)[:, 0]


class Pooler:
    """Speech-weighted mean of frame vectors per utterance, fed a batch at a time.

    A corpus of frame embeddings does not fit in memory (3.5 M x 1024 floats);
    the per-utterance sums do.
    """

    def __init__(self, n_groups: int, dim: int, device=None):
        self.num = torch.zeros(n_groups, dim, device=device)
        self.den = torch.zeros(n_groups, device=device)
        self.total = torch.zeros(n_groups, dim, device=device)
        self.count = torch.zeros(n_groups, device=device)

    def add(self, values: torch.Tensor, weight: torch.Tensor, group: torch.Tensor) -> None:
        values, weight = values.float(), weight.float()
        self.num.index_add_(0, group, values * weight[:, None])
        self.den.index_add_(0, group, weight)
        self.total.index_add_(0, group, values)
        self.count.index_add_(0, group, torch.ones_like(weight))

    def result(self) -> torch.Tensor:
        """``(n_groups, dim)``; a group with no speech weight gets its plain mean."""
        weighted = self.num / self.den.clamp_min(_MIN_WEIGHT)[:, None]
        plain = self.total / self.count.clamp_min(1.0)[:, None]
        return torch.where((self.den > _MIN_WEIGHT)[:, None], weighted, plain)


def pool(values: torch.Tensor, weight: torch.Tensor, group: Optional[torch.Tensor] = None,
         n_groups: int = 1) -> torch.Tensor:
    """Speech-weighted mean of *values* ``(frames, dim)`` per group in one call.

    *group* gives each frame's utterance index; ``None`` pools everything into
    one utterance. Returns ``(n_groups, dim)``.
    """
    if group is None:
        group = torch.zeros(len(values), dtype=torch.long, device=values.device)
    p = Pooler(n_groups, values.shape[1], values.device)
    p.add(values, weight, group)
    return p.result()


@torch.no_grad()
def utterance_features(sfe, windows, n_frames: int, utt_index: torch.Tensor,
                       n_utterances: int, batch_size: int = 5120) -> torch.Tensor:
    """Pooled speaker feature of every utterance in a corpus.

    *windows(idx)* returns the SFE input rows *idx*; *utt_index* maps each row
    to its utterance. Returns ``(n_utterances, feature_dim)``.
    """
    sfe.eval()
    device = utt_index.device
    p = Pooler(n_utterances, sfe.feature_dim, device)
    for start in range(0, n_frames, batch_size):
        idx = torch.arange(start, min(start + batch_size, n_frames), device=device)
        emb, logits = sfe.features(windows(idx))
        p.add(emb, speech_weight(logits), utt_index[idx])
    return p.result()
