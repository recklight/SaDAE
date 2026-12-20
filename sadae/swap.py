"""Where does the SaDAE's gain come from? Swap the speaker feature at inference.

A trained SaDAE takes the pooled speaker feature S~ of its own noisy input. Here
each test file is enhanced again with S~ taken from somewhere else -- the clean
recording, another mixture of the same sentence, another sentence of the same
talker, another talker -- and scored against the same clean reference. If the
gain over the DDAE survives another talker's S~, it does not come from speaker
identity; if it needs the talker's own S~, it does.

Conditions (a source is never the target mixture itself, except ``self``):

==========================  ===================================================
``self``                    the target mixture (the SaDAE as trained)
``clean``                   the target's clean recording
``utt_other_mix``           same sentence, another noise and another SNR
``spk_other_utt``           same talker, another sentence, same noise and SNR
``spk_other_utt_noise``     same talker, another sentence, another noise, same SNR
``other_same_gender``       another talker of the same gender, same noise and SNR
``other_cross_gender``      a talker of the other gender, same noise and SNR
``train_mean``              the mean S~ over the training mixtures
``enroll_clean``            the clean recording of another sentence of the
                            same talker: enrolment, the personalised-SE bound
==========================  ===================================================

``split`` picks the test set: ``test`` (the default), ``test_seen`` or
``test_tsi`` (one competing talker; its "noise" is the interferer's gender
relation and its "SNR" the SIR, so the same rules apply).

Sources are drawn with a generator seeded by (seed, file, condition), so every
run and every model sees the same pairing. TIMIT speaker ids start with the
talker's gender (``f``/``m``). The DDAE of the same run is scored alongside, on
the same machine, so the gains are measured against it file by file.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import kudio
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from sadae import metrics, stats
from sadae.config import Config
from sadae.enhance import Enhancer

log = logging.getLogger(__name__)

# new conditions go at the end: a condition's index seeds its pairing
CONDITIONS = ("self", "clean", "utt_other_mix", "spk_other_utt", "spk_other_utt_noise",
              "other_same_gender", "other_cross_gender", "train_mean", "enroll_clean")
#: what the swap test scores by default: the paper's three plus ESTOI and SI-SDR
SWAP_METRICS = ("pesq", "stoi", "sdi", "estoi", "si_sdr")


@dataclass(frozen=True)
class Item:
    """One test mixture."""
    speaker: str
    utt: str
    noise: str
    snr: float
    noisy: str
    clean: str

    @property
    def file(self) -> str:
        return f"{self.speaker}/{Path(self.noisy).name}"

    @property
    def gender(self) -> str:
        return self.speaker[0].lower()


def items_from_manifest(pairs) -> List[Item]:
    return [Item(Path(p.clean).parent.name, Path(p.clean).stem, p.noise, float(p.snr_db),
                 str(p.noisy), str(p.clean)) for p in pairs]


def source(items: Sequence[Item], i: int, condition: str, seed: int = 2019
           ) -> Tuple[str, Optional[int]]:
    """Where file *i* takes its speaker feature from under *condition*.

    Returns ``(kind, j)``: ``('noisy', j)`` the mixture ``items[j]``, ``('clean', j)``
    the clean recording of ``items[j]``, or ``('mean', None)``.
    """
    t = items[i]
    kind = "clean" if condition == "enroll_clean" else "noisy"
    if condition == "self":
        return "noisy", i
    if condition == "clean":
        return "clean", i
    if condition == "train_mean":
        return "mean", None
    rules = {
        "utt_other_mix": lambda s: s.speaker == t.speaker and s.utt == t.utt
        and s.noise != t.noise and s.snr != t.snr,
        "spk_other_utt": lambda s: s.speaker == t.speaker and s.utt != t.utt
        and s.noise == t.noise and s.snr == t.snr,
        "spk_other_utt_noise": lambda s: s.speaker == t.speaker and s.utt != t.utt
        and s.noise != t.noise and s.snr == t.snr,
        "other_same_gender": lambda s: s.speaker != t.speaker and s.gender == t.gender
        and s.noise == t.noise and s.snr == t.snr,
        "other_cross_gender": lambda s: s.gender != t.gender
        and s.noise == t.noise and s.snr == t.snr,
        "enroll_clean": lambda s: s.speaker == t.speaker and s.utt != t.utt,
    }
    if condition not in rules:
        raise ValueError(f"unknown condition {condition!r}; choose from {CONDITIONS}")
    candidates = [j for j, s in enumerate(items) if j != i and rules[condition](s)]
    if not candidates:
        raise ValueError(f"no source for {t.file} under {condition}")
    if kind == "clean":    # one entry per sentence, however many mixtures it has
        first = {}
        for j in candidates:
            first.setdefault(items[j].utt, j)
        candidates = [first[u] for u in sorted(first)]
    rng = np.random.default_rng([seed, i, CONDITIONS.index(condition)])
    return kind, candidates[int(rng.integers(len(candidates)))]


def stratified(items: Sequence[Item], fraction: float, seed: int = 2019) -> List[int]:
    """Indices of a *fraction* of the files, the same share of every talker x noise x SNR cell."""
    if fraction >= 1:
        return list(range(len(items)))
    cells: Dict[tuple, List[int]] = {}
    for j, s in enumerate(items):
        cells.setdefault((s.speaker, s.noise, s.snr), []).append(j)
    rng = np.random.default_rng(seed)
    keep = []
    for key in sorted(cells):
        idx = cells[key]
        k = max(1, int(round(fraction * len(idx))))
        keep += sorted(rng.choice(idx, size=k, replace=False).tolist())
    return sorted(keep)


@torch.no_grad()
def train_mean_speaker(cfg: Config, enhancer: Enhancer) -> np.ndarray:
    """Mean pooled S~ over the first noisy version of every training utterance.

    Read one mixture at a time from ``noisy/train/v0`` (the features file would
    need its 3.6 GB of frames in memory at once). Cached in
    ``runs/<run>/eval_swap/train_mean_speaker.npy``.
    """
    cache = cfg.run_dir / "eval_swap" / "train_mean_speaker.npy"
    if cache.exists():
        return np.load(cache)
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / "train.json")
    first = [p for p in pairs if Path(p.noisy).parts[-4] == "v0"] or pairs
    total = None
    for p in tqdm(first, desc="training-set mean speaker feature"):
        v = enhancer.speaker_vector(kudio.file_load(p.noisy)[0]).double()
        total = v if total is None else total + v
    mean = (total / len(first)).float().cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, mean)
    return mean


def run(cfg: Config, conditions: Sequence[str] = CONDITIONS, fraction: float = 1.0,
        limit: Optional[int] = None, seed: int = 2019,
        metric_names: Sequence[str] = SWAP_METRICS, split: str = "test") -> pd.DataFrame:
    """Score the run's DDAE and its SaDAE under every condition on *split*.

    Writes ``runs/<run>/eval_swap/scores.csv`` (``eval_swap_<split>/`` for
    another split; ``scores_<fraction>.csv`` for a subset) and ``summary.md``.
    """
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / f"{split}.json")
    items = items_from_manifest(pairs)
    chosen = stratified(items, fraction, seed)[:limit]
    names = metrics.available(metric_names)
    spe, ddae = Enhancer(cfg, "spe"), Enhancer(cfg, "ddae")
    mean = train_mean_speaker(cfg, spe) if "train_mean" in conditions else None
    cache: Dict[Tuple[str, int], torch.Tensor] = {}

    def vector(kind: str, j: Optional[int]) -> torch.Tensor:
        if kind == "mean":
            return torch.as_tensor(mean)
        if (kind, j) not in cache:
            path = items[j].noisy if kind == "noisy" else items[j].clean
            cache[(kind, j)] = spe.speaker_vector(kudio.file_load(path)[0])
        return cache[(kind, j)]

    rows = []
    for i in tqdm(chosen, desc="speaker swap"):
        t = items[i]
        clean, sr = kudio.file_load(t.clean)
        noisy, _ = kudio.file_load(t.noisy)
        base = {"file": t.file, "speaker": t.speaker, "noise": t.noise, "snr": t.snr}
        rows.append({**base, "condition": "ddae", "source": "",
                     **metrics.score(clean, ddae(noisy), sr, names)})
        for c in conditions:
            kind, j = source(items, i, c, seed)
            deg = spe(noisy) if c == "self" else spe(noisy, speaker_vec=vector(kind, j))
            src = "train_mean" if kind == "mean" else f"{kind}:{items[j].file}"
            rows.append({**base, "condition": c, "source": src,
                         **metrics.score(clean, deg, sr, names)})

    df = pd.DataFrame(rows)
    out = cfg.run_dir / ("eval_swap" if split == "test" else f"eval_swap_{split}")
    out.mkdir(parents=True, exist_ok=True)
    tag = "" if fraction >= 1 and limit is None else f"_{fraction:g}" + (f"_n{limit}" if limit else "")
    df.to_csv(out / f"scores{tag}.csv", index=False)
    (out / f"summary{tag}.md").write_text(summary(df), encoding="utf-8")
    log.info("speaker swap results written to %s", out)
    return df


def summary(df: pd.DataFrame) -> str:
    """Per condition: mean scores, the gain over the DDAE, and the share of the
    ``self`` gain it keeps (talker-bootstrap 95% intervals)."""
    metric_cols = [m for m in metrics.METRICS if m in df.columns]
    by = {c: g.set_index("file").sort_index() for c, g in df.groupby("condition")}
    ddae, own = by["ddae"], by["self"]
    order = ["ddae"] + [c for c in CONDITIONS if c in by]
    lines = [f"# Speaker-feature swap ({len(ddae)} files)\n",
             "| condition | " + " | ".join(metric_cols) + " |",
             "|---|" + "---|" * len(metric_cols)]
    for c in order:
        lines.append(f"| {c} | " + " | ".join(f"{by[c][m].mean():.4f}" for m in metric_cols) + " |")
    for m in [m for m in ("pesq", "stoi", "estoi", "si_sdr") if m in metric_cols]:
        lines += ["", f"## {m}: gain over the DDAE, and the share of the self gain kept\n",
                  "| condition | gain | 95% CI | kept | 95% CI |", "|---|---|---|---|---|"]
        den = own[m] - ddae[m]
        for c in order[1:]:
            num = by[c][m] - ddae[m]
            g, lo, hi = stats.paired_diff(num, ddae["speaker"])
            r, rlo, rhi = stats.retention(num, den, ddae["speaker"])
            lines.append(f"| {c} | {g:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {r:.2f} | [{rlo:.2f}, {rhi:.2f}] |")
    return "\n".join(lines) + "\n"
