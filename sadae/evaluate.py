"""Score Noisy / DDAE / SaDAE on the test set, in the shape of the paper's results.

``runs/<name>/eval/`` gets ``scores.csv`` (one row per file and system) and
``summary.md``: the Table 1 averages next to the paper's, then the breakdowns
by noise (Fig. 6), SNR, and speaker (Fig. 7).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional, Sequence

import kudio
import pandas as pd
from tqdm import tqdm

from sadae import metrics
from sadae.config import Config
from sadae.enhance import Enhancer

log = logging.getLogger(__name__)

SYSTEMS = ("noisy", "ddae", "spe", "mpsenet", "oracle_mask", "oracle_lps")
LABELS = {"noisy": "Noisy", "ddae": "DDAE", "spe": "SaDAE", "mpsenet": "MP-SENet",
          "oracle_mask": "Oracle gain", "oracle_lps": "Oracle LPS"}

#: paper, Table 1
PAPER_TABLE1: Dict[str, Dict[str, float]] = {
    "noisy": {"pesq": 2.0280, "stoi": 0.7493, "sdi": 1.1450},
    "ddae": {"pesq": 2.1987, "stoi": 0.7225, "sdi": 0.7501},
    "spe": {"pesq": 2.3715, "stoi": 0.7815, "sdi": 0.3228},
}


def evaluate(cfg: Config, systems: Sequence[str] = SYSTEMS[:3], limit: Optional[int] = None,
             save_wavs: bool = False, split: str = "test") -> pd.DataFrame:
    """Score *systems* on ``manifests/<split>.json``.

    ``test`` is the paper's set: unseen speakers, unseen noises. ``test_seen``
    keeps the speakers unseen but uses noises from training, which separates
    noise generalisation from speaker generalisation.
    """
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / f"{split}.json")[:limit]
    vbd = cfg.data.corpus == "vbd"
    names = metrics.available(metrics.VB_METRICS + ("pesq", "estoi", "si_sdr", "sdi") if vbd
                              else metrics.METRICS)
    enhancers = {s: _enhancer(cfg, s) for s in systems if s != "noisy"}
    out_dir = cfg.run_dir / ("eval" if split == "test" else f"eval_{split}")
    noisy_root = cfg.path("work") / "noisy" / split

    rows = []
    for p in tqdm(pairs, desc="evaluate"):
        clean, sr = kudio.file_load(p.clean)
        noisy, _ = kudio.file_load(p.noisy)
        for system in systems:
            if system == "noisy":
                deg = noisy
            elif system.startswith("oracle"):              # needs the clean reference
                deg = enhancers[system](noisy, clean)
            else:
                deg = enhancers[system](noisy)
            if save_wavs and system != "noisy":
                kudio.save_wave(cfg.run_dir / "enhanced" / system /
                                Path(p.noisy).relative_to(noisy_root), deg, sr, subtype="FLOAT")
            speaker = _speaker(p.clean) if vbd else Path(p.clean).parent.name
            # several speakers read the same SX sentence, so the file name alone is not unique
            rows.append({"file": f"{speaker}/{Path(p.noisy).name}", "speaker": speaker,
                         "noise": p.noise, "snr": p.snr_db, "system": system,
                         **metrics.score(clean, deg, sr, names)})

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "scores.csv", index=False)
    (out_dir / "summary.md").write_text(summary(df, split, cfg.data.corpus), encoding="utf-8")
    log.info("results written to %s", out_dir)
    return df


def _enhancer(cfg: Config, system: str):
    if system == "mpsenet":                                 # runs/<run>/mpsenet.pt
        from sadae import mpsenet
        return mpsenet.Enhancer(mpsenet.checkpoint_path(cfg.run_dir))
    if system.startswith("oracle"):                        # sadae.oracle, no model files
        from sadae.oracle import Oracle
        return Oracle(cfg, system)
    return Enhancer(cfg, system)


def _markdown(df: pd.DataFrame, digits: int = 4) -> str:
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)] + [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _speaker(clean_path) -> str:
    from sadae.vbd import speaker
    return speaker(clean_path)


def summary(df: pd.DataFrame, split: str = "test", corpus: str = "timit") -> str:
    known = metrics.VB_METRICS + metrics.METRICS if corpus == "vbd" else metrics.METRICS
    metric_cols = [c for c in dict.fromkeys(known) if c in df.columns]
    order = [s for s in SYSTEMS if s in set(df["system"])]
    if corpus == "vbd":
        where = "VoiceBank+DEMAND, 2 unseen talkers, unseen noises"
    else:
        where = {"test": "unseen speakers, unseen noises", "test_seen": "unseen speakers, seen noises",
                 "test_tsi": "unseen speakers, one competing talker (by SNR = SIR)",
                 "test_libri": "held-out: LibriSpeech talkers, unused DEMAND noises"}.get(split, split)
    parts = [f"# Results: {split} ({df['file'].nunique()} files, {where})\n"]

    overall = df.groupby("system")[metric_cols].mean().reindex(order)
    if "noisy" in order and "segsnr" in df.columns:   # segmental-SNR improvement, per file
        base = df[df.system == "noisy"].set_index("file")["segsnr"]
        overall["segsnr_gain"] = [
            (df[df.system == s].set_index("file")["segsnr"] - base).mean() for s in order]
    overall.index = [LABELS[s] for s in order]
    overall.index.name = "system"
    parts += ["## Overall (Table 1)\n", _markdown(overall), ""]

    if corpus == "timit":
        paper = pd.DataFrame(PAPER_TABLE1).T.reindex(order)
        paper.index = [LABELS[s] for s in order]
        paper.index.name = "paper"
        parts += ["Paper, Table 1:\n", _markdown(paper), ""]

    shown = ("pesq_wb", "stoi") if corpus == "vbd" else ("pesq", "stoi")
    for by, title in (("noise", "By noise (Fig. 6)"), ("snr", "By SNR"),
                      ("speaker", "By speaker (Fig. 7)")):
        if df[by].nunique() < 2:
            continue
        for metric in [m for m in shown if m in metric_cols]:
            table = df.pivot_table(index=by, columns="system", values=metric, aggfunc="mean")
            table = table.reindex(columns=order).rename(columns=LABELS)
            parts += [f"## {title}: {metric.upper()}\n", _markdown(table), ""]
    return "\n".join(parts)
