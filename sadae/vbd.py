"""VoiceBank+DEMAND (Valentini-Botinhao et al.), the standard enhancement benchmark.

28 training talkers (11,572 noisy / clean pairs, SNR 0 / 5 / 10 / 15 dB, ten
noises) and 2 test talkers (824 pairs, 2.5 / 7.5 / 12.5 / 17.5 dB, five other
DEMAND noises), released at 48 kHz (Edinburgh DataShare 10283/2791, CC BY 4.0).
The literature resamples to 16 kHz and trains on the given pairs.

``prepare`` (for ``data.corpus: vbd``) builds, under ``paths.work``::

    clean/<split>/<file>.wav, noisy/<split>/<file>.wav   16 kHz float copies
    noise/train/<file>.wav            noisy - clean of every training pair, so
                                      dynamic mixing can remix the corpus' own noise
    manifests/{train,test}.json       kudio.Pair: ``noise`` = 'vbd', ``snr_db`` =
                                      the nominal SNR nearest to the measured one
    prepare.json                      what was built, and the SNR check

Resampling is kudio's (librosa underneath), done once here so that training and
evaluation read the same 16 kHz audio.
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Dict, List, Sequence

import kudio
import numpy as np
from tqdm import tqdm

from sadae.config import Config

log = logging.getLogger(__name__)

#: split -> (clean folder, noisy folder) as unzipped
FOLDERS = {"train": ("clean_trainset_28spk_wav", "noisy_trainset_28spk_wav"),
           "test": ("clean_testset_wav", "noisy_testset_wav")}
#: the SNRs each split was mixed at
NOMINAL_SNRS = {"train": (0.0, 5.0, 10.0, 15.0), "test": (2.5, 7.5, 12.5, 17.5)}
#: |measured - nominal| above this is reported; mixing used active speech level,
#: so the whole-file power ratio only lands near the nominal value
SNR_REPORT_DB = 2.5
SPLITS = ("train", "test")


def speaker(path) -> str:
    """Talker of a VoiceBank file: ``p226_001.wav`` -> ``p226``."""
    return Path(path).stem.split("_")[0]


def nominal_snr(measured: float, split: str) -> float:
    """The split's mixing SNR closest to a measured whole-file SNR."""
    return min(NOMINAL_SNRS[split], key=lambda s: abs(s - measured))


def _power_snr(clean: np.ndarray, noise: np.ndarray) -> float:
    pc, pn = float(np.mean(clean.astype(np.float64) ** 2)), float(np.mean(noise.astype(np.float64) ** 2))
    return 10 * math.log10(pc / pn) if pn > 0 else float("inf")


def prepare(cfg: Config, splits: Sequence[str] = SPLITS) -> Dict[str, object]:
    """Resample *splits* to ``audio.sr``, write the manifests and the training noises."""
    unknown = set(splits) - set(SPLITS)
    if unknown:
        raise ValueError(f"unknown split(s) for VoiceBank+DEMAND: {sorted(unknown)}")
    src, work, sr = cfg.path("vbd"), cfg.path("work"), cfg.audio.sr
    summary_path = work / "prepare.json"
    summary: Dict[str, object] = json.loads(summary_path.read_text(encoding="utf-8")) \
        if summary_path.exists() else {}
    summary.update({"corpus": "vbd", "kudio": kudio.__version__, "sr": sr})
    for split in splits:
        clean_dir, noisy_dir = (src / f for f in FOLDERS[split])
        if not clean_dir.is_dir() or not noisy_dir.is_dir():
            raise FileNotFoundError(f"{clean_dir} / {noisy_dir} missing: unzip the "
                                    f"VoiceBank+DEMAND archives into {src}")
        noisy_files = sorted(noisy_dir.glob("*.wav"))
        if not noisy_files:
            raise FileNotFoundError(f"no .wav files in {noisy_dir}")
        pairs: List[kudio.Pair] = []
        off = []
        for nf in tqdm(noisy_files, desc=f"vbd {split}"):
            cf = clean_dir / nf.name
            clean, _ = kudio.file_load(cf, sr=sr)
            noisy, _ = kudio.file_load(nf, sr=sr)
            if len(clean) != len(noisy):
                raise RuntimeError(f"{nf.name}: {len(noisy)} noisy vs {len(clean)} clean samples")
            out_c = work / "clean" / split / nf.name
            out_n = work / "noisy" / split / nf.name
            kudio.save_wave(out_c, clean, sr, subtype="FLOAT")
            kudio.save_wave(out_n, noisy, sr, subtype="FLOAT")
            noise = noisy.astype(np.float64) - clean.astype(np.float64)
            if split == "train":
                kudio.save_wave(work / "noise" / "train" / nf.name, noise.astype(np.float32),
                                sr, subtype="FLOAT")
            measured = _power_snr(clean, noise)
            snr = nominal_snr(measured, split)
            off.append(abs(measured - snr))
            pairs.append(kudio.Pair(noisy=str(out_n), clean=str(out_c), noise="vbd", snr_db=snr))
        kudio.save_manifest(work / "manifests" / f"{split}.json", pairs)
        far = int(sum(o > SNR_REPORT_DB for o in off))
        summary[split] = {"pairs": len(pairs), "speakers": sorted({speaker(p.clean) for p in pairs}),
                          "snr_counts": {str(s): sum(p.snr_db == s for p in pairs)
                                         for s in NOMINAL_SNRS[split]},
                          "max_snr_offset_db": round(float(max(off)), 3),
                          "files_off_by_more_than_db": {str(SNR_REPORT_DB): far}}
        log.info("vbd %s: %d pairs, %d talkers, %d files' measured SNR > %.1f dB from nominal",
                 split, len(pairs), len(summary[split]["speakers"]), far, SNR_REPORT_DB)
    work.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
