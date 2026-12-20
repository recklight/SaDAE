"""Held-out test set ``test_libri``: LibriSpeech talkers in noises no system has met.

Every design decision so far was taken while looking at the TIMIT core test, so
that set is a development set. This one is defined here, frozen on 2026-10-27
before any system was scored on it, and each system is scored on it once.

Clean speech: LibriSpeech test-clean (Panayotov et al., 2015; CC BY 4.0), its 40
talkers (20 female, 20 male), 8 utterances each between 2 and 10 s, drawn with
``data.seed``: 320 utterances. TIMIT is recorded much quieter (median -36.5 LUFS
over the training utterances) and the networks' input statistics are level
dependent, so every utterance is loudness-normalised to that level. The copies go
to ``<work>/clean_libri/<g><id>/<id>-<chapter>-<utt>.wav``: the talker folder is
the gender letter plus the LibriSpeech id, the TIMIT convention the swap test and
the probes read the gender from.

Noise: channel 1 of four DEMAND environments (Thiemann et al., 2013; CC BY 4.0)
that no system trained or was tested on: PSTATION (station), SPSQUARE (public
square), OMEETING (meeting room, voices), DKITCHEN (kitchen). Their share of
power in 300-3400 Hz is 20.6 / 4.5 / 47.9 / 6.6% (STRAFFIC, already in ``test``,
6.5%; the excluded TCAR 0.03%).

Mixtures: every utterance x noise x SNR -5 / 0 / 5 / 10 dB (``kudio.Synthesizer``
``'inc'``, like ``test``): 5,120, written as float, under ``noisy/test_libri`` with
``manifests/test_libri.json``.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List

import kudio
import numpy as np
import soundfile as sf

from sadae.config import Config

log = logging.getLogger(__name__)

SPLIT = "test_libri"
LIBRI = Path("data/librispeech/LibriSpeech")
NOISES = {"station": "demand/PSTATION/ch01.wav", "square": "demand/SPSQUARE/ch01.wav",
          "meeting": "demand/OMEETING/ch01.wav", "kitchen": "demand/DKITCHEN/ch01.wav"}
SNRS = (-5, 0, 5, 10)
PER_TALKER = 8
SECONDS = (2.0, 10.0)
#: median loudness of the TIMIT training utterances (every 4th of 3,696), 2026-10-27
TARGET_LUFS = -36.5


def talkers(root: Path = LIBRI) -> Dict[str, str]:
    """``{id: 'f'|'m'}`` of the test-clean talkers, from SPEAKERS.TXT."""
    out = {}
    for line in (root / "SPEAKERS.TXT").read_text(encoding="utf-8").splitlines():
        if line.startswith(";"):
            continue
        cells = [c.strip() for c in line.split("|")]
        if len(cells) > 2 and cells[2] == "test-clean":
            out[cells[0]] = cells[1].lower()
    return out


def choose(root: Path, seed: int) -> List[Path]:
    """*PER_TALKER* utterances of every talker, between *SECONDS*, seeded per talker."""
    chosen = []
    for k, (spk, _) in enumerate(sorted(talkers(root).items())):
        files = sorted((root / "test-clean" / spk).glob("*/*.flac"))
        ok = [f for f in files if SECONDS[0] <= sf.info(str(f)).duration <= SECONDS[1]]
        if len(ok) < PER_TALKER:
            raise RuntimeError(f"talker {spk}: only {len(ok)} utterances of {SECONDS} s")
        rng = np.random.default_rng([seed, k])
        chosen += [ok[i] for i in sorted(rng.choice(len(ok), PER_TALKER, replace=False))]
    return chosen


def prepare(cfg: Config) -> Dict[str, object]:
    from sadae.noise import load_noise
    from sadae.prepare import synthesize, verify

    sr, work = cfg.audio.sr, cfg.path("work")
    gender = talkers(LIBRI)
    if (sum(g == "f" for g in gender.values()), len(gender)) != (20, 40):
        raise RuntimeError("expected the 40 test-clean talkers, 20 of them female")
    clean_root, noise_dir = work / "clean_libri", work / "noise" / SPLIT
    out = work / "noisy" / SPLIT
    for d in (clean_root, noise_dir, out):
        shutil.rmtree(d, ignore_errors=True)
    noise_dir.mkdir(parents=True)
    for name, rel in NOISES.items():
        kudio.save_wave(noise_dir / f"{name}.wav", load_noise(cfg.path("noise_raw") / rel, sr), sr)

    clean, record = [], []
    for f in choose(LIBRI, cfg.data.seed):
        spk = f.name.split("-")[0]
        y, fs = kudio.file_load(str(f))
        if fs != sr:
            raise ValueError(f"{f}: {fs} Hz")
        before = kudio.loudness(y, sr)
        y = kudio.normalize_lufs(y, sr, lufs=TARGET_LUFS)
        path = clean_root / f"{gender[spk]}{spk}" / f"{f.stem}.wav"
        kudio.save_wave(path, y, sr, subtype="FLOAT")
        clean.append(path)
        record.append({"source": f.relative_to(LIBRI).as_posix(), "lufs_before": round(before, 2),
                       "seconds": round(len(y) / sr, 3), "peak": round(float(np.abs(y).max()), 4)})
    pairs = synthesize(clean, clean_root, str(noise_dir), out, SNRS, "inc", cfg.data.seed,
                       cfg.data.noisy_subtype)
    check = verify(pairs)
    kudio.save_manifest(work / "manifests" / f"{SPLIT}.json", pairs)
    summary = {"utterances": len(clean), "talkers": len(gender), "noises": NOISES,
               "snrs": list(SNRS), "mixtures": len(pairs), "target_lufs": TARGET_LUFS,
               "seconds_total": round(sum(r["seconds"] for r in record), 1),
               "seed": cfg.data.seed, **check}
    with open(work / f"prepare_{SPLIT}.json", "w", encoding="utf-8") as fh:
        json.dump({**summary, "utterances_used": record}, fh, indent=1)
    log.info("%s: %d mixtures of %d utterances, SNR error <= %.5f dB", SPLIT, len(pairs),
             len(clean), check["max_snr_error_db"])
    return summary
