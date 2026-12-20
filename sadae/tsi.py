"""Competing-talker test set ``test_tsi``: each core-test utterance plus one other talker.

The noise-only test sets cannot show the case speaker information is meant
for: a second voice. Here every one of the 192 core-test utterances is mixed
with speech of one interfering talker, once of the same gender and once of the
other, at a signal-to-interferer ratio (SIR) of 0, 5 and 10 dB: 1,152 mixtures.

* Interferers are TIMIT test talkers outside the core test (SI and SX), so no
  enhancement network or SFE was trained on them. (The SFE's ``sfe-eval dev``
  set reads the same talkers; the v5 data take their babble from NOISEX-92.)
* For each target and gender relation, one talker is drawn; their sentences
  are concatenated in a random order and a random crop of the target's length
  is taken, so the interference is continuous speech, not a looped sentence.
  The three SIRs reuse that crop, so the SIR is the only thing that changes.
* Mixing follows ``kudio.Synthesizer`` (and ``sadae.mixer``): the crop's DC is
  removed and it is scaled so target power / interferer power over the whole
  utterance is the SIR. Mixtures are written as float.

Manifest records (``manifests/test_tsi.json``): ``noise`` is ``talker_same`` or
``talker_cross``, ``snr_db`` the SIR. Every draw is in ``prepare_tsi.json``.
"""
from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Dict, List, Sequence

import kudio
import numpy as np

from sadae import timit
from sadae.config import Config

log = logging.getLogger(__name__)

SPLIT = "test_tsi"
SIRS = (0, 5, 10)
RELATIONS = ("same", "cross")


def gender(speaker: str) -> str:
    return speaker[0].lower()


def mix(target: np.ndarray, interferer: np.ndarray, sir_db: float) -> np.ndarray:
    """*target* plus the DC-free *interferer* scaled to *sir_db* (whole-utterance power)."""
    t = np.asarray(target, np.float64)
    i = np.asarray(interferer, np.float64)
    if len(i) != len(t):
        raise ValueError("crop the interferer to the target's length first")
    i = i - i.mean()
    gain = np.sqrt(np.mean(t ** 2) / 10 ** (sir_db / 10) / np.mean(i ** 2))
    return (t + gain * i).astype(np.float32)


def draw(targets: Sequence[timit.Utterance], pool: Sequence[timit.Utterance],
         seed: int) -> List[Dict]:
    """Interferer talker, sentence order and crop start for every target x relation.

    Crop starts are drawn later, once the lengths are known: here only the
    talker and the order; the generator for each draw is seeded by
    (seed, target index, relation), so adding targets does not move others.
    """
    talkers: Dict[str, List[timit.Utterance]] = {}
    for u in pool:
        talkers.setdefault(u.speaker, []).append(u)
    by_gender = {g: sorted(s for s in talkers if gender(s) == g) for g in ("f", "m")}
    plan = []
    for i, t in enumerate(targets):
        for r, relation in enumerate(RELATIONS):
            g = gender(t.speaker) if relation == "same" else \
                {"f": "m", "m": "f"}[gender(t.speaker)]
            rng = np.random.default_rng([seed, i, r])
            speaker = by_gender[g][int(rng.integers(len(by_gender[g])))]
            utts = sorted(talkers[speaker], key=lambda u: u.key)
            order = [utts[k] for k in rng.permutation(len(utts))]
            plan.append({"target": t, "relation": relation, "speaker": speaker,
                         "order": order, "u": float(rng.random())})
    return plan


def prepare(cfg: Config) -> Dict[str, object]:
    """Write ``noisy/test_tsi`` and ``manifests/test_tsi.json`` under ``paths.work``."""
    utts = timit.scan(cfg.path("timit"))
    targets = timit.core_test_set(utts)
    pool = timit.babble_pool(utts)          # test talkers outside the core test
    if {u.speaker for u in pool} & {u.speaker for u in targets}:
        raise RuntimeError("interferer pool overlaps the core test")
    work = cfg.path("work")
    out = work / "noisy" / SPLIT
    shutil.rmtree(out, ignore_errors=True)
    root = cfg.path("timit") / "test"
    pairs, record = [], []
    for d in draw(targets, pool, cfg.data.seed):
        t = d["target"]
        clean, sr = kudio.file_load(t.wav)
        if sr != cfg.audio.sr:
            raise ValueError(f"{t.wav}: {sr} Hz")
        speech = np.concatenate([kudio.file_load(u.wav)[0] for u in d["order"]])
        if len(speech) < len(clean):          # never with TIMIT (8 sentences vs 1)
            speech = np.tile(speech, int(np.ceil(len(clean) / len(speech))))
        start = int(d["u"] * (len(speech) - len(clean) + 1))
        crop = speech[start:start + len(clean)]
        rel = Path(t.wav).relative_to(root)
        for sir in SIRS:
            path = out / rel.parent / f"{rel.stem}_talker_{d['relation']}_sir{sir}.wav"
            kudio.save_wave(path, mix(clean, crop, sir), sr, subtype=cfg.data.noisy_subtype)
            pairs.append(kudio.Pair(noisy=str(path), clean=str(t.wav),
                                    noise=f"talker_{d['relation']}", snr_db=float(sir)))
        record.append({"target": t.key, "relation": d["relation"], "interferer": d["speaker"],
                       "sentences": [u.key for u in d["order"]], "start": start,
                       "samples": len(clean)})
    from sadae.prepare import verify            # the same re-measurement as the other sets
    check = verify(pairs)
    kudio.save_manifest(work / "manifests" / f"{SPLIT}.json", pairs)
    summary = {"targets": len(targets), "interferer_talkers": len({u.speaker for u in pool}),
               "sirs": list(SIRS), "relations": list(RELATIONS), "mixtures": len(pairs),
               "seed": cfg.data.seed, **check}
    with open(work / f"prepare_{SPLIT}.json", "w", encoding="utf-8") as fh:
        json.dump({**summary, "draws": record}, fh, indent=1)
    log.info("%s: %d mixtures, SIR error <= %.5f dB", SPLIT, len(pairs), check["max_snr_error_db"])
    return summary
