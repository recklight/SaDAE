"""Build the noise sets and the noisy corpora; the mixing is kudio.Synthesizer.

Layout under ``paths.work`` (``data/work/`` by default)::

    noise/test/<name>.wav                the unseen test noises, named as in the config
    noisy/train/v<k>/<dr>/<speaker>/...  'reg': one mixture per clean utterance and version
    noisy/test/<dr>/<speaker>/...        'inc': every clean x noise x SNR
    noisy/test_seen/...                  the same with training noises, if configured
    manifests/{train,test,test_seen}.json  kudio.Pair records; ``clean`` points into data/TIMIT
    prepare.json                         what was built, and how

The clean side is TIMIT itself: Synthesizer takes the SI+SX file list
directly and mirrors it below ``root=`` (kudio >= 3.7). The mixtures are
written as float, so nothing is clipped, and every one is re-measured
afterwards against the SNR it was asked for.
"""
from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path
from typing import Dict, List, Sequence

import kudio
import numpy as np
from tqdm import tqdm

from sadae import timit
from sadae.config import Config
from sadae.noise import load_noise, make_babble, seen_test_noise_files, train_noise_files

log = logging.getLogger(__name__)

#: |measured - requested| SNR above this means a mixture is not what was asked
#: for. Float output leaves only float32 rounding, far below this.
SNR_TOLERANCE_DB = 0.05


def stage_test_noises(cfg: Config, utts: Sequence[timit.Utterance]) -> Dict[str, object]:
    """Write the test noises under their config names; babble is synthesised."""
    src, sr = cfg.path("noise_raw"), cfg.audio.sr
    out = cfg.path("work") / "noise" / "test"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    info: Dict[str, object] = {}
    for name, rel in cfg.data.test_noises.items():
        if rel is None:
            if name != "babble":
                raise ValueError(f"test noise {name!r} has no file; only 'babble' is synthesised")
            y, talkers = make_babble(timit.babble_pool(utts), cfg.data.babble.talkers,
                                     sr, cfg.data.seed)
            info[name] = {"synthesised_from": talkers, "seconds": round(len(y) / sr, 2)}
        else:
            y = load_noise(src / rel, sr)
            info[name] = {"source": rel, "seconds": round(len(y) / sr, 2)}
        kudio.save_wave(out / f"{name}.wav", y, sr)
    return info


def synthesize(clean: Sequence[Path], root: Path, noise, out_dir: Path,
               snrs: Sequence[int], mode: str, seed: int,
               subtype: str = "FLOAT") -> List[kudio.Pair]:
    syx = kudio.Synthesizer([str(p) for p in clean], noise, out_path=str(out_dir),
                            snr_ratio=[int(s) for s in snrs], root=str(root),
                            subtype=subtype)
    syx.syn(mode=mode, seed=seed, overwrite=True)
    if syx.clipped:
        raise RuntimeError(f"{len(syx.clipped)} mixture(s) clipped when written as {subtype}")
    return syx.manifest()


def verify(pairs: Sequence[kudio.Pair]) -> Dict[str, float]:
    """Re-measure every written mixture against its clean file."""
    errors, peaks = [], []
    for p in tqdm(pairs, desc="verify mixtures"):
        clean, _ = kudio.file_load(p.clean)
        noisy, _ = kudio.file_load(p.noisy)
        if len(clean) != len(noisy):
            raise RuntimeError(f"length mismatch: {p.noisy} ({len(noisy)}) vs {p.clean} ({len(clean)})")
        clean = clean.astype(np.float64)
        residual = noisy.astype(np.float64) - clean
        measured = 10 * math.log10(np.mean(clean ** 2) / np.mean(residual ** 2))
        errors.append(abs(measured - p.snr_db))
        peaks.append(float(np.max(np.abs(noisy))))
    worst = int(np.argmax(errors))
    if errors[worst] > SNR_TOLERANCE_DB:
        raise RuntimeError(f"{pairs[worst].noisy}: SNR off by {errors[worst]:.3f} dB "
                           f"(requested {pairs[worst].snr_db} dB)")
    return {"max_snr_error_db": round(float(max(errors)), 5),
            "max_peak": round(float(max(peaks)), 4),
            "past_full_scale": int(sum(pk > 1.0 for pk in peaks))}


def _rotate(items: Sequence, k: int) -> list:
    k %= len(items)
    return list(items[k:]) + list(items[:k])


def synthesize_versions(clean: Sequence[Path], root: Path, noises: Sequence[str],
                        out_root: Path, snrs: Sequence[int], versions: int, seed: int,
                        subtype: str, step: int = 1) -> List[kudio.Pair]:
    """*versions* noisy copies of each utterance, each with its own noise and SNR.

    The way the training set is grown: every utterance mixed several times
    rather than once. Version *k* rotates the noise list by ``k * step`` and
    the SNR list by *k*, so one utterance meets *versions* different noises at
    *versions* different SNRs, and each version is seeded apart so the noise
    crops differ too. kudio's ``'reg'`` pairing pairs utterance *i* with noise
    ``i % n``; with a few noises ``step=1`` already gives every speaker all of
    them, with hundreds a larger step keeps one utterance's versions -- and a
    noise's uses -- apart (``data.noise_order: shuffle``).
    """
    pairs: List[kudio.Pair] = []
    for k in range(versions):
        pairs += synthesize(clean, root, _rotate(noises, k * step), out_root / f"v{k}",
                            _rotate(snrs, k), "reg", seed + k, subtype)
    return pairs


#: what ``prepare`` builds; ``test_seen`` only when ``data.seen_test_noises`` is set
SPLITS = ("train", "test", "test_seen")
#: built only when named: the competing-talker set (``sadae.tsi``) and the
#: held-out LibriSpeech set (``sadae.heldout``)
EXTRA_SPLITS = ("test_tsi", "test_libri")


def run(cfg: Config, splits: Sequence[str] = SPLITS) -> Dict[str, object]:
    """Build *splits* under ``paths.work`` and record them in ``prepare.json``.

    Naming fewer than all splits rebuilds only those and keeps the rest, and
    their entries in ``prepare.json``, as they are: the test sets can be
    rebuilt while a model trains on the training set.
    """
    if cfg.data.corpus == "vbd":            # a fixed corpus of pairs: nothing to mix
        from sadae import vbd
        return vbd.prepare(cfg, [s for s in splits if s != "test_seen"] if splits != SPLITS
                           else vbd.SPLITS)
    unknown = set(splits) - set(SPLITS) - set(EXTRA_SPLITS)
    if unknown:
        raise ValueError(f"unknown split(s): {sorted(unknown)}; choose from {SPLITS + EXTRA_SPLITS}")
    extra = [s for s in splits if s in EXTRA_SPLITS]
    splits = [s for s in splits if s not in EXTRA_SPLITS]
    if extra and not splits:                 # only the extra sets
        from sadae import heldout, tsi
        work = cfg.path("work")
        if not (work / "prepare.json").exists():
            raise FileNotFoundError(f"{work / 'prepare.json'} is missing; run the full prepare first")
        summary = json.loads((work / "prepare.json").read_text(encoding="utf-8"))
        for split in extra:
            summary[split] = (tsi if split == tsi.SPLIT else heldout).prepare(cfg)
        with open(work / "prepare.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        return summary
    if extra:
        raise ValueError(f"build {extra} on their own: prepare --splits {' '.join(extra)}")
    utts = timit.scan(cfg.path("timit"))
    train, test = timit.training_set(utts), timit.core_test_set(utts)
    log.info("TIMIT: %d training / %d core-test utterances", len(train), len(test))
    if (len(train), len(test)) != (3696, 192):
        log.warning("expected 3,696 / 192 utterances as in the paper")

    work = cfg.path("work")
    train_files = train_noise_files(cfg)
    data, subtype = cfg.data, cfg.data.noisy_subtype
    step = max(1, len(train_files) // data.train_versions) if data.noise_order == "shuffle" else 1
    if set(splits) == set(SPLITS):
        shutil.rmtree(work / "clean", ignore_errors=True)   # staged copies of kudio < 3.7
        summary: Dict[str, object] = {"kudio": kudio.__version__, "seed": data.seed,
                                      "subtype": subtype, "noise_order": data.noise_order,
                                      "noise_min_seconds": data.noise_min_seconds}
    else:
        if not (work / "prepare.json").exists():
            raise FileNotFoundError(f"{work / 'prepare.json'} is missing; run the full prepare first")
        summary = json.loads((work / "prepare.json").read_text(encoding="utf-8"))
    if "test" in splits:
        summary["test_noises"] = stage_test_noises(cfg, utts)

    jobs = [("train", train, cfg.path("timit") / "train", [str(p) for p in train_files],
             data.train_snrs, data.train_versions),
            ("test", test, cfg.path("timit") / "test", str(work / "noise" / "test"),
             data.test_snrs, 0)]
    if data.seen_test_noises:          # unseen speakers, noises the model trained on
        jobs.append(("test_seen", test, cfg.path("timit") / "test",
                     [str(p) for p in seen_test_noise_files(cfg, train_files)],
                     data.test_snrs, 0))
    elif "test_seen" in splits and set(splits) != set(SPLITS):
        raise ValueError("test_seen asked for, but data.seen_test_noises is empty")
    jobs = [job for job in jobs if job[0] in splits]

    for split, subset, root, noises, snrs, versions in jobs:
        out = work / "noisy" / split
        shutil.rmtree(out, ignore_errors=True)
        if versions:
            pairs = synthesize_versions([u.wav for u in subset], root, noises, out,
                                        snrs, versions, data.seed, subtype, step)
        else:
            pairs = synthesize([u.wav for u in subset], root, noises, out, snrs,
                               "inc", data.seed, subtype)
        check = verify(pairs)
        kudio.save_manifest(work / "manifests" / f"{split}.json", pairs)
        summary[split] = {"clean_files": len(subset), "versions": versions or None,
                          "noises": sorted({p.noise for p in pairs}), "snrs": list(snrs),
                          "mixtures": len(pairs), **check}
        log.info("%s: %d mixtures from %d utterances, SNR error <= %.5f dB, peak %.3f "
                 "(%d past full scale)", split, len(pairs), len(subset),
                 check["max_snr_error_db"], check["max_peak"], check["past_full_scale"])

    with open(work / "prepare.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary
