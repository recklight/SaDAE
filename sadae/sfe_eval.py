"""How good is an SFE? Speaker identification and speaker-embedding quality.

The SFE (paper Sec. 3.1) classifies each noisy frame as one of the 462
training talkers or as non-speech; its last hidden layer -- the penultimate
layer -- is the speaker feature S~. Its training log only shows how well it
classifies frames like the ones it trains on. SaDAE needs more: a feature that
tells talkers apart in noise, including talkers it has never heard. This
module reads SFE checkpoints three ways.

closed set
    Held-out utterances of the training talkers (the utterance split the SFE
    trained with), clean and in all their noisy versions: speaker accuracy on
    speech frames, non-speech detection, and utterance accuracy from the
    speech-weighted mean posterior.
SA sentences (``sa``)
    The same scores on SA1 + SA2 of all 462 training talkers, which the paper
    never trains on: 924 utterances, two per class, the same two sentences
    for everyone -- the SFE's accuracy as a classifier, untouched by
    checkpoint selection. Clean, with the training noises, and with the test
    noises (report only).
memorisation
    A sample of *training* utterances: clean, in their training mixture
    (version 0), and remixed with a fresh crop of the same noise at the same
    SNR (``kudio.add_noise_snr``, the Synthesizer's SNR definition). Training
    mixture far above the remix: the SFE memorised noise realisations.
    Training utterances far above held-out ones: it memorised utterances.
open set
    Unseen talkers. Each utterance's speech-weighted mean of S~ (a d-vector,
    paper ref. [32]), centred per condition, is compared by cosine: equal
    error rate over all same-condition pairs, leave-one-out nearest-talker
    accuracy within a condition, and -- for noisy conditions -- the talker
    found among the clean utterances (is the feature noise-robust?).
    ``dev``: TIMIT test talkers outside the core test set and the babble,
    remixed here with the training noises; meant for choosing between SFEs.
    ``core``: the core test talkers in the evaluation sets ``test`` (unseen
    noises) and ``test_seen``; for reporting only.

Features follow the enhancement path (kudio STFT -> the SFE run's own
Standardizer -> ``kudio.stack_context``), so they double as a check that
training and inference prepare the input the same way.
"""
from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import kudio
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sadae import timit
from sadae.config import Config
from sadae.data import held_out_utterances
from sadae.features import logspec, make_stft
from sadae.noise import load_noise, train_noise_files
from sadae.speaker import pool, speech_weight
from sadae.train import load_model

log = logging.getLogger(__name__)

#: training SNRs grouped for the closed-set breakdown
SNR_BANDS = ((-10, -6), (-5, -1), (0, 4), (5, 10))
#: training utterances read for the memorisation check
TRAIN_SAMPLE = 400
#: SNRs of the dev and SA mixtures: the test SNRs
DEV_SNRS = (-5, 0, 5, 10)
#: sets read as speaker classification (talker = SFE class) rather than as embeddings
CLOSED_SETS = frozenset({"closed", "sa"})


class Probe:
    """One SFE checkpoint with the input statistics it was trained on."""

    def __init__(self, run_dir: Path, fallback_std: Path, device: torch.device):
        self.name = run_dir.name
        self.sfe, ckpt = load_model(run_dir / "sfe.pt", device)
        self.epoch = ckpt["epoch"]
        #: talker of each speaker class (class k is ``speakers[k - 1]``)
        self.speakers = ckpt.get("speakers")
        conf = ckpt["config"]
        self.context = conf["features"]["context"]
        self.val_split = conf["train"].get("val_split", "frame")
        self.val_fraction = conf["train"]["val_fraction"]
        self.seed = conf["train"]["seed"]
        #: how many noisy versions of each utterance it trained on
        self.train_versions = conf["data"].get("train_versions", 1)
        std = run_dir / "standardizer.npz"
        self.std = kudio.Standardizer.load(std if std.exists() else fallback_std)
        self.device = device

    def held_out(self, n_utt: int) -> set:
        """Training utterances this SFE never saw (none with a frame split)."""
        if self.val_split != "utterance":
            return set()
        return {int(u) for u in held_out_utterances(n_utt, self.val_fraction, self.seed)}

    @torch.no_grad()
    def read(self, spec: np.ndarray, labels: np.ndarray, speaker: int = 0):
        """``(scores, d-vector)`` of one utterance's log-power spectrum.

        *labels* are the per-frame classes of the clean speech (0 = non-speech);
        only their speech/non-speech split is used unless *speaker* names the
        talker's class, which enables the classification scores.
        """
        x = kudio.stack_context(self.std.transform(spec), self.context, pad="edge")
        x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
        emb, logits = self.sfe.features(x)
        logits = logits.float()
        post = F.softmax(logits, -1)
        w = speech_weight(logits)
        speech = torch.as_tensor(labels > 0, device=self.device)
        scores = {"frames": len(labels), "speech_frames": int(speech.sum()),
                  "ns_correct": int(((post[:, 0] > 0.5) != speech).sum())}
        if speaker:
            guess = logits[:, 1:].argmax(1) + 1           # among the talkers only
            scores["spk_correct"] = int((guess[speech] == speaker).sum())
            scores["utt_correct"] = int(pool(post, w)[0, 1:].argmax().item() + 1 == speaker)
        return scores, pool(emb, w)[0].cpu().numpy()


# --------------------------------------------------------------------- items

Item = Tuple[Dict, np.ndarray, np.ndarray, List[str]]   # meta, spec, labels, probe names


def _closed_items(cfg: Config, probes: Sequence[Probe], stft) -> Iterator[Item]:
    """Held-out and sampled training utterances, clean and noisy."""
    work = cfg.path("work")
    by_clean = defaultdict(list)
    for p in kudio.load_manifest(work / "manifests" / "train.json"):
        by_clean[p.clean].append(p)          # manifest order is version order
    utterances = sorted(by_clean)
    with np.load(work / "features" / "train.npz") as z:   # reads only these members
        offsets, labels, keys = z["offsets"], z["labels"], z["keys"]
    root = cfg.path("timit") / "train"
    if [Path(u).relative_to(root).with_suffix("").as_posix() for u in utterances] != list(keys):
        raise RuntimeError("train.npz does not match manifests/train.json; rerun features")

    n_utt = len(utterances)
    held = {p.name: p.held_out(n_utt) for p in probes}
    any_held = set().union(*held.values())
    rest = np.setdiff1d(np.arange(n_utt), sorted(any_held))
    sample = set(np.random.default_rng(cfg.data.seed)
                 .choice(rest, min(TRAIN_SAMPLE, len(rest)), replace=False).tolist())
    noises = {p.stem: p for p in train_noise_files(cfg)}
    noise_cache: Dict[str, np.ndarray] = {}

    for u in tqdm(sorted(any_held | sample), desc="closed set"):
        lab = labels[offsets[u]:offsets[u + 1]]
        speaker = int(lab.max())
        if u in sample:
            subset, names = "train", [p.name for p in probes]
        else:
            subset, names = "held_out", [p.name for p in probes if u in held[p.name]]
        meta = {"set": "closed", "subset": subset, "utt": u, "speaker": speaker}
        clean, sr = kudio.file_load(utterances[u])
        yield {**meta, "cond": "clean", "snr": None, "noise": None}, \
            logspec(stft, clean), lab, names
        versions = by_clean[utterances[u]]
        for v, pair in enumerate(versions[:1] if subset == "train" else versions):
            noisy, _ = kudio.file_load(pair.noisy)
            yield {**meta, "cond": f"v{v}", "version": v, "snr": pair.snr_db,
                   "noise": pair.noise}, logspec(stft, noisy), lab, names
        if subset == "train":
            pair = versions[0]
            if pair.noise not in noise_cache:
                noise_cache[pair.noise] = load_noise(noises[pair.noise], sr)
            remix = kudio.add_noise_snr(clean, noise_cache[pair.noise], pair.snr_db,
                                        seed=100_000 + u)
            yield {**meta, "cond": "remix", "snr": pair.snr_db, "noise": pair.noise}, \
                logspec(stft, remix), lab, names


def _vad_labels(cfg: Config, clean: np.ndarray, sr: int) -> np.ndarray:
    """Speech (1) / non-speech (0) per frame, as the training labels were made."""
    return kudio.vad_frames(clean, sr, hop_length=cfg.audio.hop_length,
                            n_fft=cfg.audio.n_fft).astype(np.int64)


def _sa_items(cfg: Config, probes: Sequence[Probe], stft) -> Iterator[Item]:
    """SA1/SA2 of the training talkers: clean, with training noises, with test noises.

    Utterance *i* at the *j*-th SNR gets training noise ``(i + j) % n`` of
    :func:`~sadae.noise.train_noise_files`, as in dev, and every test noise
    staged by ``prepare``; each crop is seeded per mixture.
    """
    names = [p.name for p in probes]
    with np.load(cfg.path("work") / "features" / "train.npz") as z:
        speakers = [str(s) for s in z["speakers"]]
    for p in probes:
        if p.speakers is not None and list(p.speakers) != speakers:
            raise RuntimeError(f"runs/{p.name} has other speaker classes than train.npz")
    class_of = {s: k + 1 for k, s in enumerate(speakers)}
    noise_files = train_noise_files(cfg)
    seen = [load_noise(f, cfg.audio.sr) for f in noise_files]
    test_dir = cfg.path("work") / "noise" / "test"
    unseen = {name: kudio.file_load(test_dir / f"{name}.wav")[0] for name in cfg.data.test_noises}
    utts = timit.calibration_set(timit.scan(cfg.path("timit")))
    for i, u in enumerate(tqdm(utts, desc="closed set: sa")):
        clean, sr = kudio.file_load(u.wav)
        lab = _vad_labels(cfg, clean, sr)
        meta = {"set": "sa", "speaker": class_of[u.speaker], "utt": u.key}
        yield {**meta, "cond": "clean", "snr": None, "noise": None}, logspec(stft, clean), lab, names
        for j, snr in enumerate(DEV_SNRS):
            k = (i + j) % len(seen)
            mix = kudio.add_noise_snr(clean, seen[k], snr, seed=300_000 + 10 * i + j)
            yield {**meta, "cond": f"seen/{snr}", "snr": snr, "noise": noise_files[k].stem,
                   "split": "seen"}, logspec(stft, mix), lab, names
            for m, (noise, y) in enumerate(unseen.items()):
                seed = 400_000 + (len(DEV_SNRS) * i + j) * len(unseen) + m
                mix = kudio.add_noise_snr(clean, y, snr, seed=seed)
                yield {**meta, "cond": f"unseen/{noise}/{snr}", "snr": snr, "noise": noise,
                       "split": "unseen"}, logspec(stft, mix), lab, names


def _core_items(cfg: Config, probes: Sequence[Probe], stft) -> Iterator[Item]:
    """The core test talkers: clean, and every file of ``test`` and ``test_seen``."""
    names = [p.name for p in probes]
    by_clean = defaultdict(list)
    for split in ("test", "test_seen"):
        path = cfg.path("work") / "manifests" / f"{split}.json"
        if path.exists():
            for p in kudio.load_manifest(path):
                by_clean[p.clean].append((split, p))
    for clean_path in tqdm(sorted(by_clean), desc="open set: core"):
        clean, sr = kudio.file_load(clean_path)
        lab = _vad_labels(cfg, clean, sr)
        meta = {"set": "core", "speaker": Path(clean_path).parent.name, "utt": clean_path}
        yield {**meta, "cond": "clean", "snr": None, "noise": None}, logspec(stft, clean), lab, names
        for split, p in by_clean[clean_path]:
            noisy, _ = kudio.file_load(p.noisy)
            yield {**meta, "cond": f"{split}/{p.noise}/{p.snr_db}", "snr": p.snr_db,
                   "noise": p.noise, "split": split}, logspec(stft, noisy), lab, names


def dev_talkers(cfg: Config) -> List[timit.Utterance]:
    """SI + SX of the TIMIT test talkers in neither the core test nor the babble."""
    prep = json.loads((cfg.path("work") / "prepare.json").read_text(encoding="utf-8"))
    babble = set(prep["test_noises"].get("babble", {}).get("synthesised_from", []))
    return [u for u in timit.babble_pool(timit.scan(cfg.path("timit"))) if u.speaker not in babble]


def _dev_items(cfg: Config, probes: Sequence[Probe], stft) -> Iterator[Item]:
    """Dev talkers clean and with the training noises at the test SNRs.

    Utterance *i* at the *j*-th SNR gets training noise ``(i + j) % n`` of
    :func:`~sadae.noise.train_noise_files`, so each SNR meets every noise (in
    random order under ``data.noise_order: shuffle``, so one talker's
    utterances do not get neighbouring files of a corpus); the crop is seeded
    per (utterance, SNR).
    """
    names = [p.name for p in probes]
    noise_files = train_noise_files(cfg)
    noise = [load_noise(f, cfg.audio.sr) for f in noise_files]
    for i, u in enumerate(tqdm(dev_talkers(cfg), desc="open set: dev")):
        clean, sr = kudio.file_load(u.wav)
        lab = _vad_labels(cfg, clean, sr)
        meta = {"set": "dev", "speaker": u.speaker, "utt": u.key}
        yield {**meta, "cond": "clean", "snr": None, "noise": None}, logspec(stft, clean), lab, names
        for j, snr in enumerate(DEV_SNRS):
            k = (i + j) % len(noise)
            mix = kudio.add_noise_snr(clean, noise[k], snr, seed=200_000 + 10 * i + j)
            yield {**meta, "cond": f"seen/{snr}", "snr": snr, "noise": noise_files[k].stem}, \
                logspec(stft, mix), lab, names


# ------------------------------------------------------------------- metrics

def eer(target: np.ndarray, nontarget: np.ndarray) -> float:
    """Equal error rate of similarity scores (higher = more alike)."""
    t, n = np.sort(target), np.sort(nontarget)
    thresholds = np.concatenate([t, n])
    frr = np.searchsorted(t, thresholds, side="left") / len(t)        # targets below
    far = 1.0 - np.searchsorted(n, thresholds, side="left") / len(n)  # non-targets at/above
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def _unit(e: np.ndarray) -> np.ndarray:
    """Centre a set of embeddings and scale each to unit length.

    S~ is a ReLU output, all non-negative, so raw cosines are all large and
    dominated by the shared mean; centring is the usual d-vector practice.
    """
    e = e - e.mean(0, keepdims=True)
    return e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)


def pair_eer(e: np.ndarray, speaker: Sequence[str]) -> float:
    """EER over all pairs of one condition, embeddings already unit."""
    s = e @ e.T
    i, j = np.triu_indices(len(e), k=1)
    spk = np.asarray(speaker)
    same = spk[i] == spk[j]
    return eer(s[i, j][same], s[i, j][~same])


def nearest_talker(test: np.ndarray, test_spk: Sequence[str], test_utt: Sequence[str],
                   enrol: np.ndarray, enrol_spk: Sequence[str],
                   enrol_utt: Sequence[str]) -> float:
    """Accuracy of naming each test talker by the closest enrolment centroid.

    The test utterance itself never enrols: when it appears among the
    enrolment utterances (leave-one-out, or its clean version), its own
    talker's centroid is taken without it. Embeddings already unit.
    """
    talkers = sorted(set(enrol_spk))
    index = {s: k for k, s in enumerate(talkers)}
    e_idx = np.array([index[s] for s in enrol_spk])
    sums = np.zeros((len(talkers), enrol.shape[1]))
    np.add.at(sums, e_idx, enrol)
    count = np.bincount(e_idx, minlength=len(talkers)).astype(float)
    cent = sums / count[:, None]
    scores = test @ (cent / np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-12)).T
    where = {u: j for j, u in enumerate(enrol_utt)}
    for i, u in enumerate(test_utt):
        j = where.get(u)
        if j is None:
            continue
        k = e_idx[j]
        if count[k] == 1:          # its talker has nothing else to enrol with
            scores[i, k] = -np.inf
        else:
            own = (sums[k] - enrol[j]) / (count[k] - 1)
            scores[i, k] = test[i] @ own / max(np.linalg.norm(own), 1e-12)
    truth = np.array([index.get(s, -1) for s in test_spk])
    return float(np.mean(scores.argmax(1) == truth))


def _open_metrics(df: pd.DataFrame, dvec: np.ndarray) -> pd.DataFrame:
    """Per condition: EER, leave-one-out and clean-enrolled talker accuracy."""
    rows = []
    for (probe, set_), part in df.groupby(["probe", "set"]):
        clean = part[part.cond == "clean"]
        e_clean = _unit(dvec[clean.index])
        for cond, c in part.groupby("cond"):
            e = _unit(dvec[c.index])
            row = {"probe": probe, "set": set_, "cond": cond, "snr": c.snr.iloc[0],
                   "split": c.get("split", pd.Series([None])).iloc[0],
                   "noise": None if cond == "clean" else
                   c.noise.iloc[0] if c.noise.nunique() == 1 else "mixed",
                   "n": len(c), "eer": pair_eer(e, c.speaker.tolist()),
                   "loo_acc": nearest_talker(e, c.speaker.tolist(), c.utt.tolist(),
                                             e, c.speaker.tolist(), c.utt.tolist()),
                   "ns_acc": c.ns_correct.sum() / c.frames.sum()}
            if cond != "clean":
                row["clean_enrolled_acc"] = nearest_talker(
                    e, c.speaker.tolist(), c.utt.tolist(),
                    e_clean, clean.speaker.tolist(), clean.utt.tolist())
            rows.append(row)
    return pd.DataFrame(rows)


def _band(snr) -> Optional[str]:
    if snr is None or pd.isna(snr):
        return None
    for lo, hi in SNR_BANDS:
        if lo <= snr <= hi:
            return f"{lo}..{hi}"
    return "other"


def summarise(df: pd.DataFrame, open_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """The headline numbers of each probe."""
    out: Dict[str, Dict[str, float]] = {}

    def acc(part: pd.DataFrame, kind: str) -> float:
        if part.empty:
            return float("nan")
        if kind == "utt":
            return float(part.utt_correct.mean())
        if kind == "frame":
            return float(part.spk_correct.sum() / part.speech_frames.sum())
        return float(part.ns_correct.sum() / part.frames.sum())

    for probe, part in df[df.set == "closed"].groupby("probe"):
        ho, tr = part[part.subset == "held_out"], part[part.subset == "train"]
        ho_noisy = ho[ho.cond != "clean"]
        s = {"held_out_utts": int(ho.utt.nunique())}
        for name, p in (("ho_clean", ho[ho.cond == "clean"]), ("ho_noisy", ho_noisy),
                        ("tr_clean", tr[tr.cond == "clean"]), ("tr_mix", tr[tr.cond == "v0"]),
                        ("tr_remix", tr[tr.cond == "remix"])):
            s[f"{name}_utt"] = acc(p, "utt")
            s[f"{name}_frame"] = acc(p, "frame")
        s["ho_noisy_ns"] = acc(ho_noisy, "ns")
        for band, p in ho_noisy.groupby(ho_noisy.snr.map(_band)):
            s[f"ho_noisy_utt[{band}]"] = acc(p, "utt")
        out[probe] = s

    for probe, part in df[df.set == "sa"].groupby("probe"):
        s = out.setdefault(probe, {})
        clean = part[part.cond == "clean"]
        s["sa_utts"] = int(clean.utt.nunique())
        s["sa_clean_utt"], s["sa_clean_frame"] = acc(clean, "utt"), acc(clean, "frame")
        for split, g in part[part.cond != "clean"].groupby("split"):
            s[f"sa_{split}_utt"], s[f"sa_{split}_frame"] = acc(g, "utt"), acc(g, "frame")
            s[f"sa_{split}_ns"] = acc(g, "ns")
            for snr, h in g.groupby("snr"):
                s[f"sa_{split}_utt[{int(snr)}]"] = acc(h, "utt")
                s[f"sa_{split}_frame[{int(snr)}]"] = acc(h, "frame")
        for noise, h in part[part.split == "unseen"].groupby("noise"):
            s[f"sa_unseen_utt[{noise}]"] = acc(h, "utt")

    for probe, part in open_df.groupby("probe"):
        s = out.setdefault(probe, {})
        for set_, p in part.groupby("set"):
            clean = p[p.cond == "clean"]
            noisy = p[p.cond != "clean"]
            s[f"{set_}_clean_eer"] = float(clean.eer.iloc[0])
            s[f"{set_}_clean_loo"] = float(clean.loo_acc.iloc[0])
            groups = [("all", noisy)] if set_ == "dev" else list(noisy.groupby("split"))
            for name, g in groups:
                tag = set_ if set_ == "dev" else name
                s[f"{tag}_eer"] = float(g.eer.mean())
                s[f"{tag}_loo"] = float(g.loo_acc.mean())
                s[f"{tag}_enrolled"] = float(g.clean_enrolled_acc.mean())
                s[f"{tag}_ns"] = float(g.ns_acc.mean())
                for snr, h in g.groupby("snr"):
                    s[f"{tag}_eer[{int(snr)}]"] = float(h.eer.mean())
                    s[f"{tag}_enrolled[{int(snr)}]"] = float(h.clean_enrolled_acc.mean())
    return out


# ----------------------------------------------------------------------- run

#: what ``sfe-eval`` reads by default
SETS = ("closed", "sa", "dev", "core")


def evaluate(cfg: Config, runs: Sequence[str], sets: Sequence[str] = SETS,
             device: Optional[torch.device] = None) -> Dict[str, Dict[str, float]]:
    """Read the SFEs of *runs*; per-run results go to ``runs/<run>/sfe_eval/``."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fallback = cfg.path("work") / "features" / "standardizer.npz"
    probes = [Probe(cfg.path("runs") / r, fallback, device) for r in runs]
    by_name = {p.name: p for p in probes}
    stft = make_stft(cfg)
    sources = {"closed": _closed_items, "sa": _sa_items, "dev": _dev_items, "core": _core_items}

    closed_rows, open_rows, dvecs = [], [], []   # d-vectors of the open sets only
    for set_ in sets:
        closed = set_ in CLOSED_SETS
        for meta, spec, lab, names in sources[set_](cfg, probes, stft):
            if len(spec) != len(lab):
                raise RuntimeError(f"{meta}: {len(spec)} frames but {len(lab)} labels")
            for name in names:
                scores, dvec = by_name[name].read(spec, lab, meta["speaker"] if closed else 0)
                (closed_rows if closed else open_rows).append({"probe": name, **meta, **scores})
                if not closed:
                    dvecs.append(dvec)
    opened = pd.DataFrame(open_rows)
    df = pd.concat([pd.DataFrame(closed_rows), opened], ignore_index=True)
    open_df = _open_metrics(opened, np.stack(dvecs).astype(np.float64)) if open_rows \
        else pd.DataFrame(columns=["probe"])
    summary = summarise(df, open_df)

    for p in probes:
        out = cfg.path("runs") / p.name / "sfe_eval"
        out.mkdir(parents=True, exist_ok=True)
        df[df.probe == p.name].to_csv(out / "utterances.csv", index=False)
        open_df[open_df.probe == p.name].to_csv(out / "conditions.csv", index=False)
        with open(out / "summary.json", "w", encoding="utf-8") as fh:
            json.dump({"epoch": p.epoch, **summary.get(p.name, {})}, fh, indent=2)
    return summary


def table(summary: Dict[str, Dict[str, float]], keys: Optional[Sequence[str]] = None) -> str:
    """Markdown: one column per SFE, one row per number."""
    keys = keys or sorted({k for s in summary.values() for k in s})
    lines = ["| | " + " | ".join(summary) + " |", "|---" * (len(summary) + 1) + "|"]
    for k in keys:
        cells = []
        for s in summary.values():
            v = s.get(k)
            cells.append("" if v is None or (isinstance(v, float) and np.isnan(v))
                         else f"{v:.3f}" if isinstance(v, float) else str(v))
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
