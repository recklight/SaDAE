"""Training frames: kudio log-power spectra and the SFE frame labels.

Only the 257-dim frames are stored; the 11-frame context is assembled per
batch (:mod:`sadae.data`). That keeps each array at ~0.7 GB per noisy version
instead of the 16 GB the MATLAB pipeline's pre-built 2,827-dim matrix took,
which is what makes several noisy versions of every utterance affordable.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import kudio
import numpy as np
from tqdm import tqdm

from sadae import timit
from sadae.config import Config

log = logging.getLogger(__name__)


def make_stft(cfg: Config) -> kudio.STFT:
    return kudio.STFT(sr=cfg.audio.sr, n_fft=cfg.audio.n_fft,
                      hop_length=cfg.audio.hop_length, window=cfg.audio.window)


def logspec(stft: kudio.STFT, y: np.ndarray) -> np.ndarray:
    """``(frames, bins)`` log10 power spectrum, float32."""
    return np.asarray(stft.forward(y), dtype=np.float32)


def phn_frames(phn_path: Path, n_samples: int, n_frames: int, hop: int) -> np.ndarray:
    """Speech flag per frame from the TIMIT phone transcription."""
    mask = timit.speech_samples(timit.read_phn(phn_path), n_samples)
    return mask[np.minimum(np.arange(n_frames) * hop, n_samples - 1)]


@dataclass
class FrameSet:
    """Clean frames once, noisy frames once per noisy version of each utterance.

    ``clean``, ``labels`` and ``offsets`` describe the F clean frames.
    ``noisy`` holds ``versions * F`` rows, version-major: row ``v * F + i`` is
    version *v* of clean row *i*, so the target of noisy row *j* is
    ``clean[j % F]`` and its label is ``labels[j % F]``.
    """

    keys: np.ndarray      # (n_utt,) '<dr>/<speaker>/<utt>'
    offsets: np.ndarray   # (n_utt + 1,) clean-frame offset of each utterance
    noisy: np.ndarray     # (V*F, bins) float32 log10 power -- input, unstandardised
    clean: np.ndarray     # (F, bins) float32 log10 power -- regression target
    labels: np.ndarray    # (F,) int64 SFE class: 0 = non-speech, k = speakers[k - 1]
    speakers: np.ndarray  # (N,) speaker ids
    versions: np.ndarray  # scalar int: noisy copies per utterance

    def __post_init__(self):
        if len(self.noisy) != int(self.versions) * len(self.clean):
            raise ValueError(f"{len(self.noisy)} noisy rows is not {self.versions} x "
                             f"{len(self.clean)} clean rows")

    @property
    def n_classes(self) -> int:
        return len(self.speakers) + 1

    @property
    def n_versions(self) -> int:
        return int(self.versions)

    def noisy_offsets(self) -> np.ndarray:
        """Utterance boundaries over the whole ``noisy`` array.

        One entry per (version, utterance), so a context window never crosses
        from one utterance -- or one version -- into the next.
        """
        n = len(self.clean)
        starts = [self.offsets[:-1] + v * n for v in range(self.n_versions)]
        return np.concatenate(starts + [[self.n_versions * n]])

    def noisy_utterance_index(self) -> np.ndarray:
        """``(V*F,)`` index of the noisy utterance each noisy row belongs to.

        Noisy utterance ``v * n_utt + u`` is version *v* of clean utterance *u*.
        """
        lengths = np.diff(self.offsets)
        n_utt = len(lengths)
        return np.repeat(np.arange(self.n_versions * n_utt), np.tile(lengths, self.n_versions))

    def utterance_speaker(self) -> np.ndarray:
        """``(n_utt,)`` SFE class of each clean utterance's talker."""
        return np.maximum.reduceat(self.labels, self.offsets[:-1])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, keys=self.keys, offsets=self.offsets, noisy=self.noisy,
                 clean=self.clean, labels=self.labels, speakers=self.speakers,
                 versions=self.versions)

    @classmethod
    def load(cls, path: Path) -> "FrameSet":
        with np.load(path) as z:
            fields = ("keys", "offsets", "noisy", "clean", "labels", "speakers")
            versions = z["versions"] if "versions" in z.files else np.array(1)
            return cls(**{k: z[k] for k in fields}, versions=versions)


def _speaker(clean_path, is_timit: bool) -> str:
    """Talker of a clean file: TIMIT's ``<dr>/<speaker>/`` folder, or VoiceBank's prefix."""
    if is_timit:
        return Path(clean_path).parent.name
    from sadae.vbd import speaker
    return speaker(clean_path)


def training_utterances(cfg: Config) -> list:
    """Clean files of the training manifest, in FrameSet order."""
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / "train.json")
    return sorted({p.clean for p in pairs})


def build_training_frames(cfg: Config) -> tuple:
    """Features and labels for every pair in the training manifest.

    Returns ``(FrameSet, stats)``; *stats* compares the two label sources so the
    choice in ``features.labels`` can be judged.
    """
    work, sr, hop = cfg.path("work"), cfg.audio.sr, cfg.audio.hop_length
    is_timit = cfg.data.corpus == "timit"
    if not is_timit and cfg.features.labels == "phn":
        raise ValueError("features.labels: phn needs TIMIT's transcriptions")
    # the manifest's clean files: TIMIT's own, or the 16 kHz copies sadae.vbd wrote
    clean_root = cfg.path("timit") / "train" if is_timit else work / "clean" / "train"
    pairs = kudio.load_manifest(work / "manifests" / "train.json")
    stft = make_stft(cfg)

    by_clean: Dict[str, list] = {}
    for p in pairs:                      # manifest order is version-major
        by_clean.setdefault(p.clean, []).append(p)
    utterances = sorted(by_clean)
    counts = {len(v) for v in by_clean.values()}
    if len(counts) != 1:
        raise RuntimeError(f"utterances have different numbers of noisy versions: {sorted(counts)}")
    versions = counts.pop()

    speakers = sorted({_speaker(c, is_timit) for c in utterances})
    class_of = {s: k + 1 for k, s in enumerate(speakers)}

    # frame counts from the file headers, so the arrays can be filled in place
    # rather than concatenated from a list that doubles the peak memory
    lengths = [1 + kudio.audio_info(c).frames // hop for c in utterances]
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    total, bins = int(offsets[-1]), cfg.audio.n_fft // 2 + 1
    log.info("%d utterances x %d noisy versions = %d frames of %d bins (%.1f GB)",
             len(utterances), versions, total * versions, bins,
             total * (versions + 1) * bins * 4 / 1e9)

    clean_x = np.empty((total, bins), dtype=np.float32)
    noisy_x = np.empty((total * versions, bins), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    keys, agree, n_vad, n_phn = [], 0, 0, 0

    for u, clean_path in enumerate(tqdm(utterances, desc="features train")):
        lo, hi = int(offsets[u]), int(offsets[u + 1])
        clean, rate = kudio.file_load(clean_path)
        if rate != sr:
            raise ValueError(f"{clean_path}: {rate} Hz, expected {sr}")
        x_clean = logspec(stft, clean)
        if len(x_clean) != hi - lo:
            raise RuntimeError(f"{clean_path}: {len(x_clean)} frames, header implied {hi - lo}")
        clean_x[lo:hi] = x_clean

        rel = Path(clean_path).relative_to(clean_root).with_suffix("")
        speaker = _speaker(clean_path, is_timit)
        by_vad = kudio.vad_frames(clean, sr, hop_length=hop, n_fft=cfg.audio.n_fft)
        by_phn = phn_frames(Path(clean_path).with_suffix(".phn"), len(clean), hi - lo, hop)             if is_timit else by_vad
        if len(by_vad) != hi - lo:
            raise RuntimeError(f"kudio.vad_frames gave {len(by_vad)} frames, STFT {hi - lo}")
        speech = by_vad if cfg.features.labels == "vad" else by_phn
        labels[lo:hi] = np.where(speech, class_of[speaker], 0)
        keys.append(rel.as_posix())
        agree += int(np.sum(by_vad == by_phn))
        n_vad += int(by_vad.sum())
        n_phn += int(by_phn.sum())

        for v, p in enumerate(by_clean[clean_path]):
            noisy, _ = kudio.file_load(p.noisy)
            x_noisy = logspec(stft, noisy)
            if x_noisy.shape != x_clean.shape:
                raise RuntimeError(f"frame mismatch for {p.noisy}")
            noisy_x[v * total + lo: v * total + hi] = x_noisy

    frames = FrameSet(keys=np.array(keys), offsets=offsets, noisy=noisy_x, clean=clean_x,
                      labels=labels, speakers=np.array(speakers), versions=np.array(versions))
    stats = {"utterances": len(keys), "versions": versions, "clean_frames": total,
             "training_frames": total * versions, "speakers": len(speakers),
             "classes": frames.n_classes, "labels": cfg.features.labels,
             "speech_ratio_vad": round(n_vad / total, 4)}
    if is_timit:
        stats.update({"speech_ratio_phn": round(n_phn / total, 4),
                      "vad_phn_agreement": round(agree / total, 4)})
    return frames, stats


def run(cfg: Config) -> Dict[str, object]:
    out = cfg.path("work") / "features"
    frames, stats = build_training_frames(cfg)
    frames.save(out / "train.npz")
    # input standardisation, fitted on the training noisy frames only
    kudio.Standardizer().fit(frames.noisy).save(out / "standardizer.npz")
    stats["stft"] = make_stft(cfg).to_dict()
    with open(out / "train.json", "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    log.info("features: %s", stats)
    return stats
