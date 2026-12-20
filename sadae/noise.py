"""The noise recordings: which files train and test use, and synthetic babble.

Every stage that touches the training noises (``prepare``, dynamic mixing,
``sfe-eval``) takes the list from :func:`train_noise_files`, so they cannot
disagree about which files, or in what order.

data/noise_raw has no babble recording, but babble is one of the paper's three
test noises -- and the one SaDAE did worst on (Sec. 4.2), which makes it the
case multi-speaker follow-up work cares most about. :func:`make_babble`
synthesises it from TIMIT talkers; it is not in kudio, a candidate for it.

:func:`stage_derived` (``stage-noise``) makes *training* noises the same way
from a speech corpus -- MUSAN's speech part, when a configuration sets
``data.derived_noises`` -- and cuts excerpts out of long recordings such as its
music, so the SFE hears competing voices and music, which the MUSAN noise part
has none of.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import shutil
import zlib
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import kudio
import numpy as np
import soundfile as sf

from sadae.config import Config, DerivedNoise
from sadae.timit import Utterance

log = logging.getLogger(__name__)

#: NOISEX-92 is distributed as MATLAB files that carry no sample rate; every
#: recording in it is 19.98 kHz
NOISEX_SR = 19980


def load_noise(path, sr: int) -> np.ndarray:
    """A noise recording at *sr*: a ``.wav`` file, or a NOISEX-92 ``.mat``."""
    path = Path(path)
    if path.suffix.lower() == ".mat":
        from scipy.io import loadmat
        arrays = {k: v for k, v in loadmat(path).items() if not k.startswith("__")}
        if len(arrays) != 1:
            raise ValueError(f"{path}: expected the single array of a NOISEX-92 file, "
                             f"found {sorted(arrays)}")
        y, rate = next(iter(arrays.values())).ravel().astype(np.float32), NOISEX_SR
    else:
        y, rate = kudio.file_load(path)
    return kudio.resample(y, rate, sr) if rate != sr else y


def _expand(src: Path, entry: str) -> List[Path]:
    if any(c in entry for c in "*?["):
        matches = sorted(p for p in src.glob(entry) if p.is_file())
        if not matches:
            raise FileNotFoundError(f"no training noise under {src} matches {entry!r}")
        return matches
    path = src / entry
    if not path.is_file():
        raise FileNotFoundError(f"training noise not found: {path}")
    return [path]


def train_noise_files(cfg: Config) -> List[Path]:
    """The training noise recordings, in the order the mixing uses them.

    ``data.train_noises`` names files under ``paths.noise_raw``; an entry
    with a glob pattern expands in place to its matches, sorted, so a corpus
    of hundreds of files is one line. Files shorter than
    ``data.noise_min_seconds`` are left out. With ``data.noise_order:
    shuffle`` the list is then shuffled with ``data.seed``; with ``rotate``
    it keeps the written order, which is what kudio's ``'reg'`` pairing of
    utterance *i* with noise ``i % n`` walks.

    A mixture records its noise by file stem, so stems must be unique.
    """
    src, data = cfg.path("noise_raw"), cfg.data
    for entry in data.train_noises:
        for name in data.derived_noises:
            if entry.startswith(name) and not (src / name).is_dir():
                raise FileNotFoundError(f"{src / name} is not staged yet; run "
                                        f"`python -m sadae stage-noise` with this config first")
    files = [p for entry in data.train_noises for p in _expand(src, entry)]
    if data.noise_min_seconds > 0:
        kept = [p for p in files if sf.info(str(p)).duration >= data.noise_min_seconds]
        log.info("training noises: %d of %d files are at least %g s long",
                 len(kept), len(files), data.noise_min_seconds)
        files = kept
    if not files:
        raise ValueError("no training noise files")
    repeated = sorted(s for s, n in Counter(p.stem for p in files).items() if n > 1)
    if repeated:
        raise ValueError(f"training noises must have distinct file names; repeated: {repeated[:5]}")
    if data.noise_order == "shuffle":
        files = [files[i] for i in np.random.default_rng(data.seed).permutation(len(files))]
    elif data.noise_order != "rotate":
        raise ValueError(f"data.noise_order must be 'rotate' or 'shuffle', got {data.noise_order!r}")
    return files


def seen_test_noise_files(cfg: Config, train: Sequence[Path]) -> List[Path]:
    """``data.seen_test_noises`` as paths; each must be one of *train*."""
    src = cfg.path("noise_raw")
    seen = [src / rel for rel in cfg.data.seen_test_noises]
    known = {p.resolve() for p in train}
    missing = [rel for rel, p in zip(cfg.data.seen_test_noises, seen) if p.resolve() not in known]
    if missing:
        raise ValueError(f"seen test noises that are not training noises: {missing}")
    return seen


def make_babble(pool: Sequence[Utterance], n_talkers: int, sr: int,
                seed: int, lufs: float = -26.0) -> Tuple[np.ndarray, List[str]]:
    """Sum *n_talkers* speakers from *pool*, half female and half male.

    Each talker is one continuous stream: their utterances with the leading
    and trailing silence cut off (:func:`kudio.vad_trim`), joined end to end
    and loudness-normalised (:func:`kudio.normalize_lufs`) so no single voice
    dominates. The streams are cut to the shortest one, so every moment of the
    result holds all talkers.

    :returns: ``(babble, speaker_ids)``
    """
    if n_talkers < 2:
        raise ValueError(f"babble needs at least 2 talkers, got {n_talkers}")
    rng = np.random.default_rng(seed)
    by_gender = {g: sorted({u.speaker for u in pool if u.speaker[0] == g}) for g in "fm"}
    n_female = n_talkers // 2
    picked = (list(rng.choice(by_gender["f"], n_female, replace=False))
              + list(rng.choice(by_gender["m"], n_talkers - n_female, replace=False)))

    streams = []
    for speaker in picked:
        parts = []
        for u in sorted((u for u in pool if u.speaker == speaker), key=lambda u: u.utt):
            y, rate = kudio.file_load(u.wav)
            if rate != sr:
                y = kudio.resample(y, rate, sr)
            parts.append(kudio.vad_trim(y, sr)[0])
        streams.append(kudio.normalize_lufs(np.concatenate(parts), sr, lufs=lufs))

    n = min(len(s) for s in streams)
    babble = np.sum([s[:n] for s in streams], axis=0).astype(np.float32)
    return kudio.normalize(babble, peak=0.9), [str(s) for s in picked]


# --------------------------------------------------------- derived noises

#: a voice this far below full scale after loudness normalisation was silence
#: (kudio leaves what it cannot measure unchanged); another piece is drawn
_SILENT_RMS = 1e-3
_REDRAWS = 10


class _Piece:
    """Random *seconds*-long pieces of the recordings matching a glob."""

    def __init__(self, src: Path, spec: DerivedNoise, sr: int):
        self.src, self.sr, self.seconds = src, sr, spec.seconds
        found = _expand(src, spec.sources)
        self.files = [(p, sf.info(str(p))) for p in found]
        self.files = [(p, i) for p, i in self.files if i.duration >= spec.seconds]
        if not self.files:
            raise ValueError(f"no recording matching {spec.sources!r} under {src} is "
                             f"{spec.seconds:g} s long")
        self.n_out = int(round(spec.seconds * sr))

    def __len__(self) -> int:
        return len(self.files)

    def draw(self, rng: np.random.Generator, k: int) -> Tuple[np.ndarray, Dict[str, object]]:
        """Piece of recording *k* at a random offset, mono float32 at ``sr``."""
        path, info = self.files[k]
        need = min(int(round(self.seconds * info.samplerate)), info.frames)
        start = int(rng.integers(0, info.frames - need + 1))
        y, rate = sf.read(str(path), frames=need, start=start, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if rate != self.sr:
            y = kudio.resample(y, rate, self.sr)
        y = np.pad(y, (0, max(0, self.n_out - len(y))))[:self.n_out]
        return y, {"source": path.relative_to(self.src).as_posix(), "start": start}


def stage_derived(cfg: Config) -> Dict[str, Dict[str, object]]:
    """Write every set in ``data.derived_noises`` under ``paths.noise_raw``.

    Set *name* becomes the folder ``<noise_raw>/<name>/`` holding
    ``<basename>-0000.wav`` ... as 16-bit PCM at ``audio.sr``, plus
    ``stage.json`` with the spec and, for each file, the recordings and
    offsets it was cut from. The folder is rebuilt from scratch; the result
    depends only on the spec, ``data.seed`` and the source files.

    babble
        Each file sums ``talkers[0]``..``talkers[1]`` pieces of distinct
        recordings, every voice loudness-normalised to ``lufs`` first (as
        :func:`make_babble`), then peak-normalised to 0.9.
    excerpt
        One piece of each of ``files`` distinct recordings, level untouched.
    """
    src, sr = cfg.path("noise_raw"), cfg.audio.sr
    report: Dict[str, Dict[str, object]] = {}
    for name, spec in cfg.data.derived_noises.items():
        out = src / name
        if out.resolve() == src.resolve() or src.resolve() not in out.resolve().parents:
            raise ValueError(f"derived noise {name!r} must be a folder below {src}")
        if spec.kind not in ("babble", "excerpt"):
            raise ValueError(f"derived noise {name!r}: kind must be 'babble' or 'excerpt', "
                             f"got {spec.kind!r}")
        rng = np.random.default_rng([cfg.data.seed, zlib.crc32(name.encode())])
        pieces = _Piece(src, spec, sr)
        lo, hi = (spec.talkers if spec.kind == "babble" else (1, 1))
        if spec.kind == "babble" and not 2 <= lo <= hi:
            raise ValueError(f"derived noise {name!r}: talkers must be [min, max] with min >= 2")
        if hi > len(pieces) or (spec.kind == "excerpt" and spec.files > len(pieces)):
            raise ValueError(f"derived noise {name!r}: only {len(pieces)} recordings are "
                             f"{spec.seconds:g} s long")
        shutil.rmtree(out, ignore_errors=True)
        out.mkdir(parents=True)
        stem = Path(name).name
        # excerpts come from distinct recordings; babble files may share recordings
        order = rng.permutation(len(pieces)) if spec.kind == "excerpt" else None
        made = []
        for j in range(spec.files):
            if spec.kind == "excerpt":
                y, origins = pieces.draw(rng, int(order[j]))
                origins = [origins]
            else:
                n = int(rng.integers(lo, hi + 1))
                voices, origins = [], []
                for k in rng.choice(len(pieces), n, replace=False):
                    for _ in range(_REDRAWS):
                        y, origin = pieces.draw(rng, int(k))
                        y = kudio.normalize_lufs(y, sr, lufs=spec.lufs)
                        if np.sqrt(np.mean(y ** 2)) >= _SILENT_RMS:
                            break
                    voices.append(y)
                    origins.append(origin)
                y = kudio.normalize(np.sum(voices, axis=0).astype(np.float32), peak=0.9)
            path = out / f"{stem}-{j:04d}.wav"
            kudio.save_wave(path, y, sr)
            made.append({"file": path.name, "pieces": origins})
        with open(out / "stage.json", "w", encoding="utf-8") as fh:
            json.dump({"kudio": kudio.__version__, "seed": cfg.data.seed, "sr": sr,
                       "spec": dataclasses.asdict(spec), "recordings": len(pieces),
                       "files": made}, fh, indent=1, ensure_ascii=False)
        report[name] = {"kind": spec.kind, "files": len(made), "seconds": spec.seconds,
                        "recordings": len(pieces)}
        log.info("%s: %d x %g s from %d recordings", name, len(made), spec.seconds, len(pieces))
    return report
