"""TIMIT layout: which utterances exist and how the paper splits them.

The copy in data/TIMIT also holds leftovers of earlier experiments
(``*_noisy.wav``, ``test.wav``, HTK feature files ...). Only files named after
a TIMIT sentence (sa1, sa2, si*, sx*) count as utterances.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

#: the 24-speaker core test set (TIMIT testset.doc)
CORE_TEST_SPEAKERS = frozenset("""
    mdab0 mwbt0 felc0  mtas1 mwew0 fpas0  mjmp0 mlnt0 fpkt0  mlll0 mtls0 fjlm0
    mbpm0 mklt0 fnlp0  mcmj0 mjdh0 fmgd0  mgrt0 mnjm0 fdhc0  mjln0 mpam0 fmld0
""".split())

#: TIMIT phone labels that mark silence rather than speech
NON_SPEECH_PHONES = frozenset({"h#", "pau", "epi"})

_SENTENCE = re.compile(r"^(sa[12]|si\d+|sx\d+)$")


@dataclass(frozen=True)
class Utterance:
    split: str      # 'train' | 'test'
    dialect: str    # 'dr1' .. 'dr8'
    speaker: str    # e.g. 'fcjf0'; first letter is the gender
    utt: str        # e.g. 'si1027'
    wav: Path

    @property
    def key(self) -> str:
        return f"{self.split}/{self.dialect}/{self.speaker}/{self.utt}"

    @property
    def kind(self) -> str:
        """'sa', 'si' or 'sx'."""
        return self.utt[:2]

    @property
    def phn(self) -> Path:
        return self.wav.with_suffix(".phn")


def scan(root) -> List[Utterance]:
    """Every TIMIT utterance under ``root/{train,test}/drN/<speaker>/``, sorted."""
    root = Path(root)
    found = []
    for split in ("train", "test"):
        for wav in sorted((root / split).glob("dr*/*/*.wav")):
            if _SENTENCE.match(wav.stem.lower()):
                found.append(Utterance(split, wav.parent.parent.name.lower(),
                                       wav.parent.name.lower(), wav.stem.lower(), wav))
    if not found:
        raise FileNotFoundError(f"no TIMIT utterances under {root}")
    return found


def training_set(utts: Sequence[Utterance]) -> List[Utterance]:
    """SI + SX of the 462 training speakers: 3,696 utterances (paper, Sec. 4.1)."""
    return [u for u in utts if u.split == "train" and u.kind != "sa"]


def core_test_set(utts: Sequence[Utterance]) -> List[Utterance]:
    """SI + SX of the 24 core-test speakers: 192 utterances (paper, Sec. 4.1)."""
    return [u for u in utts
            if u.split == "test" and u.speaker in CORE_TEST_SPEAKERS and u.kind != "sa"]


def calibration_set(utts: Sequence[Utterance]) -> List[Utterance]:
    """SA1 + SA2 of the 462 training speakers: 924 utterances.

    The paper leaves the SA sentences out (Sec. 4.1), so nothing trains on
    them: they are unseen speech of every SFE class, and since every talker
    reads the same two sentences, the words give nothing away.
    """
    return [u for u in utts if u.split == "train" and u.kind == "sa"]


def babble_pool(utts: Sequence[Utterance]) -> List[Utterance]:
    """SI + SX of the test speakers outside the core test set.

    Nobody in here is a training speaker (an SFE class) or a core-test speaker
    (a target), so babble made from them is unseen on both counts.
    """
    return [u for u in utts
            if u.split == "test" and u.speaker not in CORE_TEST_SPEAKERS and u.kind != "sa"]


def read_phn(path) -> List[Tuple[int, int, str]]:
    """``(start_sample, end_sample, phone)`` rows of a TIMIT ``.phn`` file."""
    rows = []
    with open(path, encoding="latin-1") as fh:
        for line in fh:
            parts = line.split()
            if len(parts) == 3:
                rows.append((int(parts[0]), int(parts[1]), parts[2]))
    return rows


def speech_samples(segments: Sequence[Tuple[int, int, str]], n_samples: int) -> np.ndarray:
    """Per-sample speech mask from ``.phn`` segments.

    Anything not covered by a speech phone is silence -- including the start
    of the 37 TIMIT files whose first segment does not begin at sample 0.
    """
    mask = np.zeros(n_samples, dtype=bool)
    for start, end, phone in segments:
        if phone not in NON_SPEECH_PHONES:
            mask[max(0, start):min(n_samples, end)] = True
    return mask
