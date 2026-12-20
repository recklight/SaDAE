"""Experiment configuration: one YAML file -> typed, nested dataclasses.

Unknown keys are an error rather than silently ignored: a misspelt
``dropuot: 0.4`` that quietly trains with the default is how a reproduction
ends up reproducing something else.
"""
from __future__ import annotations

import dataclasses
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml

#: repository root; relative paths in a config resolve against it
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Paths:
    timit: str = "data/TIMIT"
    #: VoiceBank+DEMAND as unzipped from DataShare (the four *_wav folders, 48 kHz)
    vbd: str = "data/vbd"
    noise_raw: str = "data/noise_raw"
    work: str = "data/work"
    runs: str = "runs"


@dataclass
class Audio:
    sr: int = 16000
    n_fft: int = 512
    hop_length: int = 256
    window: str = "hamming"


@dataclass
class Babble:
    talkers: int = 8


@dataclass
class DerivedNoise:
    """Training noises cut or mixed from other recordings (``stage-noise``).

    ``kind: excerpt`` takes one *seconds*-long piece, at a random offset, out
    of each of *files* recordings drawn from *sources*. ``kind: babble`` sums
    *talkers* such pieces, each brought to *lufs*, into one recording, and
    writes *files* of them. Both are seeded from ``data.seed`` and the set's
    name, so staging again gives the same files.
    """

    kind: str
    #: glob under paths.noise_raw the pieces are drawn from
    sources: str
    files: int
    seconds: float
    #: babble: fewest and most recordings summed into one file
    talkers: List[int] = field(default_factory=lambda: [3, 7])
    #: babble: loudness of each voice before the sum (no voice dominates)
    lufs: float = -26.0


@dataclass
class Data:
    #: 'timit' (TIMIT mixed with paths.noise_raw by ``prepare``) or 'vbd'
    #: (VoiceBank+DEMAND's own noisy / clean pairs, sadae.vbd)
    corpus: str = "timit"
    seed: int = 2019
    #: how kudio.Synthesizer writes the mixtures; 'FLOAT' never clips
    noisy_subtype: str = "FLOAT"
    train_snrs: List[int] = field(default_factory=lambda: list(range(-10, 11)))
    test_snrs: List[int] = field(default_factory=lambda: [-5, 0, 5, 10])
    #: files under paths.noise_raw, in this order; a glob pattern expands in
    #: place to its matches, sorted (see sadae.noise.train_noise_files)
    train_noises: List[str] = field(default_factory=list)
    #: training noises shorter than this (seconds) are left out; 0 keeps all
    noise_min_seconds: float = 0.0
    #: order of the training noises: 'rotate' -- as listed, version k shifted
    #: by k; 'shuffle' -- shuffled once with ``seed``, version k shifted by
    #: k * (n // train_versions), so one utterance's versions and one noise's
    #: uses are spread over the corpus (for hundreds of noises, where
    #: neighbouring files of a corpus tend to sound alike)
    noise_order: str = "rotate"
    #: test-noise name -> file under paths.noise_raw (.wav, or a NOISEX-92
    #: .mat); ``None`` for babble synthesised from TIMIT
    test_noises: Dict[str, Optional[str]] = field(default_factory=dict)
    babble: Babble = field(default_factory=Babble)
    #: noisy copies of every training utterance, each with its own noise and SNR
    train_versions: int = 1
    #: training noises to also build a 'test_seen' set from (unseen speakers,
    #: seen noises); each must be one of the training noise files
    seen_test_noises: List[str] = field(default_factory=list)
    #: folder under paths.noise_raw -> how ``stage-noise`` fills it; list the
    #: folder's files in train_noises like any other recordings
    derived_noises: Dict[str, DerivedNoise] = field(default_factory=dict)


@dataclass
class Features:
    context: int = 5
    #: 'vad' (kudio.vad on the clean speech) or 'phn' (TIMIT transcriptions)
    labels: str = "vad"


@dataclass
class Model:
    sfe_hidden: List[int] = field(default_factory=lambda: [1024, 1024, 1024])
    #: dropout after each SFE hidden layer (the paper has none)
    sfe_dropout: float = 0.0
    #: speaker feature fed to the SpE-DDAE: 'frame' (the paper: one per frame) or
    #: 'utterance' (speech-weighted mean over the utterance, a d-vector)
    speaker_pooling: str = "frame"
    dae_hidden: int = 2048
    dae_layers: int = 5
    concat_after: int = 2
    dropout: float = 0.67
    activation: str = "sigmoid"
    init_std: float = 0.05
    #: what the DAE's last layer means: 'mapping' (the paper: the clean log-power
    #: spectrum), 'residual' (noisy centre frame + correction) or 'mask' (noisy
    #: centre frame + log10 of a sigmoid power mask, a gain of at most 0 dB)
    output: str = "mapping"
    #: pre-norm residual blocks between the DAE's hidden layers (see sadae.models.DAE);
    #: meant for activation: relu, and initialised with He rather than init_std
    skip_connections: bool = False
    speaker_fusion: str = "concat"   # concat | film | both (FiLM needs skip_connections)
    #: 'dense' (the paper) or 'conv': 1-D convolutions along the frequency axis
    #: before the first dense layer, the input frames as channels (sadae.models.DAE)
    frontend: str = "dense"
    conv_channels: List[int] = field(default_factory=lambda: [32, 64, 64])
    conv_kernel: int = 5
    conv_strides: List[int] = field(default_factory=lambda: [1, 2, 2])
    #: frontend 'conv2d': 2-D convolutions over the (frames x bins) window, kernel
    #: and strides as (time, frequency); afterwards the time axis is averaged down
    #: to conv2d_time_out frames, so the first dense layer keeps its width whatever
    #: the context
    conv2d_channels: List[int] = field(default_factory=lambda: [16, 32, 32])
    conv2d_kernel: List[int] = field(default_factory=lambda: [3, 5])
    conv2d_strides: List[List[int]] = field(default_factory=lambda: [[1, 1], [2, 2], [2, 2]])
    conv2d_time_out: int = 3
    #: the DAE's own input window, frames before / after the current one; None
    #: means features.context, the window the SFE was trained on (which keeps it)
    context_past: Optional[int] = None
    context_future: Optional[int] = None
    #: 'none', 'lstm' or 'gru': a recurrent block along the time axis after dense
    #: layer rnn_after; the DAE then trains on runs of train.seq_len frames
    rnn: str = "none"
    rnn_hidden: int = 512
    rnn_layers: int = 2
    rnn_after: int = 1
    rnn_bidirectional: bool = True


@dataclass
class Train:
    seed: int = 2019
    device: str = "cuda"
    tf32: bool = True
    batch_size: int = 5120
    #: frames per forward/backward pass inside a DAE batch (None: the whole batch).
    #: The gradients of the pieces add up to the whole batch's, so the update is
    #: the same; it only caps the activation memory (a conv2d frontend at batch
    #: 5120 needs 7-10 GB, which Windows pages to host RAM at a 10x slowdown)
    micro_batch: Optional[int] = None
    lr: float = 1e-4
    #: 'constant' (the original Keras run) or 'cosine' (anneal to lr_min over the epochs)
    lr_schedule: str = "constant"
    lr_min: float = 1e-6
    momentum_decay: float = 4e-3
    sfe_epochs: int = 40
    spe_epochs: int = 300
    ddae_epochs: int = 300
    val_fraction: float = 0.02
    #: 'frame' -- random frames (shares utterances with training, so it only
    #: measures fit); 'utterance' -- whole clean utterances, all their noisy copies
    val_split: str = "frame"
    #: run whose sfe.pt the SpE-DDAE uses; ``None`` = this run's own
    sfe_from: Optional[str] = None
    #: SFE checkpoint criterion: 'frame_acc' (per-frame accuracy on validation)
    #: or 'utt_acc' (speaker of each validation utterance from its pooled posteriors)
    sfe_select: str = "frame_acc"
    #: SpecAugment on the SFE's input windows: widest masked band of bins / run
    #: of frames (0 = off); see sadae.augment
    sfe_freq_mask: int = 0
    sfe_time_mask: int = 0
    sfe_label_smoothing: float = 0.0
    #: decoupled weight decay for the SFE (NAdamW-style)
    sfe_weight_decay: float = 0.0
    #: redraw every training mixture (noise, crop, SNR) each epoch on the GPU
    #: (sadae.mixer); validation keeps its fixed mixtures. Needs val_split: utterance
    sfe_dynamic_mix: bool = False
    #: SNRs the SFE's dynamic mixing draws from (None: data.train_snrs);
    #: .inf in YAML is clean speech
    sfe_snrs: Optional[List[float]] = None
    #: redraw the DAE's training mixtures every epoch too (the SFE's mixer);
    #: the pooled speaker features are recomputed after each redraw
    dae_dynamic_mix: bool = False
    #: SNRs the DAE's dynamic mixing draws from (None: data.train_snrs)
    dae_snrs: Optional[List[float]] = None
    #: frames per training sequence when the DAE has an RNN; a batch then holds
    #: batch_size // seq_len sequences
    seq_len: int = 100


@dataclass
class Wave:
    """Waveform-segment training of spectral models (``train mpsenet``).

    Defaults are MP-SENet's published recipe (``config.json`` and ``train.py`` of
    https://github.com/yxlu-0102/MP-SENet): batches of 4 two-second segments,
    AdamW (lr 5e-4, betas 0.8 / 0.99), the learning rate times 0.99 per epoch,
    400 epochs, the best checkpoint by wide-band PESQ from epoch 40. One change:
    upstream selects that checkpoint on the *test* set; here on ``val_fraction``
    of the training pairs (whole utterances), and the test set is scored once.
    """
    batch_size: int = 4
    #: samples per training segment (2 s at 16 kHz); shorter utterances are zero-padded
    segment: int = 32000
    lr: float = 5.0e-4
    betas: List[float] = field(default_factory=lambda: [0.8, 0.99])
    #: AdamW's default, which upstream keeps
    weight_decay: float = 0.01
    #: learning-rate factor per epoch (one pass over the training utterances)
    lr_decay: float = 0.99
    epochs: int = 400
    #: attention over the second axis (the MP-SENet README's recommended fix) or, as the
    #: published checkpoints, over the first (see sadae.mpsenet)
    batch_first: bool = False
    #: the same for the GRU of the feed-forward blocks (upstream: False)
    rnn_batch_first: bool = False
    #: generator passes per batch, as data-parallel GPUs: the MP-SENet README trains on two
    #: (2 utterances each), and with batch_first False the attention and GRU mix
    #: the utterances inside one pass, so a faithful rerun uses 2
    groups: int = 1
    #: recompute the generator's activations in the backward pass (same gradients,
    #: ~1/3 more compute): at batch 4 x 2 s upstream's activations need more than
    #: 12 GB, and Windows pages the rest to host RAM at 3.5-4 s per step
    grad_checkpoint: bool = False
    val_fraction: float = 0.02
    #: steps between validations (and resumable checkpoints)
    val_every: int = 5000
    best_from_epoch: int = 40
    pesq_workers: int = 4
    #: generator loss weights (upstream): magnitude, phase, complex, consistency, metric, time
    loss_weights: Dict[str, float] = field(default_factory=lambda: {
        "mag": 0.9, "pha": 0.3, "com": 0.1, "stft": 0.1, "metric": 0.05, "time": 0.2})
    seed: int = 1234


@dataclass
class Config:
    #: run name; outputs go to ``<paths.runs>/<name>/``
    name: str = "paper"
    paths: Paths = field(default_factory=Paths)
    audio: Audio = field(default_factory=Audio)
    data: Data = field(default_factory=Data)
    features: Features = field(default_factory=Features)
    model: Model = field(default_factory=Model)
    train: Train = field(default_factory=Train)
    wave: Wave = field(default_factory=Wave)

    def path(self, key: str) -> Path:
        """Absolute path for ``paths.<key>``."""
        p = Path(getattr(self.paths, key))
        return p if p.is_absolute() else ROOT / p

    @property
    def run_dir(self) -> Path:
        return self.path("runs") / self.name

    @property
    def sfe_path(self) -> Path:
        """The SFE checkpoint stage 2 and enhancement use."""
        return self.path("runs") / (self.train.sfe_from or self.name) / "sfe.pt"

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _build(cls, values: Dict[str, Any]):
    if not isinstance(values, dict):
        raise TypeError(f"{cls.__name__} expects a mapping, got {type(values).__name__}")
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(values) - names
    if unknown:
        raise ValueError(f"unknown {cls.__name__} key(s): {', '.join(sorted(unknown))}")
    kwargs = {}
    for key, value in values.items():
        kind = hints[key]
        if dataclasses.is_dataclass(kind) and isinstance(value, dict):
            value = _build(kind, value)
        elif typing.get_origin(kind) is dict and isinstance(value, dict):
            item = typing.get_args(kind)[1]          # Dict[str, <dataclass>]
            if dataclasses.is_dataclass(item):
                value = {k: _build(item, v) for k, v in value.items()}
        kwargs[key] = value
    return cls(**kwargs)


def from_dict(values: Dict[str, Any]) -> Config:
    return _build(Config, values)


def _scalar(text: str) -> Any:
    """``'1e-3'`` -> 0.001 (YAML 1.1 would keep it a string), else YAML rules."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return yaml.safe_load(text)


def apply_overrides(values: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    """Apply ``section.key=value`` strings, e.g. ``model.dropout=0.2``."""
    for item in overrides:
        key, sep, text = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like section.key=value, got {item!r}")
        node = values
        *parents, leaf = key.strip().split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = _scalar(text.strip())
    return values


def load_config(path, name: Optional[str] = None, overrides: Sequence[str] = ()) -> Config:
    """Read *path* and apply *overrides*; the run name is *name*, else the
    YAML's ``name``, else the file's stem."""
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    with open(path, encoding="utf-8") as fh:
        values = yaml.safe_load(fh) or {}
    values.setdefault("name", path.stem)
    if name:
        values["name"] = name
    return from_dict(apply_overrides(values, overrides))
