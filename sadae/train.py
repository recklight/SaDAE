"""Two-stage training (paper Sec. 3.3): the SFE first, then the SpE-DDAE on the
frozen SFE's speaker features. The DDAE baseline trains on the same frames
without them.

Checkpoints go to ``runs/<name>/{sfe,spe,ddae}.pt`` (best validation epoch),
per-epoch logs to ``runs/<name>/<model>_log.csv``.
"""
from __future__ import annotations

import csv
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import kudio
import numpy as np
import torch
import torch.nn.functional as F

from sadae.augment import mask_windows
from sadae.config import Config
from sadae.data import (FrameBank, batches, chunks, held_out_utterances, split_frames,
                        split_utterances)
from sadae.features import FrameSet, make_stft, training_utterances
from sadae.models import (DAE, SFE, ContextFeatures, init_kaiming_, init_normal_,
                          init_passthrough_)
from sadae.speaker import POOLING, speech_weight, utterance_features

log = logging.getLogger(__name__)


def setup(cfg: Config) -> torch.device:
    torch.manual_seed(cfg.train.seed)
    if cfg.train.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if cfg.train.device.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA unavailable, training on CPU")
        return torch.device("cpu")
    return torch.device(cfg.train.device)


@dataclass
class Dataset:
    """What both training stages need: the frames, the input bank, the split.

    ``bank`` has one row per *noisy* frame; ``targets`` and ``labels`` have one
    per *clean* frame. :meth:`clean_index` maps the former to the latter, so a
    batch of noisy indices finds its own target whichever noisy version it came
    from.
    """

    frames: FrameSet
    bank: FrameBank
    train_idx: torch.Tensor
    val_idx: torch.Tensor
    n_clean: int
    #: noisy utterance of every noisy row, and the talker of every clean utterance
    utt_index: torch.Tensor
    utt_speaker: torch.Tensor

    @property
    def n_noisy_utterances(self) -> int:
        return len(self.utt_speaker) * self.frames.n_versions

    def clean_index(self, idx: torch.Tensor) -> torch.Tensor:
        return idx if self.frames.n_versions == 1 else idx % self.n_clean

    def speaker_of(self, noisy_utt: torch.Tensor) -> torch.Tensor:
        """Talker class of noisy utterances (version *v* of *u* is ``v * n_utt + u``)."""
        return self.utt_speaker[noisy_utt % len(self.utt_speaker)]


def standardizer_path(cfg: Config) -> Path:
    """The input statistics a run's models were trained with.

    Each run keeps its own copy, since ``data/work`` is shared and a later
    ``features`` run refits it -- which would silently change the input of
    every earlier model. Runs from before the copy existed fall back to the
    shared one.
    """
    own = cfg.run_dir / "standardizer.npz"
    return own if own.exists() else cfg.path("work") / "features" / "standardizer.npz"


def _keep_standardizer(cfg: Config) -> None:
    """Copy the shared statistics into the run, refusing a silent mismatch with
    the run whose SFE is borrowed."""
    shared = cfg.path("work") / "features" / "standardizer.npz"
    cfg.run_dir.mkdir(parents=True, exist_ok=True)
    if cfg.train.sfe_from and cfg.train.sfe_from != cfg.name:
        other = cfg.path("runs") / cfg.train.sfe_from / "standardizer.npz"
        if other.exists():
            a, b = kudio.Standardizer.load(other), kudio.Standardizer.load(shared)
            if not (np.allclose(a.mean, b.mean) and np.allclose(a.std, b.std)):
                raise RuntimeError(f"runs/{cfg.train.sfe_from} was trained on other input "
                                   f"statistics than data/work holds now")
    shutil.copyfile(shared, cfg.run_dir / "standardizer.npz")


def load_frames(cfg: Config, device: torch.device) -> Dataset:
    """Training frames, standardised input bank, and the train/val split."""
    feats = cfg.path("work") / "features"
    frames = FrameSet.load(feats / "train.npz")
    _keep_standardizer(cfg)
    std = kudio.Standardizer.load(feats / "standardizer.npz")
    # standardise in place, in chunks: a whole second copy of the noisy frames
    # does not fit beside the first one in 16 GB
    for i in range(0, len(frames.noisy), 1_000_000):
        frames.noisy[i:i + 1_000_000] = std.transform(frames.noisy[i:i + 1_000_000])
    bank = FrameBank(frames.noisy, frames.noisy_offsets(), cfg.features.context, device)

    if cfg.train.val_split == "utterance":
        tr, va = split_utterances(frames.offsets, cfg.train.val_fraction,
                                  cfg.train.seed, frames.n_versions)
    elif cfg.train.val_split == "frame":
        tr, va = split_frames(len(bank), cfg.train.val_fraction, cfg.train.seed)
    else:
        raise ValueError(f"unknown val_split {cfg.train.val_split!r}")
    log.info("%d noisy frames (%d clean x %d versions), %s split: %d train / %d val",
             len(bank), len(frames.clean), frames.n_versions, cfg.train.val_split,
             len(tr), len(va))
    return Dataset(frames, bank, torch.as_tensor(tr, device=device),
                   torch.as_tensor(va, device=device), len(frames.clean),
                   torch.as_tensor(frames.noisy_utterance_index(), device=device),
                   torch.as_tensor(frames.utterance_speaker(), device=device))


def dynamic_mixer(cfg: Config, data: Dataset, device: torch.device, snrs=None):
    """A :class:`~sadae.mixer.Mixer` over the clean speech of the training utterances.

    It rewrites only their rows; the held-out utterances keep the mixtures
    written by ``prepare``, so the validation set stays fixed.
    """
    from sadae.mixer import Mixer
    from sadae.noise import load_noise, train_noise_files
    if cfg.train.val_split != "utterance":
        raise ValueError("dynamic mixing needs train.val_split: utterance (a frame split "
                         "would remix the validation frames too)")
    paths = training_utterances(cfg)
    offsets = data.frames.offsets
    if len(paths) != len(offsets) - 1:
        raise RuntimeError("manifests/train.json does not match train.npz; rerun features")
    held = set(held_out_utterances(len(paths), cfg.train.val_fraction, cfg.train.seed).tolist())
    keep = [u for u in range(len(paths)) if u not in held]
    clean = []
    for u in keep:
        y, sr = kudio.file_load(paths[u])
        if sr != cfg.audio.sr or 1 + len(y) // cfg.audio.hop_length != offsets[u + 1] - offsets[u]:
            raise RuntimeError(f"{paths[u]} does not match its frames in train.npz")
        clean.append(y)
    noises = [load_noise(f, cfg.audio.sr) for f in train_noise_files(cfg)]
    std = kudio.Standardizer.load(standardizer_path(cfg))
    snrs = snrs or cfg.data.train_snrs
    log.info("dynamic mixing: %d training utterances x %d noises, SNRs %s", len(keep),
             len(noises), snrs)
    return Mixer(clean, offsets[keep], noises, snrs, make_stft(cfg), std, device)


def optimizer(cfg: Config, params, weight_decay: float = 0.0) -> torch.optim.Optimizer:
    return torch.optim.NAdam(params, lr=cfg.train.lr, betas=(0.9, 0.999), eps=1e-8,
                             momentum_decay=cfg.train.momentum_decay,
                             weight_decay=weight_decay, decoupled_weight_decay=True)


def scheduler(cfg: Config, opt: torch.optim.Optimizer, epochs: int):
    """Per-epoch learning-rate schedule, or ``None`` for a constant rate."""
    if cfg.train.lr_schedule == "constant":
        return None
    if cfg.train.lr_schedule == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs,
                                                          eta_min=cfg.train.lr_min)
    raise ValueError(f"unknown lr_schedule {cfg.train.lr_schedule!r}")


def load_model(path: Path, device: torch.device):
    """Rebuild a model saved by this module; returns ``(model, checkpoint)``."""
    ckpt = torch.load(path, map_location=device)
    cls = {"sfe": SFE, "ctx": ContextFeatures}.get(ckpt["kind"], DAE)
    model = cls(**ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def _save(path: Path, kind: str, model, epoch: int, metrics: Dict[str, float],
          cfg: Config, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "hparams": model.hparams, "state_dict": model.state_dict(),
                "epoch": epoch, "metrics": metrics, "config": cfg.to_dict(), **extra}, path)


class _EpochLog:
    def __init__(self, path: Path, fields):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.fh, fieldnames=fields)
        self.writer.writeheader()

    def write(self, row: Dict[str, object]) -> None:
        self.writer.writerow(row)
        self.fh.flush()

    def close(self) -> None:
        self.fh.close()


def train_sfe(cfg: Config, epochs: Optional[int] = None,
              limit_batches: Optional[int] = None) -> Path:
    """Stage 1: frame-wise speaker classification (462 speakers + non-speech)."""
    device = setup(cfg)
    data = load_frames(cfg, device)
    frames, bank, tr, va = data.frames, data.bank, data.train_idx, data.val_idx
    labels = torch.as_tensor(frames.labels, device=device)
    if cfg.train.sfe_select not in ("frame_acc", "utt_acc"):
        raise ValueError(f"unknown sfe_select {cfg.train.sfe_select!r}")
    model = SFE(bank.dim, frames.n_classes, cfg.model.sfe_hidden, cfg.model.sfe_dropout)
    init_normal_(model, cfg.model.init_std)
    model.to(device)
    t = cfg.train
    opt = optimizer(cfg, model.parameters(), t.sfe_weight_decay)
    n_frames = 2 * cfg.features.context + 1
    epochs = epochs or cfg.train.sfe_epochs
    sched = scheduler(cfg, opt, epochs)
    out = cfg.run_dir / "sfe.pt"
    history = _EpochLog(cfg.run_dir / "sfe_log.csv",
                        ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc",
                         "val_utt_acc", "seconds", "best"])
    gen = torch.Generator().manual_seed(cfg.train.seed)
    mixer = dynamic_mixer(cfg, data, device, t.sfe_snrs) if t.sfe_dynamic_mix else None
    mix_gen = torch.Generator().manual_seed(cfg.train.seed + 1)
    best = -1.0
    log.info("SFE: %d classes, dropout %.2f, %d train / %d val frames, %d epochs, best by %s; "
             "masks f%d/t%d, label smoothing %.2f, weight decay %g, dynamic mixing %s",
             frames.n_classes, cfg.model.sfe_dropout, len(tr), len(va), epochs,
             t.sfe_select, t.sfe_freq_mask, t.sfe_time_mask, t.sfe_label_smoothing,
             t.sfe_weight_decay, t.sfe_dynamic_mix)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if mixer is not None:      # fresh noise, crop and SNR for every training mixture
            n = data.n_clean
            for v in range(frames.n_versions):
                mixer.mix_into(bank.x[v * n:(v + 1) * n], mixer.draw(mix_gen))
        model.train()
        loss_sum = correct = seen = 0
        for b, idx in enumerate(batches(tr, cfg.train.batch_size, gen)):
            if limit_batches and b >= limit_batches:
                break
            target = labels[data.clean_index(idx)]
            x = mask_windows(bank.windows(idx), n_frames, t.sfe_freq_mask, t.sfe_time_mask)
            logits = model(x)
            loss = F.cross_entropy(logits, target, label_smoothing=t.sfe_label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == target).sum().item()
            seen += len(idx)
        val_loss, val_acc, val_utt_acc = _eval_sfe(model, data, labels, va, cfg.train.batch_size)
        score = val_utt_acc if cfg.train.sfe_select == "utt_acc" else val_acc
        is_best = score > best
        if is_best:
            best = score
            _save(out, "sfe", model, epoch, {"val_loss": val_loss, "val_acc": val_acc,
                                             "val_utt_acc": val_utt_acc}, cfg,
                  speakers=[str(s) for s in frames.speakers])
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               "train_loss": round(loss_sum / seen, 5),
               "train_acc": round(correct / seen, 5), "val_loss": round(val_loss, 5),
               "val_acc": round(val_acc, 5), "val_utt_acc": round(val_utt_acc, 5),
               "seconds": round(time.time() - t0, 1), "best": is_best}
        history.write(row)
        log.info("SFE epoch %d/%d %s", epoch, epochs, row)
        if sched is not None:
            sched.step()
    history.close()
    return out


@torch.no_grad()
def _eval_sfe(model, data, labels, idx, batch_size):
    """``(loss, frame accuracy, utterance accuracy)`` on the validation frames.

    Utterance accuracy is the d-vector reading of the SFE: average each
    validation utterance's posteriors over its frames, weighted by speech
    probability, and ask whether the top speaker is the talker. With a
    random-frame split it is meaningless (the utterances were trained on);
    with ``val_split: utterance`` it is the SFE's accuracy on unseen speech.
    """
    model.eval()
    loss_sum = correct = 0
    post = torch.zeros(data.n_noisy_utterances, model.hparams["n_classes"], device=idx.device)
    for b in batches(idx, batch_size):
        target = labels[data.clean_index(b)]
        logits = model(data.bank.windows(b))
        loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
        correct += (logits.argmax(1) == target).sum().item()
        post.index_add_(0, data.utt_index[b],
                        F.softmax(logits.float(), -1) * speech_weight(logits)[:, None])
    seen = torch.unique(data.utt_index[idx])
    guess = post[seen, 1:].argmax(1) + 1              # speakers only, not class 0
    utt_acc = (guess == data.speaker_of(seen)).float().mean().item()
    return loss_sum / len(idx), correct / len(idx), utt_acc


def train_dae(cfg: Config, kind: str, epochs: Optional[int] = None,
              limit_batches: Optional[int] = None) -> Path:
    """Stage 2: SpE-DDAE (``kind='spe'``) or the DDAE baseline (``kind='ddae'``)."""
    if kind not in ("spe", "ddae"):
        raise ValueError(f"kind must be 'spe' or 'ddae', got {kind!r}")
    device = setup(cfg)
    data = load_frames(cfg, device)
    frames, bank, tr, va = data.frames, data.bank, data.train_idx, data.val_idx
    clean = torch.as_tensor(frames.clean, device=device)

    sfe, utt_feat, pooling = None, None, cfg.model.speaker_pooling
    if pooling not in POOLING:
        raise ValueError(f"unknown speaker_pooling {pooling!r}; choose from {POOLING}")
    if kind == "spe":
        sfe, _ = load_model(cfg.sfe_path, device)
        sfe.requires_grad_(False)
        log.info("speaker features from %s, pooled per %s", cfg.sfe_path, pooling)
        if pooling == "utterance":
            # the SFE is frozen, so every utterance's pooled feature is fixed:
            # computed once here, looked up per batch below
            utt_feat = utterance_features(sfe, bank.windows, len(bank), data.utt_index,
                                          data.n_noisy_utterances, cfg.train.batch_size)
    speaker = _speaker_source(sfe, utt_feat, data)
    m, t = cfg.model, cfg.train
    past, future, shifts = dae_window(cfg, bank)
    model = DAE(frames.clean.shape[1] * (past + future + 1), frames.clean.shape[1],
                m.dae_hidden, m.dae_layers, m.dropout,
                m.activation, speaker_dim=sfe.feature_dim if sfe else 0,
                concat_after=m.concat_after, output=m.output, skip=m.skip_connections,
                frontend=m.frontend, conv_channels=m.conv_channels, conv_kernel=m.conv_kernel,
                conv_strides=m.conv_strides, rnn=m.rnn, rnn_hidden=m.rnn_hidden,
                rnn_layers=m.rnn_layers, rnn_after=m.rnn_after,
                rnn_bidirectional=m.rnn_bidirectional, fusion=m.speaker_fusion,
                conv2d_channels=m.conv2d_channels, conv2d_kernel=m.conv2d_kernel,
                conv2d_strides=m.conv2d_strides, conv2d_time_out=m.conv2d_time_out,
                centre=None if past == future else past)
    init_normal_(model, m.init_std)
    if m.skip_connections:
        init_kaiming_(model)
    if m.output != "mapping":
        std = kudio.Standardizer.load(standardizer_path(cfg))
        model.set_input_stats(std.mean, std.std)
        init_passthrough_(model)
    model.to(device)
    opt = optimizer(cfg, model.parameters())
    mixer = dynamic_mixer(cfg, data, device, t.dae_snrs) if t.dae_dynamic_mix else None
    mix_gen = torch.Generator().manual_seed(cfg.train.seed + 1)
    epochs = epochs or (cfg.train.spe_epochs if kind == "spe" else cfg.train.ddae_epochs)
    sched = scheduler(cfg, opt, epochs)
    out = cfg.run_dir / f"{kind}.pt"
    history = _EpochLog(cfg.run_dir / f"{kind}_log.csv",
                        ["epoch", "lr", "train_loss", "val_loss", "seconds", "best"])
    gen = torch.Generator().manual_seed(cfg.train.seed)
    best = float("inf")
    seq = m.rnn != "none"
    micro = None if seq else t.micro_batch
    extras = ["skip connections"] * m.skip_connections
    extras += [f"speaker fusion {m.speaker_fusion}"] * (sfe is not None and m.speaker_fusion != "concat")
    extras += [f"conv frontend {m.conv_channels}"] * (m.frontend == "conv")
    extras += [f"conv2d frontend {m.conv2d_channels}"] * (m.frontend == "conv2d")
    extras += [f"window -{past}..+{future} frames"] * (shifts is not None)
    extras += [f"batches in pieces of {micro} frames"] * bool(micro)
    extras += [f"{'bi' if m.rnn_bidirectional else ''}{m.rnn} {m.rnn_layers} x {m.rnn_hidden} "
               f"after layer {m.rnn_after}, sequences of {t.seq_len} frames"] * seq
    log.info("%s: %d parameters (%d x %d %s%s), %s output, %d train / %d val frames, "
             "%d epochs, dynamic mixing %s", kind.upper(),
             sum(p.numel() for p in model.parameters()), m.dae_layers, m.dae_hidden,
             m.activation, "".join(", " + e for e in extras), m.output,
             len(tr), len(va), epochs, t.dae_dynamic_mix)
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if mixer is not None:      # fresh noise, crop and SNR for every training mixture
            n = data.n_clean
            for v in range(frames.n_versions):
                mixer.mix_into(bank.x[v * n:(v + 1) * n], mixer.draw(mix_gen))
            if utt_feat is not None:   # the pooled speaker features follow the new mixtures
                utt_feat = utterance_features(sfe, bank.windows, len(bank), data.utt_index,
                                              data.n_noisy_utterances, cfg.train.batch_size)
                speaker = _speaker_source(sfe, utt_feat, data)
            # hand the mixer's large temporaries back: with a big DAE the cached blocks
            # push a 12 GB card over its memory, and Windows then pages to host RAM
            if device.type == "cuda":
                torch.cuda.empty_cache()
        model.train()
        loss_sum = seen = 0
        if seq:
            run = chunks(tr, bank.first, bank.last, t.seq_len,
                         max(1, t.batch_size // t.seq_len), gen)
        else:
            run = ((idx, None) for idx in batches(tr, cfg.train.batch_size, gen))
        for b, (idx, valid) in enumerate(run):
            if limit_batches and b >= limit_batches:
                break
            opt.zero_grad(set_to_none=True)
            loss, n = _dae_backward(model, speaker, data, clean, idx, valid, shifts, micro)
            opt.step()
            loss_sum += loss * n
            seen += n
        val_loss = _eval_dae(model, speaker, data, clean, va,
                             min(cfg.train.batch_size, micro or cfg.train.batch_size),
                             t.seq_len if seq else None, shifts)
        is_best = val_loss < best
        if is_best:
            best = val_loss
            _save(out, kind, model, epoch, {"val_loss": val_loss}, cfg,
                  speaker_pooling=pooling if kind == "spe" else None,
                  dae_context=[past, future])
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"],
               "train_loss": round(loss_sum / seen, 6),
               "val_loss": round(val_loss, 6), "seconds": round(time.time() - t0, 1),
               "best": is_best}
        history.write(row)
        log.info("%s epoch %d/%d %s", kind.upper(), epoch, epochs, row)
        if sched is not None:
            sched.step()
    history.close()
    return out


def dae_window(cfg: Config, bank: FrameBank):
    """``(past, future, shifts)`` of the DAE's input window.

    ``shifts`` is ``None`` when the window is the bank's own (the SFE's), so the
    usual case gathers exactly what it always did.
    """
    ctx = cfg.features.context
    past = ctx if cfg.model.context_past is None else cfg.model.context_past
    future = ctx if cfg.model.context_future is None else cfg.model.context_future
    shifts = None if (past, future) == (ctx, ctx) else bank.make_shifts(past, future)
    return past, future, shifts


def _dae_error(model, speaker, data, clean, idx, valid=None, shifts=None):
    """``(summed squared error, frames)`` of a batch.

    *idx* is a vector of frames, or for a sequence model ``(sequences, length)``
    with a *valid* mask of the same shape (padding of short utterances).
    *shifts* is the DAE's own window (:func:`dae_window`).
    """
    flat = idx.reshape(-1)
    x = data.bank.windows(flat, shifts)
    spk = speaker(flat)
    if idx.dim() == 2:
        x = x.reshape(*idx.shape, -1)
        spk = spk.reshape(*idx.shape, -1) if spk is not None else None
    sq = (model(x, spk) - clean[data.clean_index(idx)]) ** 2
    if valid is None:
        return sq.sum(), len(flat)
    return (sq * valid[..., None]).sum(), int(valid.sum())


def _dae_backward(model, speaker, data, clean, idx, valid=None, shifts=None, micro=None):
    """Backpropagate a batch's mean squared error; returns ``(loss, frames)``.

    With *micro*, a frame batch goes through the model in pieces of at most
    *micro* frames, each piece's error divided by the whole batch's size, so the
    accumulated gradients are the whole batch's (up to summation order).
    """
    if not micro or valid is not None or len(idx) <= micro:
        err, n = _dae_error(model, speaker, data, clean, idx, valid, shifts)
        loss = err / (n * clean.shape[1])
        loss.backward()
        return loss.item(), n
    n, loss = len(idx), 0.0
    for part in idx.split(micro):
        err, _ = _dae_error(model, speaker, data, clean, part, None, shifts)
        piece = err / (n * clean.shape[1])
        piece.backward()
        loss += piece.item()
    return loss, n


@torch.no_grad()
def _eval_dae(model, speaker, data, clean, idx, batch_size, seq_len=None,
              shifts=None) -> float:
    """Mean squared error per frame and bin over the validation frames *idx*."""
    model.eval()
    if seq_len:
        run = chunks(idx, data.bank.first, data.bank.last, seq_len,
                     max(1, batch_size // seq_len))
    else:
        run = ((b, None) for b in batches(idx, batch_size))
    loss_sum = frames = 0
    for b, valid in run:
        err, n = _dae_error(model, speaker, data, clean, b, valid, shifts)
        loss_sum += err.item() / clean.shape[1]
        frames += n
    if frames != len(idx):
        raise RuntimeError(f"validation covered {frames} of {len(idx)} frames")
    return loss_sum / frames


def _speaker_source(sfe, utt_feat, data):
    """``speaker(idx)`` -> the speaker feature for a batch of rows, or ``None`` (DDAE).

    A per-frame feature reads the SFE's own window, whatever window the DAE uses.
    """
    if sfe is None:
        return lambda idx: None
    if utt_feat is not None:
        return lambda idx: utt_feat[data.utt_index[idx]]

    @torch.no_grad()
    def per_frame(idx):
        return sfe.embed(data.bank.windows(idx))
    return per_frame
