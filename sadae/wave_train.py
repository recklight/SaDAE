"""Waveform-segment training of MP-SENet on VoiceBank+DEMAND.

The step is the authors' ``train.py`` (https://github.com/yxlu-0102/MP-SENet,
MIT, see ``LICENSES/MP-SENet.txt``), with the recipe in :class:`sadae.config.Wave`:

* every utterance is scaled to unit noisy RMS, then a random 2-s segment is cut
  (shorter ones zero-padded);
* the metric discriminator learns to predict the normalised wide-band PESQ of
  the enhanced segment (``(pesq - 1) / 3.5``; 1 for clean against clean);
* the generator loss is 0.9 magnitude + 0.3 anti-wrapped phase + 0.1 complex
  (x2) + 0.1 STFT consistency (x2) + 0.05 metric + 0.2 time (L1), all as upstream.

Differences: the best checkpoint is chosen on a hold-out of whole training
utterances (``wave.val_fraction``), not on the test set; and training resumes:
every validation also writes ``runs/<run>/mpsenet_last.pt`` (both networks and
optimisers, the epoch order and position, the random states), and rerunning the
same command continues from it, so a reboot costs at most ``wave.val_every`` steps.

Outputs in ``runs/<run>/``: ``mpsenet.pt`` (best validation PESQ from
``wave.best_from_epoch``; what ``evaluate ... mpsenet`` reads), ``mpsenet_log.csv``,
``val_files.txt``.
"""
from __future__ import annotations

import csv
import logging
import time
from pathlib import Path
from typing import Optional

import kudio
import numpy as np
import torch
import torch.nn.functional as F

from sadae import mpsenet as M
from sadae.config import Config
from sadae.train import setup

log = logging.getLogger(__name__)

FIELDS = ["step", "epoch", "lr", "loss_gen", "loss_disc", "mag", "pha", "com", "stft", "time",
          "metric", "pesq_none", "val_pesq", "val_mag", "best", "seconds"]


def _load(cfg: Config, limit: Optional[int] = None):
    """Unit-noisy-RMS ``(clean, noisy, names)`` of the training pairs (the first *limit*)."""
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / "train.json")[:limit]
    clean, noisy, names = [], [], []
    for p in pairs:
        c, _ = kudio.file_load(p.clean)
        n, _ = kudio.file_load(p.noisy)
        m = min(len(c), len(n))
        c, n = np.asarray(c[:m], np.float32), np.asarray(n[:m], np.float32)
        norm = np.sqrt(m / np.sum(n.astype(np.float64) ** 2)).astype(np.float32)
        clean.append(c * norm)
        noisy.append(n * norm)
        names.append(Path(p.noisy).stem)
    return clean, noisy, names


def _segments(clean, noisy, idx, seg, rng):
    cs, ns = [], []
    for i in idx:
        c, n = clean[i], noisy[i]
        if len(c) >= seg:
            s = int(rng.integers(0, len(c) - seg + 1))
            c, n = c[s:s + seg], n[s:s + seg]
        else:
            c, n = np.pad(c, (0, seg - len(c))), np.pad(n, (0, seg - len(n)))
        cs.append(c)
        ns.append(n)
    return np.stack(cs), np.stack(ns)


def train(cfg: Config, epochs: Optional[int] = None, limit_steps: Optional[int] = None) -> Path:
    if cfg.data.corpus != "vbd":
        raise ValueError("train mpsenet expects VoiceBank+DEMAND pairs (data.corpus: vbd)")
    device = setup(cfg)
    w = cfg.wave
    epochs = epochs or w.epochs
    torch.manual_seed(w.seed)
    out = cfg.run_dir
    out.mkdir(parents=True, exist_ok=True)

    clean, noisy, names = _load(cfg, 200 if limit_steps else None)   # smoke tests: 200 pairs
    split = np.random.default_rng(w.seed).permutation(len(clean))
    n_val = int(round(w.val_fraction * len(clean)))
    val_idx, tr_idx = np.sort(split[:n_val]), np.sort(split[n_val:])
    (out / "val_files.txt").write_text("\n".join(names[i] for i in val_idx) + "\n", encoding="utf-8")
    if limit_steps:
        val_idx = val_idx[:8]
    steps_per_epoch = len(tr_idx) // w.batch_size
    if w.batch_size % w.groups:
        raise ValueError(f"wave.batch_size {w.batch_size} is not a multiple of wave.groups {w.groups}")

    h = {**M.HPARAMS, "batch_first": w.batch_first, "rnn_batch_first": w.rnn_batch_first,
         "grad_checkpoint": w.grad_checkpoint}
    gen = M.build(h).to(device)
    disc = M.MetricDiscriminator().to(device)
    opt_g = torch.optim.AdamW(gen.parameters(), w.lr, betas=tuple(w.betas), weight_decay=w.weight_decay)
    opt_d = torch.optim.AdamW(disc.parameters(), w.lr, betas=tuple(w.betas), weight_decay=w.weight_decay)
    sch_g = torch.optim.lr_scheduler.ExponentialLR(opt_g, gamma=w.lr_decay)
    sch_d = torch.optim.lr_scheduler.ExponentialLR(opt_d, gamma=w.lr_decay)
    rng = np.random.default_rng(w.seed + 1)
    step, epoch, pos, best, order = 0, 0, 0, 0.0, None

    last = out / "mpsenet_last.pt"
    if last.exists() and not limit_steps:
        st = torch.load(last, map_location=device, weights_only=False)   # our own file
        gen.load_state_dict(st["generator"])
        disc.load_state_dict(st["discriminator"])
        opt_g.load_state_dict(st["opt_g"])
        opt_d.load_state_dict(st["opt_d"])
        sch_g.load_state_dict(st["sch_g"])
        sch_d.load_state_dict(st["sch_d"])
        step, epoch, pos, best, order = st["step"], st["epoch"], st["pos"], st["best"], st["order"]
        rng.bit_generator.state = st["rng"]
        # the random states were loaded onto the device with everything else;
        # the setters want CPU byte tensors
        torch.set_rng_state(st["torch_rng"].cpu())
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(st["cuda_rng"].cpu())
        log.info("resuming from step %d (epoch %d, position %d), best validation PESQ %.4f",
                 step, epoch + 1, pos, best)
    log_path = out / "mpsenet_log.csv"
    fh = open(log_path, "a" if step else "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=FIELDS)
    if not step:
        writer.writeheader()

    n_params = sum(p.numel() for p in gen.parameters())
    log.info("MP-SENet: %.4fM parameters, attention batch_first %s, GRU batch_first %s, "
             "gradient checkpointing %s; "
             "%d train / %d val utterances, %d steps per epoch of %d x %.1f s in %d pass(es), %d epochs",
             n_params / 1e6, w.batch_first, w.rnn_batch_first, w.grad_checkpoint, len(tr_idx), len(val_idx),
             steps_per_epoch, w.batch_size, w.segment / cfg.audio.sr, w.groups, epochs)
    stft = dict(n_fft=h["n_fft"], hop_size=h["hop_size"], win_size=h["win_size"],
                compress_factor=h["compress_factor"])
    lw = w.loss_weights
    ones = torch.ones(w.batch_size, device=device)
    pesq = M.BatchPESQ(w.pesq_workers, cfg.audio.sr)
    torch.backends.cudnn.benchmark = True
    acc, t0, t_step = {}, time.time(), time.time()

    try:
        while epoch < epochs:
            if order is None or pos >= steps_per_epoch:
                if order is not None:                       # an epoch ended
                    sch_g.step()
                    sch_d.step()
                    epoch += 1
                    if epoch >= epochs:
                        break
                order, pos = rng.permutation(tr_idx), 0
            idx = order[pos * w.batch_size:(pos + 1) * w.batch_size]
            c_np, n_np = _segments(clean, noisy, idx, w.segment, rng)
            c_audio = torch.from_numpy(c_np).to(device)
            n_audio = torch.from_numpy(n_np).to(device)

            c_mag, c_pha, c_com = M.mag_pha_stft(c_audio, **stft)
            n_mag, n_pha, _ = M.mag_pha_stft(n_audio, **stft)
            # one pass per group (data-parallel GPUs upstream); losses then
            # average over the whole batch, as DDP averages the gradients
            outs = [gen(m, ph) for m, ph in zip(n_mag.chunk(w.groups), n_pha.chunk(w.groups))]
            mag_g, pha_g, com_g = (torch.cat(t) for t in zip(*outs))
            audio_g = M.mag_pha_istft(mag_g, pha_g, **stft)
            mag_hat, _, com_hat = M.mag_pha_stft(audio_g, **stft)
            target = pesq(list(c_np), list(audio_g.detach().cpu().numpy()))

            # discriminator
            opt_d.zero_grad(set_to_none=True)
            loss_d = F.mse_loss(ones, disc(c_mag, c_mag).flatten())
            if target is not None:
                loss_d = loss_d + F.mse_loss(target.to(device), disc(c_mag, mag_hat.detach()).flatten())
            loss_d.backward()
            opt_d.step()

            # generator
            opt_g.zero_grad(set_to_none=True)
            parts = {"mag": F.mse_loss(c_mag, mag_g),
                     "pha": sum(M.phase_losses(c_pha, pha_g)),
                     "com": F.mse_loss(c_com, com_g) * 2,
                     "stft": F.mse_loss(com_g, com_hat) * 2,
                     "metric": F.mse_loss(disc(c_mag, mag_hat).flatten(), ones),
                     "time": F.l1_loss(c_audio, audio_g)}
            loss_g = sum(lw[k] * v for k, v in parts.items())
            loss_g.backward()
            opt_g.step()

            for k, v in parts.items():
                acc[k] = acc.get(k, 0.0) + float(v)
            acc["loss_gen"] = acc.get("loss_gen", 0.0) + float(loss_g)
            acc["loss_disc"] = acc.get("loss_disc", 0.0) + float(loss_d)
            acc["pesq_none"] = acc.get("pesq_none", 0) + (target is None)
            acc["n"] = acc.get("n", 0) + 1
            step += 1
            pos += 1
            if step % 500 == 0:
                log.info("step %d (epoch %d): gen %.3f disc %.3f, %.3f s/step", step, epoch + 1,
                         acc["loss_gen"] / acc["n"], acc["loss_disc"] / acc["n"],
                         (time.time() - t_step) / 500)
                t_step = time.time()
            done = limit_steps and step >= limit_steps
            if step % w.val_every == 0 or done:
                val_pesq, val_mag = _validate(gen, clean, noisy, val_idx, stft, pesq, device)
                is_best = epoch >= w.best_from_epoch or bool(limit_steps)
                is_best = is_best and val_pesq > best
                if is_best:
                    best = val_pesq
                    torch.save({"hparams": h, "generator": gen.state_dict(), "step": step,
                                "epoch": epoch + 1, "val_pesq": val_pesq, "config": cfg.to_dict()},
                               M.checkpoint_path(out))
                n = acc.pop("n")
                row = {k: round(acc[k] / n, 5) for k in acc if k != "pesq_none"}
                row.update(step=step, epoch=epoch + 1, lr=opt_g.param_groups[0]["lr"],
                           pesq_none=acc["pesq_none"], val_pesq=round(val_pesq, 4),
                           val_mag=round(val_mag, 5), best=is_best, seconds=round(time.time() - t0, 1))
                writer.writerow(row)
                fh.flush()
                log.info("step %d (epoch %d): validation PESQ %.4f%s", step, epoch + 1, val_pesq,
                         " (best)" if is_best else "")
                acc, t0 = {}, time.time()
                if not limit_steps:
                    torch.save({"generator": gen.state_dict(), "discriminator": disc.state_dict(),
                                "opt_g": opt_g.state_dict(), "opt_d": opt_d.state_dict(),
                                "sch_g": sch_g.state_dict(), "sch_d": sch_d.state_dict(),
                                "step": step, "epoch": epoch, "pos": pos, "best": best,
                                "order": order, "rng": rng.bit_generator.state,
                                "torch_rng": torch.get_rng_state(),
                                "cuda_rng": torch.cuda.get_rng_state() if device.type == "cuda" else None},
                               last.with_suffix(".tmp"))
                    last.with_suffix(".tmp").replace(last)
            if done:
                break
    finally:
        pesq.close()
        fh.close()
    log.info("done at step %d, best validation PESQ %.4f", step, best)
    return M.checkpoint_path(out)


@torch.no_grad()
def _validate(gen, clean, noisy, idx, stft, pesq, device):
    """Mean wide-band PESQ and magnitude loss over whole validation utterances."""
    gen.eval()
    bench = torch.backends.cudnn.benchmark
    torch.backends.cudnn.benchmark = False                  # every utterance has its own length
    refs, outs, mags = [], [], []
    for i in idx:
        c = torch.from_numpy(clean[i])[None].to(device)
        n = torch.from_numpy(noisy[i])[None].to(device)
        c_mag, _, _ = M.mag_pha_stft(c, **stft)
        n_mag, n_pha, _ = M.mag_pha_stft(n, **stft)
        mag_g, pha_g, _ = gen(n_mag, n_pha)
        mags.append(float(F.mse_loss(c_mag, mag_g)))
        audio = M.mag_pha_istft(mag_g, pha_g, **stft)
        refs.append(clean[i][:audio.shape[1]])
        outs.append(audio[0].cpu().numpy())
    scores = pesq.scores(refs, outs)
    torch.backends.cudnn.benchmark = bench
    gen.train()
    ok = scores[scores >= 0]
    return (float(ok.mean()) if len(ok) else float("nan")), float(np.mean(mags))
