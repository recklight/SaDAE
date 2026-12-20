"""What does the pooled speaker feature S~ encode? Linear probes on the test set.

The SaDAE gets one S~ per utterance (the SFE's last hidden layer, pooled by
speech probability). The swap test (``sadae.swap``) showed that the SaDAE
reacts to the speaker *and* to the noise condition behind S~. Here S~ itself is
read out, without the enhancement network:

1. **Probes.** A linear classifier (standardised inputs, multinomial logistic
   regression) predicts the talker (24), gender, noise type (4) and SNR (4)
   from S~ of the noisy test mixtures. Folds never share what is being
   generalised over:

   - talker: folds by sentence, so a talker is recognised from a sentence
     the probe never saw (each fold holds one of each talker's 8 sentences);
   - gender, noise, SNR: folds by talker (one female and two male talkers per
     fold), so the probe works on unseen voices.

   The same probes on the utterance mean and standard deviation of the noisy
   log-power spectrum (514 values, no speaker supervision) show how much of
   the answer a plain long-term spectrum already gives. The talker probe also
   runs on S~ of the clean recordings.
2. **Variance shares.** The test set crosses talker x sentence x noise x SNR,
   so the between-group sums of squares of S~ split into main effects
   (eta squared, summed over dimensions); the rest is sentence and interactions.
3. **Gain vs. S~ fidelity.** If the run has scored ``test`` with its SaDAE
   and DDAE, the per-file PESQ gain is set against the cosine between the
   mixture's S~ and the clean recording's S~ and against the SFE's confidence
   (largest pooled posterior over the 462 training talkers), by Spearman's
   rho overall and within each SNR.

Accuracies come with talker-bootstrap intervals (``sadae.stats``). Everything
goes to ``runs/<run>/probe/``: ``features.npz`` (cached S~), ``probes.csv``,
``summary.json``, ``summary.md``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Sequence

import kudio
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from sadae import stats
from sadae.config import Config
from sadae.enhance import Enhancer
from sadae.features import logspec
from sadae.speaker import pool, speech_weight

log = logging.getLogger(__name__)

TARGETS = ("speaker", "gender", "noise", "snr")


def sentence_folds(speaker: Sequence[str], utt: Sequence[str]) -> np.ndarray:
    """Fold of each row: the rank of its sentence among its talker's sentences."""
    df = pd.DataFrame({"s": list(speaker), "u": list(utt)})
    ranks = {}
    for s, g in df.groupby("s"):
        ranks.update({(s, u): k for k, u in enumerate(sorted(g["u"].unique()))})
    return np.array([ranks[(s, u)] for s, u in zip(df.s, df.u)])


def speaker_folds(speaker: Sequence[str], n_folds: int = 8) -> np.ndarray:
    """Fold of each row by talker, dealing each gender's talkers round the folds."""
    fold = {}
    for gender in ("f", "m"):
        talkers = sorted({s for s in speaker if s[0].lower() == gender})
        fold.update({s: k % n_folds for k, s in enumerate(talkers)})
    return np.array([fold[s] for s in speaker])


def eta_squared(x: np.ndarray, groups: Sequence) -> float:
    """Share of the total sum of squares of rows *x* between the *groups*."""
    x = np.asarray(x, dtype=np.float64)
    centred = x - x.mean(0)
    total = float((centred ** 2).sum())
    df = pd.DataFrame(centred)
    means = df.groupby(np.asarray(groups)).mean()
    counts = pd.Series(np.asarray(groups)).value_counts().reindex(means.index).to_numpy()
    between = float((counts[:, None] * means.to_numpy() ** 2).sum())
    return between / total


def cross_val_predict(x: np.ndarray, y: Sequence, folds: np.ndarray, c: float = 1.0
                      ) -> np.ndarray:
    """Out-of-fold predictions of a standardised logistic regression."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(y)
    pred = np.empty(len(y), dtype=y.dtype)
    for k in np.unique(folds):
        test = folds == k
        model = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
        model.fit(x[~test], y[~test])
        pred[test] = model.predict(x[test])
    return pred


@torch.no_grad()
def describe(enh: Enhancer, y: np.ndarray) -> Dict[str, np.ndarray]:
    """S~, the SFE's confidence and the long-term spectrum of waveform *y*."""
    emb, logits = enh.sfe.features(enh.windows(y))
    w = speech_weight(logits)
    post = pool(F.softmax(logits.float(), dim=-1), w)[0, 1:]      # drop non-speech
    lps = logspec(enh.stft, y)
    return {"vec": pool(emb, w)[0].cpu().numpy(),
            "conf": float((post / post.sum()).max()),
            "speech": float(w.mean()),
            "lps": np.concatenate([lps.mean(0), lps.std(0)]).astype(np.float32)}


def extract(cfg: Config, split: str = "test") -> Dict[str, np.ndarray]:
    """Features of every mixture of *split* and of every clean recording (cached)."""
    cache = cfg.run_dir / "probe" / f"features_{split}.npz"
    if cache.exists():
        return dict(np.load(cache, allow_pickle=False))
    enh = Enhancer(cfg, "spe")
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / f"{split}.json")
    rows: Dict[str, List] = {k: [] for k in ("mixture", "speaker", "utt", "noise", "snr",
                                             "vec", "conf", "speech", "lps")}
    clean: Dict[str, Dict[str, np.ndarray]] = {}
    for p in tqdm(pairs, desc="probe features"):
        speaker, utt = Path(p.clean).parent.name, Path(p.clean).stem
        noisy, _ = kudio.file_load(p.noisy)
        d = describe(enh, noisy)
        for k in ("vec", "conf", "speech", "lps"):
            rows[k].append(d[k])
        rows["mixture"].append(f"{speaker}/{Path(p.noisy).name}")
        rows["speaker"].append(speaker)
        rows["utt"].append(utt)
        rows["noise"].append(str(p.noise))
        rows["snr"].append(float(p.snr_db))
        key = f"{speaker}/{utt}"
        if key not in clean:
            clean[key] = describe(enh, kudio.file_load(p.clean)[0])
    keys = sorted(clean)
    out = {k: np.asarray(v) for k, v in rows.items()}   # ("file" would clash with np.savez)
    out.update({"clean_key": np.asarray(keys),
                "clean_vec": np.stack([clean[k]["vec"] for k in keys])})
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


def _accuracy(correct: np.ndarray, speaker: np.ndarray) -> List[float]:
    m, lo, hi = stats.paired_diff(pd.Series(correct.astype(float)), pd.Series(speaker))
    return [m, lo, hi]


def probes(f: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Accuracy of every probe, with chance level and talker-bootstrap interval."""
    speaker = f["speaker"]
    gender = np.array([s[0].lower() for s in speaker])
    labels = {"speaker": speaker, "gender": gender, "noise": f["noise"],
              "snr": f["snr"].astype(int).astype(str)}
    by_sentence = sentence_folds(speaker, f["utt"])
    by_talker = speaker_folds(speaker)
    rows = []
    for feature, x in (("S~ noisy", f["vec"]), ("LPS mean+std", f["lps"])):
        for target in TARGETS:
            y = labels[target]
            folds = by_sentence if target == "speaker" else by_talker
            correct = cross_val_predict(x, y, folds) == y
            chance = pd.Series(y).value_counts(normalize=True).max()
            rows.append({"feature": feature, "target": target, "subset": "all",
                         "chance": chance, **dict(zip(("acc", "lo", "hi"),
                                                      _accuracy(correct, speaker)))})
            if target == "speaker":        # talker identity by SNR
                for snr in sorted(set(f["snr"])):
                    sel = f["snr"] == snr
                    rows.append({"feature": feature, "target": target,
                                 "subset": f"snr {snr:g}", "chance": chance,
                                 **dict(zip(("acc", "lo", "hi"),
                                            _accuracy(correct[sel], speaker[sel])))})
    # talker probe on the clean recordings' S~ (8 sentences per talker)
    cs = np.array([k.split("/")[0] for k in f["clean_key"]])
    cu = np.array([k.split("/")[1] for k in f["clean_key"]])
    correct = cross_val_predict(f["clean_vec"], cs, sentence_folds(cs, cu)) == cs
    rows.append({"feature": "S~ clean", "target": "speaker", "subset": "all",
                 "chance": 1 / len(set(cs)), **dict(zip(("acc", "lo", "hi"),
                                                        _accuracy(correct, cs)))})
    return pd.DataFrame(rows)


def variance_shares(f: Dict[str, np.ndarray]) -> Dict[str, float]:
    x = f["vec"]
    sentence = np.char.add(np.char.add(f["speaker"].astype(str), "/"), f["utt"].astype(str))
    shares = {"speaker": eta_squared(x, f["speaker"]), "noise": eta_squared(x, f["noise"]),
              "snr": eta_squared(x, f["snr"])}
    shares["sentence (within talker)"] = eta_squared(x, sentence) - shares["speaker"]
    shares["rest (interactions)"] = 1 - sum(shares.values())
    return shares


def _partial_rank(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of *x* and *y* with the ranks of *z* regressed out of both."""
    from scipy.stats import rankdata

    zz = np.column_stack([np.ones(len(z)), rankdata(z)])
    res = lambda v: rankdata(v) - zz @ np.linalg.lstsq(zz, rankdata(v), rcond=None)[0]
    return float(np.corrcoef(res(x), res(y))[0, 1])


def gain_relation(cfg: Config, f: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Spearman's rho of the per-file SaDAE - DDAE PESQ gain with S~ fidelity and confidence.

    Both quantities also track how hard a file is (a noisier mixture has a less
    faithful S~ and more room to improve), so besides the overall rho the means
    over the 16 noise x SNR cells are given, plain and with the noisy input's
    PESQ partialled out (when the run scored the noisy input).
    """
    from scipy.stats import spearmanr

    path = cfg.run_dir / "eval" / "scores.csv"
    if not path.exists():
        return {}
    scores = pd.read_csv(path)
    piv = scores.pivot_table(index="file", columns="system", values="pesq")
    if not {"spe", "ddae"} <= set(piv.columns):
        return {}
    clean = dict(zip(f["clean_key"], f["clean_vec"]))
    ref = np.stack([clean[f"{s}/{u}"] for s, u in zip(f["speaker"], f["utt"])])
    v = f["vec"]
    cos = (v * ref).sum(1) / (np.linalg.norm(v, axis=1) * np.linalg.norm(ref, axis=1))
    df = pd.DataFrame({"file": f["mixture"], "noise": f["noise"], "snr": f["snr"],
                       "cos_clean": cos, "confidence": f["conf"]}).set_index("file")
    df["gain"] = (piv["spe"] - piv["ddae"]).reindex(df.index)
    if "noisy" in piv:
        df["noisy_pesq"] = piv["noisy"].reindex(df.index)
    cells = list(df.groupby(["noise", "snr"]))
    out = {}
    for name in ("cos_clean", "confidence"):
        within = [spearmanr(g[name], g["gain"])[0] for _, g in cells]
        out[name] = {"rho": float(spearmanr(df[name], df["gain"])[0]),
                     "rho_within_cell_mean": float(np.mean(within)),
                     "cells_negative": int(sum(r < 0 for r in within)),
                     "mean": float(df[name].mean())}
        if "noisy_pesq" in df:
            out[name]["partial_rho_within_cell_mean"] = float(np.mean(
                [_partial_rank(g[name].to_numpy(), g["gain"].to_numpy(),
                               g["noisy_pesq"].to_numpy()) for _, g in cells]))
    out["cos_clean_by_snr"] = {f"{k:g}": float(v) for k, v in
                               df.groupby("snr")["cos_clean"].mean().items()}
    return out


def run(cfg: Config, split: str = "test") -> Dict:
    f = extract(cfg, split)
    table = probes(f)
    result = {"split": split, "files": int(len(f["mixture"])),
              "variance_shares": variance_shares(f),
              "gain_relation": gain_relation(cfg, f) if split == "test" else {}}
    out_dir = cfg.run_dir / "probe"
    table.to_csv(out_dir / f"probes_{split}.csv", index=False)
    (out_dir / f"summary_{split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (out_dir / f"summary_{split}.md").write_text(summary(table, result), encoding="utf-8")
    log.info("probe results written to %s", out_dir)
    return {"table": table, **result}


def summary(table: pd.DataFrame, result: Dict) -> str:
    lines = [f"# S~ probes: {result['split']} ({result['files']} mixtures)\n",
             "Linear probes (standardised logistic regression). Talker: folds by sentence; "
             "gender, noise, SNR: folds by talker. 95% talker-bootstrap intervals.\n",
             "| feature | target | subset | accuracy | 95% CI | chance |", "|---|---|---|---|---|---|"]
    for r in table.itertuples():
        lines.append(f"| {r.feature} | {r.target} | {r.subset} | {r.acc:.3f} | "
                     f"[{r.lo:.3f}, {r.hi:.3f}] | {r.chance:.3f} |")
    lines += ["", "## Variance of S~ (eta squared, summed over dimensions)\n",
              "| factor | share |", "|---|---|"]
    lines += [f"| {k} | {v:.3f} |" for k, v in result["variance_shares"].items()]
    g = result.get("gain_relation") or {}
    if g:
        lines += ["", "## Per-file PESQ gain (SaDAE - DDAE) vs. S~\n",
                  "Within-cell values are means over the 16 noise x SNR cells; the partial rho "
                  "removes the noisy input's PESQ (file difficulty).\n",
                  "| quantity | mean | Spearman rho | within cell | cells < 0 | partial, within cell |",
                  "|---|---|---|---|---|---|"]
        for name in ("cos_clean", "confidence"):
            r = g[name]
            lines.append(f"| {name} | {r['mean']:.3f} | {r['rho']:+.3f} | "
                         f"{r['rho_within_cell_mean']:+.3f} | {r['cells_negative']}/16 | "
                         f"{r.get('partial_rho_within_cell_mean', float('nan')):+.3f} |")
        lines += ["", "cos(S~ noisy, S~ clean) by SNR: " + ", ".join(
            f"{k} dB {v:.3f}" for k, v in g["cos_clean_by_snr"].items())]
    return "\n".join(lines) + "\n"
