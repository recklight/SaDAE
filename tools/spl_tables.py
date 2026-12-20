"""Numbers for the SaDAE paper, straight from runs/<run>/eval*/scores.csv.

    py -3.10 tools/spl_tables.py [--out paper/sadae_spl]

Every cell is a mean over the 3,072 (test), 2,304 (test_seen) or 5,120 (held-out)
files, and over seeds where a row has several; every gain is the seed-mean per-file
difference SaDAE - DDAE with a 95% interval from a bootstrap over talkers and seeds
(``sadae.stats.seed_talker_diff``; SaDAE and DDAE stay paired within a seed). The
talker-only intervals (talkers resampled, seeds averaged first) are listed too, to show how
much the seed variance widens each interval.
Writes ``<out>/results.md`` (each number with the runs it comes from) and the
complete floats the paper inputs (``--latex DIR``, default ``<out>/generated``),
where every number not available yet is ``\\tbd`` (printed "TBD").
Run from the repository root.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sadae.stats import paired_diff, retention, seed_talker_diff  # noqa: E402

RUNS = Path("runs")
METRICS = ("pesq", "pesq_wb", "stoi", "estoi", "si_sdr", "sdi")
HEAD = {"pesq": "PESQ-NB", "pesq_wb": "PESQ-WB", "stoi": "STOI", "estoi": "ESTOI",
        "si_sdr": "SI-SDR", "sdi": "SDI"}
DIGITS = {"pesq": 3, "pesq_wb": 3, "stoi": 3, "estoi": 3, "si_sdr": 2, "sdi": 3}

#: SaDAE-MLP, the 2019 network (5 x 2048 sigmoid, S~ after layer 2), 3 seeds each.
#: The is27_wb_* runs re-score the original checkpoints (copied, see SOURCE.txt in
#: each) so that WB-PESQ and ESTOI exist; their NB-PESQ matches the original eval.
RECIPES: Dict[str, Dict] = {
    # the output form and mixing of the 2019 paper, with this paper's SFE, pooling and optimizer
    "baseline": {"label": "baseline recipe (mapping, fixed mixtures, 50 ep.)",
             "runs": ["is27_wb_v5_s2019", "is27_wb_v5_s2020", "is27_wb_v5_s2021"],
             "original": ["v5_spe_wdls+v5", "v5_spe_wdls_s2+v5_ddae_s2",
                          "v5_spe_wdls_s3+v5_ddae_s3"]},
    # dropout 0 for both networks, each chosen by its own seed-2019 sweep on test (DROPOUT_SWEEP);
    # SaDAE and DDAE were trained in separate run folders
    "improved": {"label": "improved recipe (gain mask, dynamic mixing, 200 ep., dropout 0)",
               "runs": ["do00_s2019", "do00_s2020", "do00_s2021"],
               "original": ["pap_spe_do00_s2019+pap_ddae_do00_s2019", "pap_spe_do00_s2020+pap_ddae_do00_s2020",
                            "pap_spe_do00_s2021+pap_ddae_do00_s2021"]},
}
#: run names that stand for a SaDAE and a DDAE trained in separate folders (alias -> system -> run)
SPLIT_RUNS: Dict[str, Dict[str, str]] = {
    f"do00_s{s}": {"spe": f"pap_spe_do00_s{s}", "ddae": f"pap_ddae_do00_s{s}"} for s in (2019, 2020, 2021)}
#: the improved recipe as first run, with dropout 0.2 in both networks (3 seeds); Fig. 2, the
#: probes, Table 2 and the controls use this dropout
IMPROVED_DO20 = ["is27_wb_v7_e200", "is27_wb_v7_s2020", "is27_wb_v7_s2021"]
#: the dropout sweep of the improved recipe, seed 2019, run for each network on its own
DROPOUT_SWEEP = [("0.2", "is27_wb_v7_e200", "is27_wb_v7_e200"),
                 ("0.1", "pap_spe_do10_s2019", "pap_ddae_do10_s2019"),
                 ("0", "pap_spe_do00_s2019", "pap_ddae_do00_s2019")]
#: experiment C (registered 2026-10-28): DDAE with mapping and dynamic mixing,
#: dropout 0.2, 200 epochs, 3 seeds
MAPDM_E200 = [f"pap_mapdm_e200_s{s}" for s in (2019, 2020, 2021)]
ORACLE = "is27_oracle"
#: T7: output (mapping / mask) x mixing (fixed / dynamic), SaDAE-MLP, 100 epochs, seed 2019
T7 = [("mapping", "fixed", "is27_t7mlp_mapfix"), ("mapping", "dynamic", "is27_t7mlp_mapdm"),
      ("mask", "fixed", "is27_t7mlp_maskfix"), ("mask", "dynamic", "is27_wb_v7_e100")]
#: T5 controls, all against the T7 mask + dynamic cell: C1/C2 replace the SFE
#: (``tools/control_sfe.py``), C3 is a DDAE with 47.2 M parameters
CONTROLS = [("C1", "LPS stats", "is27_c1ctx", "spe"),
            ("C2", "untrained SFE", "is27_c2rnd", "spe"),
            ("C3", r"wide MLP", "is27_wb_v7_w3072_e100", "ddae")]   # 47.2 M parameters (Section IV-D of the paper)
#: how the 2x2 cells are written in the single-column table
SHORT = {"mapping": "map.", "mask": "mask", "fixed": "fixed", "dynamic": "dyn."}
HELDOUT = "test_libri"
#: the gain by backbone (gain mask, dynamic mixing, 3 seeds each): the 2019 MLP as in
#: Table 1 (sigmoid, dropout 0, 200 epochs), then ReLU + residual + LayerNorm backbones
#: (dropout 0, 100 epochs). (label, DAE input context, seed runs, run to count parameters)
BACKBONES = [
    ("MLP", "11", RECIPES["improved"]["runs"], "v7_e200"),
    ("ResMLP", "11", ["is27_wb_res5do00_e100", "pap_res5_s2020", "pap_res5_s2021"],
     "is27_wb_res5do00_e100"),
    # experiment B: the same ResMLP on 31 flat frames, the second context-only step
    ("ResMLP", "31", ["pap_flat15_s2019", "pap_flat15_s2020", "pap_flat15_s2021"],
     "pap_flat15_s2019"),
    ("CNN", "11", ["pap_cnn5_s2019", "pap_cnn5_s2020", "pap_cnn5_s2021"], "pap_cnn5_s2019"),
    ("CNN", "31", ["p0_cnn15_e100", "p0_cnn15_e100_s2020", "p0_cnn15_e100_s2021"],
     "p0_cnn15_e100"),
    # v8_crnn_e100 (dropout 0.2, one seed) has the same layers as pap_crn_*
    ("CRN", "utt.", ["pap_crn_s2019", "pap_crn_s2020", "pap_crn_s2021"], "v8_crnn_e100"),
]
#: runs left out of every table because their training failed (run -> short reason)
EXCLUDED: Dict[str, str] = {
    # pap_cnn5_s2020 was here until 2026-10-30: its first DDAE diverged at epoch 7
    # (ddae_log_diverged.csv, scores in eval*_ddae_diverged/); retrained with the same seed and
    # settings, the new ddae_log.csv shows no divergence (largest
    # rise of the training loss between epochs 0.006, best epoch 99), so the run is reported
}
#: T1 (speaker-feature swap) and T4 (probe) of the seed-2019 SaDAE-MLP
#: since 2026-10-28 the swap and the probe of the test set are read from the kudio-3.9
#: copy; the held-out probe was run on v7_e200 itself (same checkpoints)
SWAP_RUN = "is27_wb_v7_e200"
PROBE_HELD_RUN = "v7_e200"
#: the same checkpoints re-scored with kudio 3.9 (runs/is27_wb_v7_e200/SOURCE.txt)
SWAP_COPY = "is27_wb_v7_e200"
#: in two groups: S~ of another noisy mixture, which lies within the
#: distribution S~ has in training, then clean or averaged features, which lie outside it
SWAP_LABELS = {
    "self": "own mixture (as trained)",
    "spk_other_utt": "same talker, other sentence, same noise & SNR",
    "other_same_gender": "other talker, same gender, same noise & SNR",
    "other_cross_gender": "other talker, other gender, same noise & SNR",
    "utt_other_mix": "same sentence, other noise & SNR",
    "spk_other_utt_noise": "same talker, other sentence, other noise",
    "clean": "clean recording of the same sentence",
    "enroll_clean": "clean recording of another sentence of the same talker (enrollment)",
    "train_mean": "mean over the training mixtures",
}
#: the first condition of the second group
SWAP_SECOND = "clean"
#: the 2019 paper's Table 1 (other noises: car, babble, street)
PAPER_2019 = {"Noisy": (2.0280, 0.7493, 1.1450), "DDAE": (2.1987, 0.7225, 0.7501),
              "SaDAE": (2.3715, 0.7815, 0.3228)}


def scores(run: str, split: str) -> pd.DataFrame:
    d = "eval" if split == "test" else f"eval_{split}"
    return pd.read_csv(RUNS / run / d / "scores.csv")


def system(run: str, name: str, split: str) -> pd.DataFrame:
    run = SPLIT_RUNS.get(run, {}).get(name, run)
    d = "eval" if split == "test" else f"eval_{split}"
    ckpt, csv = RUNS / run / f"{name}.pt", RUNS / run / d / "scores.csv"
    if ckpt.exists() and csv.exists() and ckpt.stat().st_mtime > csv.stat().st_mtime:
        # a network retrained after it was scored: the scores belong to the old one
        raise ValueError(f"{run}: {name}.pt is newer than {d}/scores.csv")
    df = scores(run, split)
    df = df[df.system == name].set_index("file").sort_index()
    if df.empty:
        raise ValueError(f"{run}: no {name} rows in {split}")
    return df


def seed_mean(runs: Sequence[str], name: str, split: str) -> pd.DataFrame:
    """Per-file metrics averaged over *runs* (the info columns of the first); each run's own
    values are kept as ``<metric>@<k>`` for the bootstrap over seeds."""
    frames = [system(r, name, split) for r in runs]
    idx = frames[0].index
    for f in frames[1:]:
        if not f.index.equals(idx):
            raise ValueError(f"{runs}: different files")
    out = frames[0][["speaker", "noise", "snr"]].copy()
    for m in METRICS:
        ok = all(m in f and f[m].notna().all() for f in frames)
        out[m] = np.mean([f[m].to_numpy() for f in frames], axis=0) if ok else np.nan
        if ok and len(frames) > 1:
            for k, f in enumerate(frames):
                out[f"{m}@{k}"] = f[m].to_numpy()
    return out


def per_seed(df: pd.DataFrame, m: str) -> np.ndarray:
    """``(seeds, files)`` values of *m*: one row per seed of a ``seed_mean`` frame, else one."""
    cols = sorted((c for c in df.columns if c.startswith(f"{m}@")), key=lambda c: int(c.split("@")[1]))
    return df[cols].to_numpy().T if cols else df[m].to_numpy()[None]


def fmt(x: float, m: str, sign: bool = False) -> str:
    if pd.isna(x):
        return "--"
    return f"{x:+.{DIGITS[m]}f}" if sign else f"{x:.{DIGITS[m]}f}"


def ci(r: Tuple[float, float, float], m: str) -> str:
    return f"{fmt(r[0], m, True)} [{fmt(r[1], m, True)}, {fmt(r[2], m, True)}]"


def gain(a: pd.DataFrame, b: pd.DataFrame, m: str) -> Tuple[float, float, float]:
    """``b - a`` per file, bootstrap over talkers and seeds: paired within a seed when both
    have the same number of seeds (SaDAE and DDAE of the same runs), else two independent
    groups."""
    if a[m].isna().any() or b[m].isna().any():
        return (np.nan,) * 3
    pa, pb = per_seed(a, m), per_seed(b, m)
    terms = pb - pa if pa.shape == pb.shape else [(1, pb), (-1, pa)]
    return seed_talker_diff(terms, a["speaker"])


def gain_talker(a: pd.DataFrame, b: pd.DataFrame, m: str) -> Tuple[float, float, float]:
    """``b - a`` of the seed means, talker bootstrap only (seed variance left out, for comparison)."""
    if a[m].isna().any() or b[m].isna().any():
        return (np.nan,) * 3
    return paired_diff(b[m] - a[m], a["speaker"])


def contrast(parts: Sequence[Tuple[float, pd.DataFrame, pd.DataFrame]], m: str
             ) -> Tuple[float, float, float]:
    """``sum coef * gain(dd, sa)`` over independently trained groups, e.g. the gain of one
    backbone minus that of another, ``[(1, dd_b, sa_b), (-1, dd_a, sa_a)]``."""
    idx = parts[0][1].index
    if any(not dd.index.equals(idx) or not sa.index.equals(idx) for _, dd, sa in parts):
        raise ValueError("the groups were scored on different files")
    return seed_talker_diff([(c, per_seed(sa, m) - per_seed(dd, m)) for c, dd, sa in parts],
                            parts[0][1]["speaker"])


def wins(a: pd.DataFrame, b: pd.DataFrame, m: str) -> int:
    return int(((b[m] - a[m]).groupby(a["speaker"]).mean() > 0).sum())


# ----------------------------------------------------------------------------- tables

def table_main(split: str) -> Tuple[List[str], List[str]]:
    """Table 1: Noisy, oracle bounds, and both recipes (3 seeds)."""
    md = [f"### Table 1 ({split}): SaDAE-MLP, 3 seeds per recipe\n",
          "| system | " + " | ".join(HEAD[m] for m in METRICS) + " | runs |",
          "|---|" + "---|" * (len(METRICS) + 1)]
    tex = []
    noisy = system(ORACLE, "noisy", split)
    rows = [("Noisy", noisy, ORACLE)]
    for kind, label in (("oracle_mask", "Oracle gain $\\le$ 0 dB"), ("oracle_lps", "Oracle LPS")):
        rows.append((label, system(ORACLE, kind, split), ORACLE))
    for key, r in RECIPES.items():
        dd, sa = seed_mean(r["runs"], "ddae", split), seed_mean(r["runs"], "spe", split)
        rows += [(f"Backbone, {key}", dd, ", ".join(r["runs"])), (f"SaDAE, {key}", sa, ", ".join(r["runs"])),
                 (f"gain, {key}", (dd, sa), ", ".join(r["runs"]))]
    for label, df, src in rows:
        if isinstance(df, tuple):
            cells = [ci(gain(df[0], df[1], m), m) for m in METRICS]
            w = wins(df[0], df[1], "pesq")
            md.append(f"| {label} (PESQ-NB: {w}/{df[0]['speaker'].nunique()} talkers) | " + " | ".join(cells) + f" | {src} |")
            tex.append(f"\\quad $\\Delta$ & " + " & ".join(
                fmt(gain(df[0], df[1], m)[0], m, True) for m in METRICS) + " \\\\")
        else:
            cells = [fmt(df[m].mean(), m) for m in METRICS]
            md.append(f"| {label} | " + " | ".join(cells) + f" | {src} |")
            if label.startswith("Backbone, "):          # a recipe's group header
                name = RECIPES[label.split(", ")[1]]["label"]
                tex.append(rf"\multicolumn{{{len(METRICS) + 1}}}{{l}}{{\textit{{{name}}}}} \\")
            tex.append(f"{label.split(',')[0]} & " + " & ".join(cells) + " \\\\")
    md += ["", "2019 paper, Table 1 (other noises, PESQ-NB / STOI / SDI): " + "; ".join(
        f"{k} {v[0]:.4f} / {v[1]:.4f} / {v[2]:.4f}" for k, v in PAPER_2019.items()), ""]
    return md, tex


def table_t7() -> Tuple[List[str], List[str]]:
    md = ["### Table 2: output x mixing (SaDAE-MLP, 100 epochs, seed 2019)\n",
          "| output | mixing | test SaDAE | test backbone | test gain NB | test gain WB | test talkers | "
          "test_seen gain NB | run |", "|---|---|---|---|---|---|---|---|---|"]
    tex = []
    for out, mix, run in T7:
        d, s = system(run, "ddae", "test"), system(run, "spe", "test")
        ds, ss = system(run, "ddae", "test_seen"), system(run, "spe", "test_seen")
        g, gw, gs = gain(d, s, "pesq"), gain(d, s, "pesq_wb"), gain(ds, ss, "pesq")
        md.append(f"| {out} | {mix} | {s.pesq.mean():.3f} | {d.pesq.mean():.3f} | {ci(g, 'pesq')} | "
                  f"{ci(gw, 'pesq_wb')} | {wins(d, s, 'pesq')}/24 | {ci(gs, 'pesq')} | {run} |")
        tex.append(f"{out} & {mix} & {d.pesq.mean():.3f} & {s.pesq.mean():.3f} & "
                   f"{g[0]:+.3f} & {gs[0]:+.3f} \\\\")
    md.append("")
    held = {(o, m): (_try(system, r, "ddae", HELDOUT), _try(system, r, "spe", HELDOUT)) for o, m, r in T7}
    if all(d is not None and s is not None for d, s in held.values()):
        md += [f"Held-out ({HELDOUT}): " + "; ".join(
            f"{o}/{m} backbone {d.pesq.mean():.3f}, SaDAE {s.pesq.mean():.3f}, gain {ci(gain(d, s, 'pesq'), 'pesq')} "
            f"({wins(d, s, 'pesq')}/{d['speaker'].nunique()} talkers)" for (o, m), (d, s) in held.items()), ""]
    # main effects on the gain, per file
    for split in ("test", HELDOUT):
        try:
            G = {(o, m): system(r, "spe", split).pesq - system(r, "ddae", split).pesq for o, m, r in T7}
        except (FileNotFoundError, ValueError):
            continue
        t = system(T7[0][2], "spe", split)["speaker"]
        md += [f"Effects on the {split} gain (per file, talker bootstrap): "
               f"mask - mapping {ci(paired_diff(G[('mask', 'fixed')] - G[('mapping', 'fixed')], t), 'pesq')} "
               f"(fixed), {ci(paired_diff(G[('mask', 'dynamic')] - G[('mapping', 'dynamic')], t), 'pesq')} "
               f"(dynamic); dynamic - fixed "
               f"{ci(paired_diff(G[('mapping', 'dynamic')] - G[('mapping', 'fixed')], t), 'pesq')} (mapping), "
               f"{ci(paired_diff(G[('mask', 'dynamic')] - G[('mask', 'fixed')], t), 'pesq')} (mask).", ""]
    return md, tex


def table_swap() -> Tuple[List[str], List[str]]:
    df = pd.read_csv(RUNS / SWAP_RUN / "eval_swap" / "scores.csv")
    piv = {c: g.set_index("file").sort_index() for c, g in df.groupby("condition")}
    dd = piv["ddae"]
    own = piv["self"].pesq - dd.pesq
    md = [f"### Fig. 2: speaker-feature swap ({SWAP_RUN}, test, PESQ-NB)\n",
          "| source of S~ | gain over backbone | kept share r |", "|---|---|---|"]
    tex = []
    for c, label in SWAP_LABELS.items():
        if c == SWAP_SECOND:
            md.append("| *clean or averaged features (outside the training distribution of S~)* | | |")
        g = paired_diff(piv[c].pesq - dd.pesq, dd["speaker"])
        r = retention(piv[c].pesq - dd.pesq, own, dd["speaker"])
        md.append(f"| {label} | {ci(g, 'pesq')} | {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}] |")
        tex.append(f"{label} & {g[0]:+.3f} & {r[0]:+.2f} \\\\")
    return md + [""], tex


#: the swap on stronger backbones (seed 2019 of each), to see whether the MLP's pattern holds:
#: T1 on CNN-31, and D on CRN
SWAP_BACKBONES = [("MLP", SWAP_RUN), ("CNN-31", "p0_cnn15_e100"), ("CRN", "pap_crn_s2019")]
#: backbones whose swapped seed has a DDAE well below that of its other seeds, so the gain over
#: DDAE and r overstate that backbone; the differences to the own S~ (same SaDAE) do not depend
#: on the DDAE, which is why CNN-31 is reported as condition - own
SWAP_LOW_DDAE = {"CNN-31": "its seed-2019 backbone (2.900) is about 0.03 below the other two seeds "
                           "(2.933, 2.927; a transient divergence at epoch 9)"}


def swap_backbones() -> List[str]:
    """The swap of each backbone's seed-2019 SaDAE by source of S~: PESQ-NB minus the DDAE of the
    same run, and minus the same SaDAE with its own S~ (independent of the DDAE)."""
    piv = {}
    for name, run in SWAP_BACKBONES:
        df = _try(pd.read_csv, RUNS / run / "eval_swap" / "scores.csv")
        if df is not None:
            piv[name] = {c: g.set_index("file").sort_index() for c, g in df.groupby("condition")}
    md = ["### Swap by backbone (test, PESQ-NB, seed 2019; T1 and D)\n",
          "For each backbone: SaDAE with S~ from another recording minus the backbone scored in the "
          "same run (- backbone), and minus the same SaDAE with its own S~ (- own; does not depend on "
          "the backbone); 95% talker-bootstrap CIs. r (the kept share of the own-mixture gain) only for "
          "backbones whose own-mixture gain is detectable and whose backbone is typical. Runs: "
          + ", ".join(f"{n} `{r}`" for n, r in SWAP_BACKBONES) + ". "
          + " ".join(f"{n}: {why}, so its - backbone column and the own-mixture gain are larger than "
                     f"for a typical seed; use its - own column." for n, why in SWAP_LOW_DDAE.items())
          + "\n",
          "| source of S~ | " + " | ".join(f"{n} - backbone | {n} - own" for n in piv) + " |",
          "|---|" + "---|" * (2 * len(piv))]
    for c, label in SWAP_LABELS.items():
        if c == SWAP_SECOND:
            md.append("| *clean or averaged features* |" + " |" * (2 * len(piv)))
        cells = []
        for name, p in piv.items():
            if c not in p:
                cells += ["--", "--"]
                continue
            dd = p["ddae"]
            own = p["self"].pesq - dd.pesq
            cell = ci(paired_diff(p[c].pesq - dd.pesq, dd["speaker"]), "pesq")
            if (c != "self" and name not in SWAP_LOW_DDAE
                    and paired_diff(own, dd["speaker"])[1] > 0):
                r = retention(p[c].pesq - dd.pesq, own, dd["speaker"])
                cell += f"; r {r[0]:+.2f} [{r[1]:+.2f}, {r[2]:+.2f}]"
            vs_own = "0 (reference)" if c == "self" else ci(
                paired_diff(p[c].pesq - p["self"].pesq, dd["speaker"]), "pesq")
            cells += [cell, vs_own]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    # the own-mixture condition against `evaluate` of the same checkpoints
    chk = []
    for name, run in SWAP_BACKBONES:
        if name in piv:
            d, s = _try(system, run, "ddae", "test"), _try(system, run, "spe", "test")
            if d is not None and s is not None:
                chk.append(f"{name} evaluate {s.pesq.mean() - d.pesq.mean():+.4f} vs swap "
                           f"{(piv[name]['self'].pesq - piv[name]['ddae'].pesq).mean():+.4f}")
    return md + ["", "Own mixture against `evaluate` (same checkpoints): " + "; ".join(chk) + ".", ""]


#: experiment A: the baseline recipe with the per-frame S~ (SaDAE only, the same SFE);
#: each seed is paired with the baseline recipe's DDAE and SaDAE of the same seed
FRAME_RUNS = ["pap_v5frame_s2019", "pap_v5frame_s2020", "pap_v5frame_s2021"]


def table_frame() -> List[str]:
    """A: per-frame against utterance-pooled S~ (baseline recipe, 3 seeds)."""
    base = RECIPES["baseline"]["runs"]
    md = ["### A: per-frame S~ (baseline recipe, 3 seeds)\n",
          f"SaDAE with the SFE's per-frame output instead of the utterance mean (`{'`, `'.join(FRAME_RUNS)}`), "
          f"against the baseline recipe's backbone and SaDAE of the same seed (`{'`, `'.join(base)}`); "
          "talkers x seeds bootstrap, paired within a seed.\n",
          "| split | metric | backbone | SaDAE, utterance S~ | SaDAE, per-frame S~ | per-frame - backbone | "
          "utterance - backbone | utterance - per-frame | per-frame talkers above backbone | per seed (per-frame - backbone) |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for sp in SPLITS:
        dd, sa, fr = (seed_mean(base, "ddae", sp), seed_mean(base, "spe", sp), seed_mean(FRAME_RUNS, "spe", sp))
        for m in ("pesq", "pesq_wb", "stoi", "si_sdr"):
            per = [system(f, "spe", sp)[m].mean() - system(b, "ddae", sp)[m].mean() for f, b in zip(FRAME_RUNS, base)]
            md.append(f"| {SPLIT_NAME[sp]} | {HEAD[m]} | {fmt(dd[m].mean(), m)} | {fmt(sa[m].mean(), m)} | "
                      f"{fmt(fr[m].mean(), m)} | {ci(gain(dd, fr, m), m)} | {ci(gain(dd, sa, m), m)} | "
                      f"{ci(gain(fr, sa, m), m)} | {wins(dd, fr, m)}/{dd['speaker'].nunique()} | "
                      + " / ".join(fmt(x, m, True) for x in per) + " |")
    dd, fr = seed_mean(base, "ddae", "test"), seed_mean(FRAME_RUNS, "spe", "test")
    md += ["", "Per-frame - backbone by SNR (test, PESQ-NB): " + "; ".join(
        f"{s:g} dB {ci(gain(dd[dd.snr == s], fr[fr.snr == s], 'pesq'), 'pesq')}" for s in (-5, 0, 5, 10)), ""]
    return md


def table_controls() -> List[str]:
    """C1 / C2: SaDAE-MLP with a speaker feature from another extractor, against the SaDAE and
    the DDAE of the same 2x2 cell (mask + dynamic, 100 epochs, seed 2019)."""
    ref = T7[-1][2]
    ctl = [(tag, label, run) for tag, label, run, kind in CONTROLS if kind == "spe"]
    md = ["### C1 / C2, seed 2019 only (SaDAE-MLP, mask + dynamic, 100 epochs)\n",
          f"Reference: `{ref}` (its SaDAE and backbone). " + "; ".join(f"{t} = {l} (`{r}`)" for t, l, r in ctl)
          + ". One training run each: the talker-bootstrap CIs leave out the variance between "
          "training runs. For scale, the SD over the three seeds of the improved recipe (200 "
          "epochs) is listed for the SaDAE mean, the backbone mean and the gain.\n",
          "| split | metric | SaDAE - backbone | " + " | ".join(f"{t} - backbone" for t, _, _ in ctl) + " | "
          + " | ".join(f"SaDAE - {t}" for t, _, _ in ctl) + " | C1 - C2 | seed SD: SaDAE / backbone / gain |",
          "|---|---|---|" + "---|" * (2 * len(ctl) + 2)]
    imp = RECIPES["improved"]["runs"]
    for sp in SPLITS:
        dd, sa = system(ref, "ddae", sp), system(ref, "spe", sp)
        cs = {t: system(r, "spe", sp) for t, _, r in ctl}
        for f in cs.values():
            if not f.index.equals(dd.index):
                raise ValueError(f"controls: different files on {sp}")
        t = dd["speaker"]
        for m in ("pesq", "pesq_wb", "stoi"):
            pd_ = lambda a, b: ci(paired_diff(b[m] - a[m], t), m)
            sds = [np.std([system(r, k, sp)[m].mean() for r in imp], ddof=1) for k in ("spe", "ddae")]
            sds.append(np.std([system(r, "spe", sp)[m].mean() - system(r, "ddae", sp)[m].mean() for r in imp], ddof=1))
            md.append(f"| {SPLIT_NAME[sp]} | {HEAD[m]} | {pd_(dd, sa)} | "
                      + " | ".join(pd_(dd, f) for f in cs.values()) + " | "
                      + " | ".join(pd_(f, sa) for f in cs.values()) + f" | {pd_(cs['C2'], cs['C1'])} | "
                      + " / ".join(f"{x:.3f}" for x in sds) + " |")
    # by noise environment and by SNR (PESQ-NB means; SaDAE - C1 with CI)
    for sp in ("test", HELDOUT):
        dd, sa = system(ref, "ddae", sp), system(ref, "spe", sp)
        cs = {t: system(r, "spe", sp) for t, _, r in ctl}
        md += ["", f"By noise ({SPLIT_NAME[sp]}, PESQ-NB gain over backbone; SaDAE - C1 with CI):", "",
               "| noise | SaDAE | " + " | ".join(cs) + " | SaDAE - C1 |", "|---|---|" + "---|" * (len(cs) + 1)]
        for e in sorted(dd.noise.unique()):
            sel = dd.noise == e
            md.append(f"| {e} | {(sa.pesq - dd.pesq)[sel].mean():+.3f} | "
                      + " | ".join(f"{(f.pesq - dd.pesq)[sel].mean():+.3f}" for f in cs.values())
                      + f" | {ci(paired_diff((sa.pesq - cs['C1'].pesq)[sel], dd['speaker'][sel]), 'pesq')} |")
        if sp == "test":
            md += ["", "By SNR (test, PESQ-NB gain over backbone): " + "; ".join(
                f"{s:g} dB SaDAE {(sa.pesq - dd.pesq)[dd.snr == s].mean():+.3f}, "
                + ", ".join(f"{k} {(f.pesq - dd.pesq)[dd.snr == s].mean():+.3f}" for k, f in cs.items())
                for s in (-5, 0, 5, 10))]
    return md + [""]


#: the controls with three seeds: seed k of C1, C2 and of the
#: SaDAE of the mask + dynamic cell (100 epochs) is paired with seed k of that cell's DDAE; the
#: extractors are fixed, only the DAE seed changes
CTRL_REF = ["is27_wb_v7_e100", "pap_v7e100_s2020", "pap_v7e100_s2021"]
CTRL_RUNS = {"C1": ["is27_c1ctx", "pap_c1ctx_s2020", "pap_c1ctx_s2021"],
             "C2": ["is27_c2rnd", "pap_c2rnd_s2020", "pap_c2rnd_s2021"]}


def controls3(sp: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, pd.DataFrame]]:
    """(DDAE, SaDAE, {C1, C2}) of the mask + dynamic cell, 3 seeds, on *sp*."""
    return (seed_mean(CTRL_REF, "ddae", sp), seed_mean(CTRL_REF, "spe", sp),
            {t: seed_mean(r, "spe", sp) for t, r in CTRL_RUNS.items()})


def table_controls3() -> List[str]:
    """C1 / C2 with three seeds: the comparisons registered on 2026-10-30."""
    md = ["### C1 / C2, 3 seeds (SaDAE-MLP, mask + dynamic, 100 epochs)\n",
          f"Reference `{'`, `'.join(CTRL_REF)}`; C1 `{'`, `'.join(CTRL_RUNS['C1'])}`; C2 "
          f"`{'`, `'.join(CTRL_RUNS['C2'])}`. Talkers x seeds bootstrap, paired within a seed. "
          "Reading rule (set with the comparisons): SaDAE - C is called a difference only when its "
          "95% CI excludes 0; the shares (C - backbone) / (SaDAE - backbone) are descriptive.\n",
          "| split | metric | SaDAE - backbone | C1 - backbone | C2 - backbone | share C1 / C2 | SaDAE - C1 | "
          "SaDAE - C2 | C1 - C2 | per seed SaDAE - C1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sp in SPLITS:
        dd, sa, cs = controls3(sp)
        for m in ("pesq", "pesq_wb", "stoi"):
            g = gain(dd, sa, m)
            g1, g2 = gain(dd, cs["C1"], m), gain(dd, cs["C2"], m)
            per = [system(s, "spe", sp)[m].mean() - system(c, "spe", sp)[m].mean()
                   for s, c in zip(CTRL_REF, CTRL_RUNS["C1"])]
            md.append(f"| {SPLIT_NAME[sp]} | {HEAD[m]} | {ci(g, m)} | {ci(g1, m)} | {ci(g2, m)} | "
                      f"{g1[0] / g[0]:.0%} / {g2[0] / g[0]:.0%} | {ci(gain(cs['C1'], sa, m), m)} | "
                      f"{ci(gain(cs['C2'], sa, m), m)} | {ci(gain(cs['C2'], cs['C1'], m), m)} | "
                      + " / ".join(fmt(x, m, True) for x in per) + " |")
    for sp in ("test", HELDOUT):
        dd, sa, cs = controls3(sp)
        md += ["", f"By noise ({SPLIT_NAME[sp]}, PESQ-NB, 3 seeds):", "",
               "| noise | SaDAE - backbone | C1 - backbone | C2 - backbone | SaDAE - C1 | SaDAE - C2 |",
               "|---|---|---|---|---|---|"]
        for e in sorted(dd.noise.unique()):
            s = lambda f: f[f.noise == e]
            md.append(f"| {e} | {ci(gain(s(dd), s(sa), 'pesq'), 'pesq')} | {ci(gain(s(dd), s(cs['C1']), 'pesq'), 'pesq')} | "
                      f"{ci(gain(s(dd), s(cs['C2']), 'pesq'), 'pesq')} | {ci(gain(s(cs['C1']), s(sa), 'pesq'), 'pesq')} | "
                      f"{ci(gain(s(cs['C2']), s(sa), 'pesq'), 'pesq')} |")
    p = _try(pd.read_csv, RUNS / "is27_c2rnd" / "probe" / "probes_test.csv")
    if p is not None:
        p = p[p.subset == "all"].set_index(["feature", "target"])
        md += ["", "Linear probes (test) of C2's pooled feature (`runs/is27_c2rnd/probe`): " + "; ".join(
            f"{t} {p.loc[('S~ noisy', t), 'acc']:.3f} [{p.loc[('S~ noisy', t), 'lo']:.3f}, {p.loc[('S~ noisy', t), 'hi']:.3f}]"
            for t in ("speaker", "gender", "noise", "snr"))]
    return md + [""]


#: experiment E: the settings of the 2019 paper on this paper's data (seed 2019)
E_RUN = "pap_e2019_s2019"


def table_e() -> List[str]:
    md = [f"### E: the 2019 settings on this paper's data (`{E_RUN}`, seed 2019, talker bootstrap)\n",
          "| split | metric | backbone | SaDAE | SaDAE - backbone | talkers above backbone |", "|---|---|---|---|---|---|"]
    for sp in SPLITS:
        d, s = system(E_RUN, "ddae", sp), system(E_RUN, "spe", sp)
        for m in ("pesq", "pesq_wb", "stoi", "si_sdr"):
            md.append(f"| {SPLIT_NAME[sp]} | {HEAD[m]} | {fmt(d[m].mean(), m)} | {fmt(s[m].mean(), m)} | "
                      f"{ci(gain(d, s, m), m)} | {wins(d, s, m)}/{d['speaker'].nunique()} |")
    d, s = system(E_RUN, "ddae", "test"), system(E_RUN, "spe", "test")
    md += ["", "By SNR (test, PESQ-NB): " + "; ".join(
        f"{x:g} dB {ci(gain(d[d.snr == x], s[s.snr == x], 'pesq'), 'pesq')}" for x in (-5, 0, 5, 10)), ""]
    return md


#: short tick labels of the swap figure, in SWAP_LABELS order
SWAP_TICKS = ["own mixture", "same talker, other sent.", "other talker, same gender",
              "other talker, other gender", "same sent., other noise+SNR",
              "same talker, other noise", "clean, same sentence", "clean, same talker",
              "training mean"]


def fig_swap() -> str:
    """pgfplots horizontal bars: PESQ-NB of SaDAE minus DDAE by source of S~, 95% CI; the
    clean or averaged features below a dashed line."""
    df = pd.read_csv(RUNS / SWAP_RUN / "eval_swap" / "scores.csv")
    piv = {c: g.set_index("file").sort_index() for c, g in df.groupby("condition")}
    dd = piv["ddae"]
    coords, ys = [], []
    for k, c in enumerate(SWAP_LABELS):
        y = k + (0.5 if k >= list(SWAP_LABELS).index(SWAP_SECOND) else 0)   # gap between groups
        m, lo, hi = paired_diff(piv[c].pesq - dd.pesq, dd["speaker"])
        coords.append(f"({m:.4f},{y:g}) += ({hi - m:.4f},0) -= ({m - lo:.4f},0)")
        ys.append(f"{y:g}")
    cut = list(SWAP_LABELS).index(SWAP_SECOND) - 0.25
    ticks = ",".join("{" + t + "}" for t in SWAP_TICKS)
    return "\n".join([
        f"% generated by tools/spl_tables.py from runs/{SWAP_RUN}/eval_swap/scores.csv",
        r"\begin{tikzpicture}",
        r"\begin{axis}[xbar, y dir=reverse, scale only axis, width=0.5\columnwidth,",
        r"  height=3.2cm, bar width=3.6pt,",
        r"  ytick={" + ",".join(ys) + r"}, yticklabels={" + ticks + r"}, yticklabel style={font=\scriptsize},",
        r"  xlabel={PESQ-NB, SaDAE $-$ backbone}, xlabel style={font=\footnotesize},",
        r"  xticklabel style={font=\scriptsize, /pgf/number format/fixed},",
        r"  xmajorgrids, enlarge y limits=0.06, xmin=-0.36, xmax=0.1,",
        r"  extra x ticks={0}, extra x tick style={grid=major, major grid style={black}}]",
        r"\addplot+[draw=black, fill=gray!50, mark=none, error bars/.cd, x dir=both, x explicit,",
        r"  error bar style={black, line width=0.5pt}, error mark options={black, rotate=90}]",
        "  coordinates {" + " ".join(coords) + "};",
        rf"\draw[dashed] (axis cs:-0.36,{cut:g}) -- (axis cs:0.1,{cut:g});",
        r"\end{axis}",
        r"\end{tikzpicture}", ""])


def table_probe() -> Tuple[List[str], List[str]]:
    p = pd.read_csv(RUNS / SWAP_RUN / "probe" / "probes_test.csv")
    p = p[p.subset == "all"]
    md = [f"### Table 4: linear probes of S~ ({SWAP_RUN}/probe, test)\n",
          "| target | chance | S~ (noisy) | LPS mean+std (noisy) | S~ (clean) |", "|---|---|---|---|---|"]
    tex = []
    for target in ("speaker", "gender", "noise", "snr"):
        q = p[p.target == target].set_index("feature")
        cell = lambda f: (f"{q.loc[f, 'acc']:.3f} [{q.loc[f, 'lo']:.3f}, {q.loc[f, 'hi']:.3f}]"
                          if f in q.index else "--")
        md.append(f"| {target} | {q['chance'].iloc[0]:.3f} | {cell('S~ noisy')} | "
                  f"{cell('LPS mean+std')} | {cell('S~ clean')} |")
        tex.append(f"{target} & {q['chance'].iloc[0]:.2f} & {q.loc['S~ noisy', 'acc']:.3f} & "
                   f"{q.loc['LPS mean+std', 'acc']:.3f} \\\\")
    return md + [""], tex


def by_snr(split: str = "test") -> List[str]:
    """Gain by SNR for both recipes (figure data)."""
    md = [f"### Gain by SNR ({split}, PESQ-NB, 3 seeds)\n", "| recipe | " +
          " | ".join(f"{s:g} dB" for s in (-5, 0, 5, 10)) + " |", "|---|---|---|---|---|"]
    for key, r in RECIPES.items():
        dd, sa = seed_mean(r["runs"], "ddae", split), seed_mean(r["runs"], "spe", split)
        cells = []
        for s in (-5, 0, 5, 10):
            sel = dd.snr == s
            cells.append(ci(gain(dd[sel], sa[sel], "pesq"), "pesq"))
        md.append(f"| {key} | " + " | ".join(cells) + " |")
    return md + [""]


_PARAMS: Dict[Tuple[str, str], float] = {}


def params(run: str, kind: str) -> float:
    """Trainable parameters (millions) of ``runs/<run>/<kind>.pt``, rebuilt on the CPU."""
    if (run, kind) not in _PARAMS:
        import torch
        from sadae.train import load_model
        model, _ = load_model(RUNS / run / f"{kind}.pt", torch.device("cpu"))
        _PARAMS[run, kind] = sum(p.numel() for p in model.parameters()) / 1e6
        del model
    return _PARAMS[run, kind]


def seed_of(run: str) -> str:
    """The training seed in a run name (``..._s2020``); runs without a suffix use 2019."""
    import re
    m = re.search(r"_s(20\d\d)$", run)
    return m.group(1) if m else "2019"


def scored_seeds(runs: Sequence[str]) -> List[str]:
    """The seeds of a backbone to report: all of them once each has SaDAE and DDAE scores on
    the test set, else those that have (a row in progress), else all (shown as not run yet).
    Runs in EXCLUDED are never reported."""
    runs = [r for r in runs if r not in EXCLUDED]
    have = [r for r in runs
            if _try(system, r, "spe", "test") is not None and _try(system, r, "ddae", "test") is not None]
    return list(runs) if len(have) in (0, len(runs)) else have


def partial_note(label: str, all_runs: Sequence[str], runs: Sequence[str], short: bool = False) -> str:
    """Why a row reports fewer seeds than it has runs, or '' when it reports all of them;
    *short*: the table-note form, e.g. 'CRN: seeds 2019, 2020 (2021 still training)'."""
    if len(runs) == len(all_runs):
        return ""
    excl = [r for r in all_runs if r in EXCLUDED]
    pending = len(all_runs) - len(runs) - len(excl)
    if short:
        why = [f"{seed_of(r)} left out, {EXCLUDED[r].replace('its backbone', 'backbone')}" for r in excl]
        rest = [seed_of(r) for r in all_runs if r not in runs and r not in excl]
        if rest:
            why.append(f"{', '.join(rest)} still training")
        return f"{label}: seeds {', '.join(seed_of(r) for r in runs)} ({'; '.join(why)})"
    note = f"{label}: seed{'s' if len(runs) > 1 else ''} {', '.join(seed_of(r) for r in runs)} only"
    for r in excl:
        note += f"; seed {seed_of(r)} left out, {EXCLUDED[r]}"
    if pending:
        note += (f"; the other {'two seeds are' if pending == 2 else 'seed is'} still training")
    return note


def table_backbone() -> Tuple[List[str], List[str]]:
    """The gain by backbone, 3 seeds each; a row whose seeds are not all scored yet uses the
    seeds that are, and says so."""
    md = ["### Table 3: gain by backbone (gain mask, dynamic mixing, 3 seeds, PESQ-NB)\n",
          "| backbone | context | params SaDAE / backbone (M) | backbone test | SaDAE test | gain test "
          "| talkers | gain WB test | gain test_seen | gain held-out | per-seed test gains | runs |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for label, ctx, all_runs, count in BACKBONES:
        runs = scored_seeds(all_runs)
        if len(runs) < len(all_runs):
            label += f" ({partial_note('', all_runs, runs).lstrip(': ')})"
        try:
            dd, sa = seed_mean(runs, "ddae", "test"), seed_mean(runs, "spe", "test")
            ds, ss = seed_mean(runs, "ddae", "test_seen"), seed_mean(runs, "spe", "test_seen")
        except (FileNotFoundError, ValueError) as e:
            md.append(f"| {label} | {ctx} | | not available yet ({type(e).__name__}) | | | | | | | "
                      f"{', '.join(runs)} |")
            continue
        per = [system(r, "spe", "test").pesq.mean() - system(r, "ddae", "test").pesq.mean()
               for r in runs]
        sd = f" (SD {np.std(per, ddof=1):.3f})" if len(per) > 1 else ""
        dh, sh = _try(seed_mean, runs, "ddae", HELDOUT), _try(seed_mean, runs, "spe", HELDOUT)
        held = "not run yet" if dh is None or sh is None else ci(gain(dh, sh, "pesq"), "pesq")
        md.append(f"| {label} | {ctx} | {params(count, 'spe'):.2f} / {params(count, 'ddae'):.2f} | "
                  f"{dd.pesq.mean():.3f} | {sa.pesq.mean():.3f} | {ci(gain(dd, sa, 'pesq'), 'pesq')} | "
                  f"{wins(dd, sa, 'pesq')}/24 | {ci(gain(dd, sa, 'pesq_wb'), 'pesq_wb')} | "
                  f"{ci(gain(ds, ss, 'pesq'), 'pesq')} | {held} | "
                  f"{' / '.join(f'{g:+.3f}' for g in per)}{sd} | {', '.join(runs)} |")
    md += ["", "Context: DAE input frames (CRN: a BLSTM over the whole utterance). Parameters: "
           "the denoising network only; the SFE adds 5.47 M. Per-seed gains: SaDAE - backbone of "
           "each seed's run on test (SD over seeds).", ""]
    return md, []


# ----------------------------------------------------------------------------- further analyses
# CPU re-analyses of the existing scores: the seed variance, adjacent backbones, the noise
# environments, and the mask's effect on each system. They check whether a result rests on
# the seeds, on a single step between backbones, or on a single noise.

SPLITS = ("test", "test_seen", HELDOUT)
SPLIT_NAME = {"test": "test", "test_seen": "test_seen", HELDOUT: "held-out"}
SPLIT_TEX = {"test": "Test", "test_seen": "Seen", HELDOUT: "Held-out"}


def bb_name(label: str, ctx: str) -> str:
    """'CNN-11', 'CNN-31', 'ResMLP-31'; the 11-frame ResMLP and the MLP and CRN keep their name."""
    return f"{label}-{ctx}" if label == "CNN" or (label == "ResMLP" and ctx != "11") else label


def backbone_systems(split: str, with_mlp: bool = True
                     ) -> Dict[str, Tuple[List[str], pd.DataFrame, pd.DataFrame]]:
    """{backbone: (runs, DDAE, SaDAE)} for the backbones with scores on *split* (seeds as in
    Table 3: all once every seed is scored on test, else those that are)."""
    out = {}
    for label, ctx, all_runs, _ in BACKBONES:
        runs = scored_seeds(all_runs)
        if not with_mlp and runs == RECIPES["improved"]["runs"]:
            continue                    # the MLP row is the improved recipe of Table 1
        dd, sa = _try(seed_mean, runs, "ddae", split), _try(seed_mean, runs, "spe", split)
        if dd is not None and sa is not None:
            out[bb_name(label, ctx)] = (runs, dd, sa)
    return out


def all_systems(split: str) -> Dict[str, Tuple[pd.DataFrame, pd.DataFrame]]:
    """Every SaDAE / DDAE pair of the paper with scores on *split*: both recipes, the four
    2x2 cells, the backbones. {name: (DDAE, SaDAE)}."""
    out = {}
    for key, r in RECIPES.items():
        dd, sa = _try(seed_mean, r["runs"], "ddae", split), _try(seed_mean, r["runs"], "spe", split)
        if dd is not None and sa is not None:
            out[f"MLP, {key} recipe (3 seeds)"] = (dd, sa)
    # the improved recipe at dropout 0.2, as first run, to check that its held-out benefit
    # does not rest on the kitchen alone
    dd, sa = _try(seed_mean, IMPROVED_DO20, "ddae", split), _try(seed_mean, IMPROVED_DO20, "spe", split)
    if dd is not None and sa is not None:
        out["MLP, improved recipe, dropout 0.2 (3 seeds)"] = (dd, sa)
    for o, mix, run in T7:
        dd, sa = _try(system, run, "ddae", split), _try(system, run, "spe", split)
        if dd is not None and sa is not None:
            out[f"MLP 2x2 {SHORT[o]}/{SHORT[mix]} (100 ep., dropout 0.2, 1 seed)"] = (dd, sa)
    for name, (runs, dd, sa) in backbone_systems(split, with_mlp=False).items():
        out[f"{name} ({len(runs)} seed{'s' if len(runs) > 1 else ''})"] = (dd, sa)
    return out


def indep(a: pd.DataFrame, b: pd.DataFrame, m: str) -> Tuple[float, float, float]:
    """``b - a`` for two independently trained systems (seeds drawn separately)."""
    return seed_talker_diff([(1, per_seed(b, m)), (-1, per_seed(a, m))], a["speaker"])


def zero_in(r) -> bool:
    return r[1] <= 0 <= r[2]


def ci_comparison() -> List[str]:
    """Every multi-seed gain of the paper, talker-only CI against talkers x seeds."""
    md = ["### Intervals with and without the seed variance\n",
          "Talker-only: seed-mean per-file gains, talkers resampled. "
          "Talkers x seeds: each resample also draws the seeds with replacement, SaDAE and backbone "
          "paired within a seed (`sadae.stats.seed_talker_diff`). Rows with one seed are "
          "unchanged and not listed. `0 in CI` flips are marked **changed**.\n",
          "| system | split | metric | gain | talker-only CI | talkers x seeds CI | width ratio "
          "| 0 in CI |", "|---|---|---|---|---|---|---|---|"]
    rows = []
    cols = {"test": ("pesq", "pesq_wb", "stoi", "estoi", "si_sdr"),
            "test_seen": ("pesq", "pesq_wb"), HELDOUT: ("pesq", "pesq_wb")}
    for key, r in RECIPES.items():
        for sp in SPLITS:
            dd, sa = _try(seed_mean, r["runs"], "ddae", sp), _try(seed_mean, r["runs"], "spe", sp)
            if dd is None or sa is None:
                continue
            for m in cols[sp]:
                rows.append((f"MLP, {key} recipe", SPLIT_NAME[sp], HEAD[m], m, dd, sa))
            if sp != HELDOUT:
                for s in (-5, 0, 5, 10):
                    sel = dd.snr == s
                    rows.append((f"MLP, {key} recipe, {s:g} dB", SPLIT_NAME[sp], "PESQ-NB", "pesq",
                                 dd[sel], sa[sel]))
    for sp in SPLITS:
        for name, (runs, dd, sa) in backbone_systems(sp, with_mlp=False).items():
            if len(runs) == 1:
                continue
            for m in (("pesq", "pesq_wb") if sp == "test" else ("pesq",)):
                rows.append((f"{name} ({len(runs)} seeds)", SPLIT_NAME[sp], HEAD[m], m, dd, sa))
    changed = []
    for name, sp, head, m, dd, sa in rows:
        old, new = gain_talker(dd, sa, m), gain(dd, sa, m)
        ratio = (new[2] - new[1]) / (old[2] - old[1]) if old[2] > old[1] else np.nan
        flag = f"{'yes' if zero_in(old) else 'no'} -> {'yes' if zero_in(new) else 'no'}"
        if zero_in(old) != zero_in(new):
            flag = f"**changed** ({flag})"
            changed.append(f"{name}, {sp}, {head}: {ci(old, m)} -> {ci(new, m)}")
        md.append(f"| {name} | {sp} | {head} | {fmt(new[0], m, True)} | {ci(old, m).split(' ', 1)[1]} "
                  f"| {ci(new, m).split(' ', 1)[1]} | {ratio:.2f} | {flag} |")
    md += ["", "Significance changed by the seed variance: " + ("; ".join(changed) if changed else "none"),
           ""]
    return md


def seed_table() -> List[str]:
    """Per-seed gains (PESQ-NB) of every multi-seed row and their SD over seeds."""
    md = ["### Per-seed gains (PESQ-NB, SaDAE - backbone of each seed's run)\n",
          "| system | seeds | test | SD | test_seen | SD | held-out | SD |", "|---|---|---|---|---|---|---|---|"]
    groups = [(f"MLP, {k} recipe", r["runs"]) for k, r in RECIPES.items()]
    groups += [(bb_name(l, c), scored_seeds(runs)) for l, c, runs, _ in BACKBONES
               if runs != RECIPES["improved"]["runs"]]          # MLP = the improved recipe
    for name, runs in groups:
        cells = []
        for sp in SPLITS:
            g = [_try(lambda r: system(r, "spe", sp).pesq.mean() - system(r, "ddae", sp).pesq.mean(), r)
                 for r in runs]
            g = [x for x in g if x is not None]
            cells += [" / ".join(f"{x:+.3f}" for x in g) or "--",
                      f"{np.std(g, ddof=1):.3f}" if len(g) > 1 else "--"]
        md.append(f"| {name} | {', '.join(seed_of(r) for r in runs)} | " + " | ".join(cells) + " |")
    return md + [""]


def adjacent_backbones() -> List[str]:
    """The change in gain, DDAE and SaDAE between backbones, with seed variance; and
    the gain against the DDAE score per seed."""
    steps = [("MLP", "ResMLP", "11 frames; activation, residual + LayerNorm, initialization, epochs (200 -> 100) change"),
             ("ResMLP", "ResMLP-31", "the input context and the first-layer size change (11 -> 31 flat frames; B)"),
             ("ResMLP", "CNN-11", "11 frames; a convolutional front end is added"),
             ("ResMLP-31", "CNN-31", "31 frames; a convolutional front end is added"),
             ("CNN-11", "CNN-31", "only the input context changes (11 -> 31 frames)"),
             ("CNN-31", "CRN", "architecture changes (BLSTM over the utterance)"),
             ("MLP", "CNN-11", "all 11-frame steps together"),
             ("MLP", "CNN-31", "end to end, frame-wise backbones")]
    md = ["### Adjacent backbones (PESQ-NB; seeds of the two backbones drawn independently)\n",
          "| step | what changes | split | change in gain | change in backbone | change in SaDAE |",
          "|---|---|---|---|---|---|"]
    for sp in SPLITS:
        bs = backbone_systems(sp)
        for a, b, what in steps:
            if a not in bs or b not in bs:
                md.append(f"| {a} -> {b} | {what} | {SPLIT_NAME[sp]} | not available yet | | |")
                continue
            (_, dda, saa), (_, ddb, sab) = bs[a], bs[b]
            md.append(f"| {a} -> {b} | {what} | {SPLIT_NAME[sp]} | "
                      f"{ci(contrast([(1, ddb, sab), (-1, dda, saa)], 'pesq'), 'pesq')} | "
                      f"{ci(indep(dda, ddb, 'pesq'), 'pesq')} | {ci(indep(saa, sab, 'pesq'), 'pesq')} |")
    # gain against the DDAE score, one point per seed
    pts = []
    for label, ctx, runs, _ in BACKBONES:
        for r in scored_seeds(runs):
            d, s = _try(system, r, "ddae", "test"), _try(system, r, "spe", "test")
            if d is not None and s is not None:
                pts.append((bb_name(label, ctx), seed_of(r), ctx, d.pesq.mean(), s.pesq.mean() - d.pesq.mean()))
    md += ["", "Gain against the backbone score (test, PESQ-NB, one point per seed run):", "",
           "| backbone | seed | backbone score | gain |", "|---|---|---|---|"]
    md += [f"| {b} | {s} | {d:.3f} | {g:+.3f} |" for b, s, _, d, g in pts]
    x = np.array([p[3] for p in pts])
    y = np.array([p[4] for p in pts])
    longer = np.array([p[2] != "11" for p in pts], dtype=float)
    md.append("")
    for name, X in (("gain ~ backbone", np.column_stack([np.ones_like(x), x])),
                    ("gain ~ backbone + [context > 11 frames]", np.column_stack([np.ones_like(x), x, longer]))):
        beta, se, dof = _ols(X, y)
        terms = ["Backbone", "context > 11"][:X.shape[1] - 1]
        md.append(f"- OLS {name} (n = {len(y)}, {dof} d.f.): " + "; ".join(
            f"{t} {beta[i + 1]:+.3f} (SE {se[i + 1]:.3f})" for i, t in enumerate(terms))
            + f"; R^2 {1 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2):.2f}")
    sel = longer == 0
    if sel.sum() > 2:
        beta, se, dof = _ols(np.column_stack([np.ones(sel.sum()), x[sel]]), y[sel])
        md.append(f"- OLS gain ~ backbone, 11-frame backbones only (n = {sel.sum()}): backbone "
                  f"{beta[1]:+.3f} (SE {se[1]:.3f}); Pearson r {np.corrcoef(x[sel], y[sel])[0, 1]:+.2f}")
    md.append(f"- Pearson r over all points {np.corrcoef(x, y)[0, 1]:+.2f}. Descriptive only: the points "
              "are few, seeds of one backbone are not independent of its design, and backbone score and "
              "context are confounded across backbones.")
    reg = regressions()
    for key, what in (("bb", f"over the {reg['n_bb']} backbone means"),
                      ("sens", "over the seed runs, MLP at dropout 0.2 (as first run, 200 ep.)"),
                      ("sens_bb", f"over the {reg['n_bb']} backbone means, MLP at dropout 0.2")):
        beta, se, dof = reg[key]
        md.append(f"- OLS gain ~ backbone + [context > 11 frames] {what} ({dof} d.f.): backbone "
                  f"{beta[1]:+.3f} (SE {se[1]:.3f}); context > 11 {beta[2]:+.3f} (SE {se[2]:.3f})")
    md.append(f"- Pearson r between the backbone score and [context > 11] over the seed runs "
              f"{reg['rc']:+.2f}")
    md.append(f"- Change in gain MLP (dropout 0.2, 3 seeds) -> ResMLP, test: "
              f"{ci(mlp02_to_resmlp(), 'pesq')}")
    return md + [""]


def mlp02_to_resmlp(split: str = "test") -> Tuple[float, float, float]:
    """The change in the benefit from the MLP at dropout 0.2 (as first run) to ResMLP: the one
    step that raises the benefit at dropout 0 lowers it at 0.2."""
    _, dd, sa = backbone_systems(split)["ResMLP"]
    return contrast([(1, dd, sa), (-1, seed_mean(IMPROVED_DO20, "ddae", split),
                                    seed_mean(IMPROVED_DO20, "spe", split))], "pesq")


def _ols(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, int]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = len(y) - X.shape[1]
    s2 = np.sum((y - X @ beta) ** 2) / dof
    return beta, np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X))), dof


#: the seen noises of configs/v5.yaml (MUSAN sound-bible files) by what they sound like
SEEN_NAMES = {"noise-sound-bible-0015": "city", "noise-sound-bible-0032": "footsteps",
              "noise-sound-bible-0048": "rain"}


def environments() -> List[str]:
    """The gain in each noise environment of every split, without the kitchen, leaving one
    environment out, and an interval over the k environments (t, k - 1 d.f.)."""
    from scipy import stats as st
    md = []
    for sp in ("test", "test_seen", HELDOUT):
        systems = all_systems(sp)
        if not systems:
            continue
        envs = sorted(next(iter(systems.values()))[0].noise.unique())
        k = len(envs)
        md += [f"### Gain by noise environment ({SPLIT_NAME[sp]}, PESQ-NB)\n",
               "Each environment: talkers x seeds bootstrap within it. Leave-one-out: the gain over the "
               f"other environments (range over the {k} choices). Over environments: mean of "
               f"the {k} environment gains +- t(0.975, {k - 1}) x SD / sqrt({k}), treating the "
               f"environments as a sample of {k}."
               + (" Seen noises: " + ", ".join(f"{a} = {b}" for a, b in SEEN_NAMES.items())
                  if sp == "test_seen" else "") + "\n",
               "| system | " + " | ".join(envs) + " | all | "
               + ("without kitchen | " if "kitchen" in envs else "") + "leave-one-out range | over environments |",
               "|---|" + "---|" * (len(envs) + 3 + ("kitchen" in envs))]
        for name, (dd, sa) in systems.items():
            per = {e: gain(dd[dd.noise == e], sa[sa.noise == e], "pesq") for e in envs}
            loo = [gain(dd[dd.noise != e], sa[sa.noise != e], "pesq")[0] for e in envs]
            g = np.array([per[e][0] for e in envs])
            half = st.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g))
            cells = [ci(per[e], "pesq") for e in envs] + [ci(gain(dd, sa, "pesq"), "pesq")]
            if "kitchen" in envs:
                cells.append(ci(gain(dd[dd.noise != "kitchen"], sa[sa.noise != "kitchen"], "pesq"), "pesq"))
            cells += [f"{min(loo):+.3f} to {max(loo):+.3f}",
                      f"{g.mean():+.3f} [{g.mean() - half:+.3f}, {g.mean() + half:+.3f}]"]
            md.append(f"| {name} | " + " | ".join(cells) + " |")
        md.append("")
    return md


def mask_effect() -> List[str]:
    """The mask's effect on SaDAE and on DDAE separately, the gain against the
    strongest MLP system without S~, and the two recipes' gains as a difference."""
    cell = {(o, m): r for o, m, r in T7}
    md = ["### The mask's effect on each system (SaDAE-MLP 2x2, 100 epochs, seed 2019, PESQ-NB)\n",
          "| mixing | split | mask - mapping, SaDAE | mask - mapping, backbone | change in gain |",
          "|---|---|---|---|---|"]
    for mix in ("fixed", "dynamic"):
        for sp in SPLITS:
            fr = {o: (_try(system, cell[o, mix], "ddae", sp), _try(system, cell[o, mix], "spe", sp))
                  for o in ("mapping", "mask")}
            if any(x is None for v in fr.values() for x in v):
                md.append(f"| {mix} | {SPLIT_NAME[sp]} | not available yet | | |")
                continue
            (d0, s0), (d1, s1) = fr["mapping"], fr["mask"]
            md.append(f"| {mix} | {SPLIT_NAME[sp]} | {ci(indep(s0, s1, 'pesq'), 'pesq')} | "
                      f"{ci(indep(d0, d1, 'pesq'), 'pesq')} | "
                      f"{ci(contrast([(1, d1, s1), (-1, d0, s0)], 'pesq'), 'pesq')} |")
    # SaDAE against the strongest MLP systems without S~
    imp = RECIPES["improved"]["runs"]
    refs = [("Backbone, improved recipe (mask, 200 ep., 3 seeds)", lambda sp: seed_mean(imp, "ddae", sp)),
            ("Backbone, map./dyn. (100 ep., seed 2019)", lambda sp: system(cell["mapping", "dynamic"], "ddae", sp)),
            ("Backbone, mask/dyn. 3072 wide (C3, 100 ep., seed 2019)",
             lambda sp: system(CONTROLS[2][2], "ddae", sp)),
            ("Backbone, map./dyn. 200 ep. (experiment C, 3 seeds)",
             lambda sp: seed_mean([f"pap_mapdm_e200_s{s}" for s in (2019, 2020, 2021)], "ddae", sp)),
            # the backbone's points of the seed-2019 sweep (DROPOUT_SWEEP); 0 is the one chosen on test
            ("Backbone, improved recipe, dropout 0.1 (200 ep., seed 2019)",
             lambda sp: system("pap_ddae_do10_s2019", "ddae", sp)),
            ("Backbone, improved recipe, dropout 0 (200 ep., seed 2019)",
             lambda sp: system("pap_ddae_do00_s2019", "ddae", sp))]
    sads = [("SaDAE, improved recipe (200 ep., 3 seeds)", lambda sp: seed_mean(imp, "spe", sp)),
            ("SaDAE, mask/dyn. (100 ep., seed 2019)", lambda sp: system(cell["mask", "dynamic"], "spe", sp))]
    md += ["", "SaDAE-MLP against MLP systems without S~ (PESQ-NB; seeds of different runs drawn "
           "independently; the improved recipe's own pair is the paired gain of Table 1):", "",
           "| SaDAE | against | test | test_seen | held-out |", "|---|---|---|---|---|"]
    for i, (sname, sf) in enumerate(sads):
        for j, (rname, rf) in enumerate(refs):
            cells = []
            for sp in SPLITS:
                s, d = _try(sf, sp), _try(rf, sp)
                cmp = gain if i == j == 0 else indep
                cells.append("not available" if s is None or d is None else ci(cmp(d, s, "pesq"), "pesq"))
            md.append(f"| {sname} | {rname} | " + " | ".join(cells) + " |")
    md += ["", "### The two recipes' gains as a difference (PESQ-NB, 3 seeds each)\n",
           "| split | gain, baseline recipe | gain, improved recipe | difference | ratio of means |",
           "|---|---|---|---|---|"]
    for sp in SPLITS:
        fr = {k: (_try(seed_mean, r["runs"], "ddae", sp), _try(seed_mean, r["runs"], "spe", sp))
              for k, r in RECIPES.items()}
        if any(x is None for v in fr.values() for x in v):
            continue
        g0, g1 = gain(*fr["baseline"], "pesq"), gain(*fr["improved"], "pesq")
        diff = contrast([(1, *fr["improved"]), (-1, *fr["baseline"])], "pesq")
        md.append(f"| {SPLIT_NAME[sp]} | {ci(g0, 'pesq')} | {ci(g1, 'pesq')} | {ci(diff, 'pesq')} | "
                  f"{g1[0] / g0[0]:.1f} |")
    return md + [""]


def dropout_effect() -> List[str]:
    """The dropout of the improved recipe: the seed-2019 sweep of both networks, then 3 seeds
    at dropout 0.2 (as first run) and 0 (selected)."""
    md = ["### Dropout of the improved recipe (SaDAE-MLP and backbone, PESQ-NB)\n",
          "Seed 2019: each network selects the dropout with the highest test score (both: 0); "
          "seen and held-out are not used for the selection. Gains: talker bootstrap.\n",
          "| dropout | split | backbone | SaDAE | gain |", "|---|---|---|---|---|"]
    for dp, srun, drun in DROPOUT_SWEEP:
        for sp in SPLITS:
            dd, sa = system(drun, "ddae", sp), system(srun, "spe", sp)
            md.append(f"| {dp} | {SPLIT_NAME[sp]} | {dd.pesq.mean():.3f} | {sa.pesq.mean():.3f} | "
                      f"{ci(gain(dd, sa, 'pesq'), 'pesq')} |")
    md += ["", "3 seeds (talkers x seeds; the two dropouts are independent groups):", "",
           "| split | gain, dropout 0.2 | gain, dropout 0 | change in gain | change in backbone | "
           "change in SaDAE |", "|---|---|---|---|---|---|"]
    for sp in SPLITS:
        (d2, s2), (d0, s0) = dropout_pairs(sp)
        md.append(f"| {SPLIT_NAME[sp]} | {ci(gain(d2, s2, 'pesq'), 'pesq')} | {ci(gain(d0, s0, 'pesq'), 'pesq')} | "
                  f"{ci(contrast([(1, d0, s0), (-1, d2, s2)], 'pesq'), 'pesq')} | "
                  f"{ci(indep(d2, d0, 'pesq'), 'pesq')} | {ci(indep(s2, s0, 'pesq'), 'pesq')} |")
    md += ["", "Only one network at dropout 0 (3 seeds each, independent groups):", "",
           "| split | SaDAE 0.2 - backbone 0 (only the control's dropout tuned) | SaDAE 0 - backbone 0.2 |",
           "|---|---|---|"]
    for sp in SPLITS:
        (d2, s2), (d0, s0) = dropout_pairs(sp)
        md.append(f"| {SPLIT_NAME[sp]} | {ci(indep(d0, s2, 'pesq'), 'pesq')} | {ci(indep(d2, s0, 'pesq'), 'pesq')} |")
    md += ["", "The registered backbone with mapping and dynamic mixing (dropout 0.2, "
           "200 ep., 3 seeds) against the mask SaDAE at dropout 0.2 (3 seeds):", "",
           "| split | backbone, mapping | backbone, mask | SaDAE, mask | SaDAE (mask) - backbone (mapping) | "
           "Backbone: mask - mapping |", "|---|---|---|---|---|---|"]
    for sp in SPLITS:
        (d2, s2), _ = dropout_pairs(sp)
        dm = seed_mean(MAPDM_E200, "ddae", sp)
        md.append(f"| {SPLIT_NAME[sp]} | {dm.pesq.mean():.3f} | {d2.pesq.mean():.3f} | {s2.pesq.mean():.3f} | "
                  f"{ci(indep(dm, s2, 'pesq'), 'pesq')} | {ci(indep(dm, d2, 'pesq'), 'pesq')} |")
    return md + [""]


def dropout_pairs(sp: str):
    """((DDAE, SaDAE) at dropout 0.2, (DDAE, SaDAE) at dropout 0), 3 seeds each."""
    r0 = RECIPES["improved"]["runs"]
    return ((seed_mean(IMPROVED_DO20, "ddae", sp), seed_mean(IMPROVED_DO20, "spe", sp)),
            (seed_mean(r0, "ddae", sp), seed_mean(r0, "spe", sp)))


# ----------------------------------------------------------------------------- paper floats

TBD = r"\tbd"


def _try(f, *args):
    """``f(*args)``, or ``None`` when its scores do not exist yet."""
    try:
        return f(*args)
    except (FileNotFoundError, ValueError, KeyError):
        return None


def _tex(v: str) -> str:
    """A typeset minus sign for negative numbers."""
    return "$-$" + v[1:] if v.startswith("-") else v


def inline(r: Tuple[float, float, float], m: str = "pesq") -> str:
    """A mean and its CI for running text: -0.013 [-0.021, -0.006], with typeset minus signs."""
    return f"{_tex(fmt(r[0], m, True))} [{_tex(fmt(r[1], m, True))}, {_tex(fmt(r[2], m, True))}]"


def _num(x, m, sign=False):
    return TBD if x is None or pd.isna(x) else _tex(fmt(x, m, sign))


def _delta(a, b, m):
    """Signed mean gain ``b - a``, with a dagger when its 95% CI contains 0."""
    if a is None or b is None:
        return TBD
    g = gain(a, b, m)
    if pd.isna(g[0]):
        return TBD
    return _tex(fmt(g[0], m, True)) + (r"$^\dagger$" if g[1] <= 0 <= g[2] else "")


MAIN_COLS = [("test", "pesq"), ("test", "pesq_wb"), ("test", "stoi"), ("test", "estoi"),
             ("test", "si_sdr"), ("test_seen", "pesq"), ("test_seen", "pesq_wb"),
             (HELDOUT, "pesq"), (HELDOUT, "pesq_wb")]
MAIN_HEAD = [r"\begin{tabular}{l ccccc cc cc}", r"\toprule",
             r" & \multicolumn{5}{c}{TIMIT, unseen noises} & \multicolumn{2}{c}{TIMIT, seen noises}"
             r" & \multicolumn{2}{c}{Held-out (LibriSpeech)} \\",
             r"\cmidrule(lr){2-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"System & PESQ-NB & PESQ-WB & STOI & ESTOI & SI-SDR & NB & WB & NB & WB \\"]


def main_row(label, frames):
    return label + " & " + " & ".join(
        _num(None if frames.get(sp) is None else frames[sp][m].mean(), m)
        for sp, m in MAIN_COLS) + r" \\"


def main_drow(dd, sa, label=r"\quad $\Delta$"):
    return label + " & " + " & ".join(
        _delta(dd.get(sp), sa.get(sp), m) for sp, m in MAIN_COLS) + r" \\"


def tab_main(extra: bool = False) -> str:
    """Table I. ``extra`` is for the Chinese edition: it adds two groups of rows, the 2019
    settings (E) and the per-frame feature (A), which the English paper shows in Table S10
    instead, for space."""
    splits = ("test", "test_seen", HELDOUT)
    row, drow = main_row, main_drow
    seeds = "3 seeds per recipe, 1 for the 2019 settings" if extra else "3 seeds"
    delta = r"SaDAE $-$ backbone (2019 settings: $-$ DDAE)" if extra else r"SaDAE $-$ backbone"
    lines = [f"% generated by tools/spl_tables.py from runs/*/eval*/scores.csv; {TBD} = not run yet",
             r"\begin{table*}[t]", r"\centering",
             rf"\caption{{SaDAE-MLP and its backbone ({seeds}; $\Delta$: "
             rf"{delta}; $^\dagger$: 95\% CI over talkers and seeds includes 0).}}",
             r"\label{tab:main}", r"\setlength{\tabcolsep}{4pt}", *MAIN_HEAD,
             r"\midrule",
             row("Noisy", {sp: _try(system, ORACLE, "noisy", sp) for sp in splits}),
             row(r"Oracle gain ($\le$\,0\,dB)",
                 {sp: _try(system, ORACLE, "oracle_mask", sp) for sp in splits})]
    if extra:
        ed = {sp: _try(system, E_RUN, "ddae", sp) for sp in splits}
        es = {sp: _try(system, E_RUN, "spe", sp) for sp in splits}
        lines += [r"\midrule", r"\multicolumn{10}{l}{\textit{2019 settings (Table S1), seed 2019}} \\",
                  row("DDAE", ed), row("SaDAE-MLP", es), drow(ed, es)]
    names = {"baseline": "Baseline recipe: mapping, fixed mixtures, dropout 0.2, 50 epochs",
             "improved": "Improved recipe: gain mask, dynamic mixing, dropout 0, 200 epochs"}
    for key, r in RECIPES.items():
        dd = {sp: _try(seed_mean, r["runs"], "ddae", sp) for sp in splits}
        sa = {sp: _try(seed_mean, r["runs"], "spe", sp) for sp in splits}
        lines += [r"\midrule", rf"\multicolumn{{10}}{{l}}{{\textit{{{names[key]}}}}} \\",
                  row("Backbone", dd), row("SaDAE-MLP", sa), drow(dd, sa)]
        if extra and key == "baseline":
            fr = {sp: _try(seed_mean, FRAME_RUNS, "spe", sp) for sp in splits}
            lines += [row(r"SaDAE-MLP, per-frame $\tilde{S}$", fr),
                      drow(dd, fr, r"\quad $\Delta$, per-frame")]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def tab_recipe() -> str:
    splits = ("test", "test_seen", HELDOUT)
    lines = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
             r"\begin{table}[t]", r"\centering",
             r"\caption{Output form (map.: mapping) $\times$ mixing (dyn.: dynamic), seed 2019, "
             r"and controls; SaDAE-MLP, 100 epochs, dropout 0.2, PESQ-NB. Pair: the difference $\Delta$ "
             r"reports (S: SaDAE; D: the backbone of the row, for C1 and C2 that of mask/dyn.); the SaDAE "
             r"column of C1 and C2 holds the control's own score. $^\dagger$: 95\% CI includes 0.}",
             r"\label{tab:recipe}", r"\footnotesize", r"\setlength{\tabcolsep}{2.3pt}",
             r"\begin{tabular}{ll cc c ccc}", r"\toprule",
             r" & & & & & \multicolumn{3}{c}{$\Delta$} \\", r"\cmidrule(lr){6-8}",
             r"Out. & Mix. & Backbone & SaDAE & Pair & test & seen & held \\", r"\midrule"]
    ref = None
    for out, mix, run in T7:
        dd = {sp: _try(system, run, "ddae", sp) for sp in splits}
        sa = {sp: _try(system, run, "spe", sp) for sp in splits}
        lines.append(f"{SHORT[out]} & {SHORT[mix]} & {_num(dd['test'].pesq.mean(), 'pesq')} & "
                     f"{_num(sa['test'].pesq.mean(), 'pesq')} & S$-$D & "
                     + " & ".join(_delta(dd[sp], sa[sp], "pesq") for sp in splits) + r" \\")
        ref = (dd, sa)          # the last cell, mask + dynamic, is the controls' reference
    dd, sa = ref
    # the controls with three seeds: the mask/dyn. cell's own 3-seed pair, then C1 / C2
    rd = {sp: _try(seed_mean, CTRL_REF, "ddae", sp) for sp in splits}
    rs = {sp: _try(seed_mean, CTRL_REF, "spe", sp) for sp in splits}
    lines += [r"\midrule",
              r"\multicolumn{8}{l}{\textit{Controls (3 seeds; C3: seed 2019)}} \\",
              rf"\multicolumn{{2}}{{l}}{{mask/dyn.}} & {_num(None if rd['test'] is None else rd['test'].pesq.mean(), 'pesq')} & "
              f"{_num(None if rs['test'] is None else rs['test'].pesq.mean(), 'pesq')} & S$-$D & "
              + " & ".join(_delta(rd[sp], rs[sp], "pesq") for sp in splits) + r" \\"]
    for tag, label, run, kind in CONTROLS:
        if kind == "spe":       # a SaDAE with another speaker feature vs the reference DDAE
            mine = {sp: _try(seed_mean, CTRL_RUNS[tag], "spe", sp) for sp in splits}
            own = TBD if mine["test"] is None else _num(mine["test"].pesq.mean(), "pesq")
            cells = ["--", own, f"{tag}$-$D"] + [_delta(rd[sp], mine[sp], "pesq") for sp in splits]
        else:                   # a bigger DDAE: how far the seed-2019 SaDAE stays ahead; it is
            # not on the frozen held-out list (2026-10-27), so its held-out cell stays empty
            mine = {sp: _try(system, run, kind, sp) for sp in splits}
            own = TBD if mine["test"] is None else _num(mine["test"].pesq.mean(), "pesq")
            cells = [own, "--", f"S$-${tag}"] + [_delta(mine[sp], sa[sp], "pesq") if sp != HELDOUT else "--"
                                   for sp in splits]
        lines.append(rf"\multicolumn{{2}}{{l}}{{{tag}: {label}}} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def tab_backbone() -> str:
    lines = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
             r"\begin{table}[t]", r"\centering",
             r"\caption{Benefit by backbone (improved recipe, 3 seeds, PESQ-NB). "
             r"Ctx: input frames (utt.: BLSTM over the utterance); Par.: SaDAE parameters, M (backbone: "
             r"2.1\,M fewer); SD: of the test $\Delta$ over seeds. MLP: Table~\ref{tab:main} "
             r"(200 epochs); others: residual blocks, 100 epochs; all without dropout. Per-seed "
             r"$\Delta$ and other intervals: Tables~S4, S5. $^\dagger$: 95\% CI includes 0.@PARTIAL@}",
             r"\label{tab:backbone}", r"\footnotesize", r"\setlength{\tabcolsep}{1.9pt}",
             r"\begin{tabular}{l rr cc cccc}", r"\toprule",
             r" & & & \multicolumn{2}{c}{test} & \multicolumn{4}{c}{$\Delta$} \\",
             r"\cmidrule(lr){4-5}\cmidrule(lr){6-9}",
             r"Network & Ctx & Par. & Backbone & SaDAE & test & SD & seen & held \\", r"\midrule"]
    splits = ("test", "test_seen", HELDOUT)
    partial = []
    for label, ctx, all_runs, count in BACKBONES:
        runs = scored_seeds(all_runs)
        if len(runs) < len(all_runs):          # a row in progress or with a failed run
            name = label if ctx == "utt." else f"{label}-{ctx}"
            partial.append(partial_note(name, all_runs, runs, short=True))
            label += r"$^\ddagger$"
        dd = {sp: _try(seed_mean, runs, "ddae", sp) for sp in splits}
        sa = {sp: _try(seed_mean, runs, "spe", sp) for sp in splits}
        par = _try(params, count, "spe")
        per = [_try(lambda r: system(r, "spe", "test").pesq.mean() - system(r, "ddae", "test").pesq.mean(), r)
               for r in runs]
        sd = f"{np.std(per, ddof=1):.3f}" if len(per) > 1 and None not in per else "--"
        lines.append(f"{label} & {ctx} & {TBD if par is None else f'{par:.1f}'} & "
                     f"{_num(None if dd['test'] is None else dd['test'].pesq.mean(), 'pesq')} & "
                     f"{_num(None if sa['test'] is None else sa['test'].pesq.mean(), 'pesq')} & "
                     f"{_delta(dd['test'], sa['test'], 'pesq')} & {sd} & "
                     f"{_delta(dd['test_seen'], sa['test_seen'], 'pesq')} & "
                     f"{_delta(dd[HELDOUT], sa[HELDOUT], 'pesq')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    note = (r" $^\ddagger$: " + ". ".join(partial) + ".") if partial else ""
    return "\n".join(lines).replace("@PARTIAL@", note)


def tab_probe() -> str:
    test = pd.read_csv(RUNS / SWAP_RUN / "probe" / "probes_test.csv")
    held = _try(pd.read_csv, RUNS / PROBE_HELD_RUN / "probe" / f"probes_{HELDOUT}.csv")

    def acc(df, feature, target):
        if df is None:
            return TBD
        q = df[(df.subset == "all") & (df.feature == feature) & (df.target == target)]
        return TBD if q.empty else f"{q.acc.iloc[0]:.3f}"

    lines = [f"% generated by tools/spl_tables.py from runs/{SWAP_RUN}/probe/; {TBD} = not run yet",
             r"\begin{table}[t]", r"\centering",
             r"\caption{Linear-probe accuracy from the utterance-level feature $\tilde{S}$ and "
             r"from noisy LPS statistics (SaDAE-MLP's SFE).}", r"\label{tab:probe}",
             "% chance is TIMIT's (24 talkers); the held-out set has 40 (talker chance 0.025)",
             r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l c cc c}", r"\toprule",
             r" & & \multicolumn{2}{c}{TIMIT test} & Held-out \\", r"\cmidrule(lr){3-4}",
             r"Target & Chance & $\tilde{S}$ & LPS stats & $\tilde{S}$ \\", r"\midrule"]
    names = {"speaker": "Talker", "gender": "Gender", "noise": "Noise type", "snr": "SNR"}
    for target, label in names.items():
        chance = test[(test.subset == "all") & (test.target == target)].chance.iloc[0]
        lines.append(f"{label} & {chance:.3f} & {acc(test, 'S~ noisy', target)} & "
                     f"{acc(test, 'LPS mean+std', target)} & {acc(held, 'S~ noisy', target)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def fig_swap_float() -> str:
    return "\n".join([
        r"\begin{figure}[t]", r"\centering", fig_swap(),
        r"\caption{PESQ-NB of SaDAE minus the backbone with $\tilde{S}$ from another recording (other "
        r"talkers: same noise and SNR). Above the dashed line: noisy mixtures; below: clean or "
        r"averaged features. Backbone: a separately trained network without $\tilde{S}$; the other "
        r"recordings are drawn with a fixed seed. SaDAE-MLP, improved recipe with dropout 0.2, seed "
        r"2019, TIMIT test; 95\% talker-bootstrap CI.}",
        r"\label{fig:swap}", r"\end{figure}", ""])


# ----------------------------------------------------------------------------- supplement floats
# Tables and the figure of the supplementary material, from the same scores and with the
# same intervals as the further analyses in results.md.

def _cell(r: Tuple[float, float, float], m: str = "pesq") -> str:
    """Mean over its 95% CI, two lines."""
    if r is None or pd.isna(r[0]):
        return TBD
    return (rf"\makecell{{{_tex(fmt(r[0], m, True))}\\ \scriptsize[{_tex(fmt(r[1], m, True))}, "
            rf"{_tex(fmt(r[2], m, True))}]}}")


def _tex_name(name: str) -> str:
    return name.replace("2x2", r"2$\times$2")


def sup_env() -> str:
    """Table S2: the benefit by noise environment, TIMIT test and held-out."""
    from scipy import stats as st
    out = [f"% generated by tools/spl_tables.py; {TBD} = not run yet"]

    def panel(sp: str) -> List[str]:
        systems = all_systems(sp)
        envs = sorted(next(iter(systems.values()))[0].noise.unique())
        kitchen = "kitchen" in envs
        cols = len(envs) + 3 + kitchen
        rows = [r"\begin{tabular}{l" + "c" * cols + "}", r"\toprule",
                "System & " + " & ".join(SEEN_NAMES.get(e, e).capitalize() for e in envs) + " & All & "
                + ("Without kitchen & " if kitchen else "") + r"Leave-one-out & Over env. \\",
                r"\midrule"]
        for name, (dd, sa) in systems.items():
            per = {e: gain(dd[dd.noise == e], sa[sa.noise == e], "pesq") for e in envs}
            loo = [gain(dd[dd.noise != e], sa[sa.noise != e], "pesq")[0] for e in envs]
            g = np.array([per[e][0] for e in envs])
            half = st.t.ppf(0.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g))
            cells = [_cell(per[e]) for e in envs] + [_cell(gain(dd, sa, "pesq"))]
            if kitchen:
                cells.append(_cell(gain(dd[dd.noise != "kitchen"], sa[sa.noise != "kitchen"], "pesq")))
            cells += [rf"\makecell{{{_tex(f'{min(loo):+.3f}')}\\ to {_tex(f'{max(loo):+.3f}')}}}",
                      _cell((g.mean(), g.mean() - half, g.mean() + half))]
            rows.append(_short_name(name) + " & " + " & ".join(cells) + r" \\")
        return rows + [r"\bottomrule", r"\end{tabular}"]

    common = (r"Each cell: the mean and its 95\% CI (talkers and seeds resampled within the "
              r"environment). Leave-one-out: $\Delta$ over the other environments, range over the "
              r"choices. Over env.: mean of the $k$ environment means $\pm\,t_{0.975,k-1}\,s/\sqrt{k}$, "
              r"treating the environments as a sample. Three seeds per system, except the "
              r"$2\times2$ cells (100 epochs, dropout 0.2, seed 2019).")
    # held-out first: the paper cites it as Table S2; the seen noises share Table S3 with test
    out += [r"\begin{table*}[!ht]", r"\centering",
            r"\caption{PESQ-NB benefit $\Delta$ by noise environment, held-out set ($k=4$). "
            + common + "}", r"\label{tab:s-env-held}", r"\footnotesize", r"\setlength{\tabcolsep}{2.5pt}",
            *panel(HELDOUT), r"\end{table*}", "",
            r"\begin{table*}[!ht]", r"\centering",
            r"\caption{PESQ-NB benefit $\Delta$ by noise environment, TIMIT test with the four "
            r"unseen noises (top, $k=4$) and with the three seen noises (bottom, $k=3$). "
            + common + "}", r"\label{tab:s-env-test}", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}",
            *panel("test"), r"\par\medskip", *panel("test_seen"), r"\end{table*}", ""]
    return "\n".join(out)


def _short_name(name: str) -> str:
    """'MLP 2x2 map./fixed (100 ep., 1 seed)' -> 'MLP 2x2 map./fixed', seeds in the caption."""
    return _tex_name(name.split(" (")[0]).replace(" recipe", "")


def sup_seeds() -> str:
    """Table S3: per-seed benefits; Table S4: the interval with and without the seed variance."""
    from scipy import stats as st
    out = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{PESQ-NB benefit $\Delta$ of each seed's run (SaDAE $-$ backbone of the same seed) "
           r"and its standard deviation (SD) across seeds.}",
           r"\label{tab:s-seeds}", r"\footnotesize", r"\begin{tabular}{ll ccc ccc}", r"\toprule",
           r" & & \multicolumn{3}{c}{Per seed} & \multicolumn{3}{c}{SD} \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
           r"System & Seeds & Test & Seen & Held-out & Test & Seen & Held-out \\", r"\midrule"]
    groups = [(f"MLP, {k} recipe", r["runs"]) for k, r in RECIPES.items()]
    groups += [(bb_name(l, c), scored_seeds(runs)) for l, c, runs, _ in BACKBONES
               if runs != RECIPES["improved"]["runs"]]
    for name, runs in groups:
        per, sds = [], []
        for sp in SPLITS:
            g = [_try(lambda r: system(r, "spe", sp).pesq.mean() - system(r, "ddae", sp).pesq.mean(), r)
                 for r in runs]
            g = [x for x in g if x is not None]
            per.append(r"\makecell{" + r"\\ ".join(_tex(f"{x:+.3f}") for x in g) + "}" if g else TBD)
            sds.append(f"{np.std(g, ddof=1):.3f}" if len(g) > 1 else "--")
        out.append(f"{name} & {', '.join(seed_of(r) for r in runs)} & " + " & ".join(per + sds)
                   + r" \\" + ("" if name == groups[-1][0] else r" \addlinespace"))
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", "",
            r"\begin{table*}[!ht]", r"\centering",
            r"\caption{95\% CI of the PESQ-NB benefit $\Delta$ with talkers resampled only, with "
            r"talkers and seeds resampled (as in the paper), and from a $t$ "
            r"distribution over the per-talker means (23 degrees of freedom on TIMIT, 39 on the "
            r"held-out set). Rows with one seed: the first two coincide.}",
            r"\label{tab:s-ci}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
            r"\begin{tabular}{l l c ccc}", r"\toprule",
            r"System & Set & $\Delta$ & Talkers & Talkers $\times$ seeds & $t$ over talkers \\",
            r"\midrule"]
    for sp in SPLITS:
        rows = [(f"MLP, {k} recipe", seed_mean(r["runs"], "ddae", sp), seed_mean(r["runs"], "spe", sp))
                for k, r in RECIPES.items()]
        rows += [(f"{n} ({len(runs)} seed{'s' if len(runs) > 1 else ''})", dd, sa)
                 for n, (runs, dd, sa) in backbone_systems(sp, with_mlp=False).items()]
        for name, dd, sa in rows:
            old, new = gain_talker(dd, sa, "pesq"), gain(dd, sa, "pesq")
            t = (sa.pesq - dd.pesq).groupby(dd.speaker).mean()
            half = st.t.ppf(0.975, len(t) - 1) * t.std(ddof=1) / np.sqrt(len(t))
            band = lambda r: f"[{_tex(f'{r[1]:+.3f}')}, {_tex(f'{r[2]:+.3f}')}]"
            out.append(f"{name} & {SPLIT_TEX[sp]} & {_tex(f'{new[0]:+.3f}')} & {band(old)} & "
                       f"{band(new)} & {band((0, t.mean() - half, t.mean() + half))} \\\\")
        out.append(r"\midrule" if sp != SPLITS[-1] else "")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


ADJACENT = [("MLP", "ResMLP", r"activation, residual + layer norm., initialization, epochs (200 $\to$ 100)"),
            ("ResMLP", "ResMLP-31", r"context and first-layer size (11 $\to$ 31 flat frames)"),
            ("ResMLP", "CNN-11", "convolutional front end added"),
            ("CNN-11", "CNN-31", r"context only (11 $\to$ 31 frames)"),
            ("CNN-31", "CRN", "architecture (BLSTM over the utterance)"),
            ("MLP", "CNN-11", "all 11-frame steps"),
            ("MLP", "CNN-31", "frame-wise backbones, end to end")]


def gain_points(mlp_runs: Optional[Sequence[str]] = None) -> List[Tuple[str, str, str, float, float]]:
    """(backbone, seed, context, DDAE test PESQ-NB, test benefit) of every scored seed run;
    ``mlp_runs`` replaces the MLP row's runs (the MLP at dropout 0.2)."""
    pts = []
    for label, ctx, runs, _ in BACKBONES:
        if mlp_runs is not None and label == "MLP":
            runs = mlp_runs
        for r in scored_seeds(runs):
            d, s = _try(system, r, "ddae", "test"), _try(system, r, "spe", "test")
            if d is not None and s is not None:
                pts.append((bb_name(label, ctx), seed_of(r), ctx, d.pesq.mean(), s.pesq.mean() - d.pesq.mean()))
    return pts


def sup_adjacent() -> str:
    """Table S5: the change in the benefit (and in DDAE) between backbones; the regression."""
    out = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{Change in the PESQ-NB benefit $\Delta$ and in the backbone score between the backbones of "
           r"Table~III of the paper, with 95\% CIs (talkers resampled jointly, the seeds of the two "
           r"backbones independently).}",
           r"\label{tab:s-adjacent}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{l >{\raggedright}p{3.4cm} ccc c}", r"\toprule",
           r" & & \multicolumn{3}{c}{Change in $\Delta$} & Change in backbone \\",
           r"\cmidrule(lr){3-5}\cmidrule(lr){6-6}",
           r"Step & What changes & Test & Seen & Held-out & Test \\", r"\midrule"]
    bs = {sp: backbone_systems(sp) for sp in SPLITS}
    for a, b, what in ADJACENT:
        cells = []
        for sp in SPLITS:
            if a in bs[sp] and b in bs[sp]:
                (_, dda, saa), (_, ddb, sab) = bs[sp][a], bs[sp][b]
                cells.append(_cell(contrast([(1, ddb, sab), (-1, dda, saa)], "pesq")))
            else:
                cells.append(TBD)
        (_, dda, _), (_, ddb, _) = bs["test"][a], bs["test"][b]
        cells.append(_cell(indep(dda, ddb, "pesq")))
        out.append(rf"{a} $\to$ {b} & {what} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    reg = regressions()
    est = lambda k, i: rf"{_tex(f'{reg[k][0][i]:+.3f}')}\,(SE {reg[k][1][i]:.3f})"
    r_gain, r_ctx = _tex(f"{reg['r']:.2f}"), _tex(f"{reg['rc']:.2f}")
    out += ["% regressions of Fig. S1 (descriptive)",
            rf"\newcommand{{\RegN}}{{{reg['n']}}}",
            rf"\newcommand{{\RegOne}}{{{est('one', 1)}}}",
            rf"\newcommand{{\RegTwoD}}{{{est('two', 1)}}}",
            rf"\newcommand{{\RegTwoC}}{{{est('two', 2)}}}",
            rf"\newcommand{{\RegR}}{{{r_gain}}}",
            rf"\newcommand{{\RegRc}}{{{r_ctx}}}",
            rf"\newcommand{{\RegBbD}}{{{est('bb', 1)}}}",
            rf"\newcommand{{\RegBbC}}{{{est('bb', 2)}}}",
            rf"\newcommand{{\RegSensD}}{{{est('sens', 1)}}}",
            rf"\newcommand{{\RegSensC}}{{{est('sens', 2)}}}",
            "% the backbone means with the MLP at dropout 0.2, and its step to ResMLP",
            rf"\newcommand{{\RegSensBbD}}{{{est('sens_bb', 1)}}}",
            rf"\newcommand{{\RegSensBbC}}{{{est('sens_bb', 2)}}}",
            rf"\newcommand{{\RegSensStep}}{{{inline(mlp02_to_resmlp())}}}", ""]
    return "\n".join(out)


def regressions() -> Dict:
    """The fits of the benefit on the DDAE score (and a context longer than 11 frames): over the
    seed runs (seeds treated as independent), over the six backbone means, and over the seed
    runs with the MLP at dropout 0.2, as first run."""
    def xy(pts):
        x, y = np.array([p[3] for p in pts]), np.array([p[4] for p in pts])
        return x, y, np.array([p[2] != "11" for p in pts], dtype=float)

    def means(pts):
        names = list(dict.fromkeys(p[0] for p in pts))
        bx = np.array([np.mean([p[3] for p in pts if p[0] == b]) for b in names])
        by = np.array([np.mean([p[4] for p in pts if p[0] == b]) for b in names])
        bl = np.array([next(p[2] for p in pts if p[0] == b) != "11" for b in names], dtype=float)
        return _ols(np.column_stack([np.ones_like(bx), bx, bl]), by), len(by)

    pts = gain_points()
    x, y, longer = xy(pts)
    out = {"n": len(y), "r": np.corrcoef(x, y)[0, 1], "rc": np.corrcoef(x, longer)[0, 1],
           "one": _ols(np.column_stack([np.ones_like(x), x]), y),
           "two": _ols(np.column_stack([np.ones_like(x), x, longer]), y)}
    out["bb"], out["n_bb"] = means(pts)
    pts02 = gain_points(IMPROVED_DO20)
    sx, sy, sl = xy(pts02)
    out["sens"] = _ols(np.column_stack([np.ones_like(sx), sx, sl]), sy)
    out["sens_bb"], _ = means(pts02)        # the backbone means, MLP at 0.2
    return out


def sup_fig_ddae() -> str:
    """Fig. S1: the test benefit against the DDAE score, one mark per seed run."""
    pts = gain_points()
    marks = {"MLP": "o", "ResMLP": "square", "ResMLP-31": "square*", "CNN-11": "triangle",
             "CNN-31": "diamond*", "CRN": "x"}
    plots = []
    for b, mk in marks.items():
        c = " ".join(f"({d:.4f},{g:.4f})" for bb, _, _, d, g in pts if bb == b)
        if c:
            plots += [rf"\addplot+[only marks, mark={mk}, black, mark size=2pt] coordinates {{{c}}};",
                      rf"\addlegendentry{{{b}}}"]
    return "\n".join([
        "% generated by tools/spl_tables.py from runs/*/eval/scores.csv",
        r"\begin{figure}[!ht]", r"\centering", r"\begin{tikzpicture}",
        r"\begin{axis}[width=0.6\textwidth, height=5.5cm, xlabel={Backbone, PESQ-NB (TIMIT test)},",
        r"  ylabel={$\Delta$, PESQ-NB}, legend pos=north east, legend style={font=\footnotesize},",
        r"  scaled y ticks=false, xticklabel style={/pgf/number format/fixed},",
        r"  yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},",
        r"  extra y ticks={0}, extra y tick style={grid=major}]",
        *plots, r"\end{axis}", r"\end{tikzpicture}",
        r"\caption{Speaker-feature benefit $\Delta$ against the backbone score on the TIMIT test set, "
        r"one mark per seed run (SaDAE and backbone of the same seed).}",
        r"\label{fig:s-ddae}", r"\end{figure}", ""])


def sup_gender() -> str:
    """Table S6: the benefit by talker gender (TIMIT core test: 8 female, 16 male talkers)."""
    out = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{PESQ-NB benefit $\Delta$ by talker gender (TIMIT test: 8 female and 16 male "
           r"talkers; held-out: 20 and 20), 95\% CI with talkers and seeds resampled within each "
           r"gender.}",
           r"\label{tab:s-gender}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l cc cc}", r"\toprule",
           r" & \multicolumn{2}{c}{TIMIT test} & \multicolumn{2}{c}{Held-out} \\",
           r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
           r"System & Female & Male & Female & Male \\", r"\midrule"]
    test, held = all_systems("test"), all_systems(HELDOUT)
    for name, (dd, sa) in test.items():
        cells = []
        for sysd in (test, held):
            if name not in sysd:
                cells += [TBD, TBD]
                continue
            d, s = sysd[name]
            g = d.speaker.str[0]
            if not set(g) <= {"f", "m"}:
                raise ValueError(f"{name}: talker ids without a gender letter")
            cells += [_cell(gain(d[g == x], s[g == x], "pesq")) for x in ("f", "m")]
        out.append(_tex_name(name) + " & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def sup_controls() -> str:
    """Table S8: the controls C1 / C2 (3 seeds) overall and by noise environment."""
    out = [f"% generated by tools/spl_tables.py; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{Controls C1 (utterance mean and mean square of the standardized noisy LPS) and "
           r"C2 (an untrained SFE) against SaDAE-MLP and the backbone of the same recipe (gain mask, dynamic "
           r"mixing, 100 epochs, dropout 0.2, 3 seeds, PESQ-NB). 95\% CI, talkers and seeds "
           r"resampled, seeds paired.}",
           r"\label{tab:s-controls}", r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{ll ccccc}", r"\toprule",
           r"Set & Noise & SaDAE $-$ backbone & C1 $-$ backbone & C2 $-$ backbone & SaDAE $-$ C1 & SaDAE $-$ C2 \\",
           r"\midrule"]
    for k, sp in enumerate(SPLITS):
        r = _try(controls3, sp)
        if r is None:
            out.append(f"{SPLIT_TEX[sp]} & all & " + " & ".join([TBD] * 5) + r" \\")
            continue
        dd, sa, cs = r
        for e in ["all"] + (sorted(dd.noise.unique()) if sp != "test_seen" else []):
            sel = (lambda f: f) if e == "all" else (lambda f, e=e: f[f.noise == e])
            pairs = [(dd, sa), (dd, cs["C1"]), (dd, cs["C2"]), (cs["C1"], sa), (cs["C2"], sa)]
            out.append(f"{SPLIT_TEX[sp] if e == 'all' else ''} & {e} & "
                       + " & ".join(_cell(gain(sel(a), sel(b), "pesq")) for a, b in pairs) + r" \\")
        if k < len(SPLITS) - 1:
            out.append(r"\midrule")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def sup_swap() -> str:
    """Table S9: the speaker-feature swap on three backbones (seed 2019), minus DDAE and minus the
    same SaDAE with its own S~."""
    piv = {}
    for name, run in SWAP_BACKBONES:
        df = pd.read_csv(RUNS / run / "eval_swap" / "scores.csv")
        piv[name] = {c: g.set_index("file").sort_index() for c, g in df.groupby("condition")}
    heads = " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for n in piv)
    rules = "".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(piv)))
    low = "; ".join(f"{n}: {why}" for n, why in SWAP_LOW_DDAE.items())
    out = [f"% generated by tools/spl_tables.py from runs/*/eval_swap/scores.csv",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{Speaker-feature swap on three backbones (improved recipe, seed 2019, TIMIT "
           r"test, PESQ-NB; MLP with dropout 0.2): SaDAE with $\tilde{S}$ from another recording minus the backbone ($-$\,backbone) "
           r"and minus the same SaDAE with its own $\tilde{S}$ ($-$\,own, which does not depend on "
           r"the backbone); 95\% talker-bootstrap CI. CNN-31$^\ast$: " + low.split(": ", 1)[1]
           + r", so its $-$\,backbone column overstates a typical seed.}",
           r"\label{tab:s-swap}", r"\footnotesize", r"\setlength{\tabcolsep}{1.6pt}",
           r"\begin{tabular}{l cc cc cc}", r"\toprule",
           r" & " + heads.replace("{CNN-31}", r"{CNN-31$^\ast$}") + r" \\", rules,
           r"Source of $\tilde{S}$ & " + " & ".join([r"$-$\,backbone", r"$-$\,own"] * len(piv)) + r" \\",
           r"\midrule"]
    for k, (c, tick) in enumerate(zip(SWAP_LABELS, SWAP_TICKS)):
        if c == SWAP_SECOND:
            out.append(r"\midrule")
        cells = []
        for p in piv.values():
            dd = p["ddae"]
            cells.append(_cell(paired_diff(p[c].pesq - dd.pesq, dd["speaker"])))
            cells.append("0" if c == "self" else _cell(paired_diff(p[c].pesq - p["self"].pesq, dd["speaker"])))
        out.append(f"{tick} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def sup_baseline() -> str:
    """A and E: the rows taken out of Table I to keep the paper at four pages."""
    splits = ("test", "test_seen", HELDOUT)
    base = RECIPES["baseline"]["runs"]
    dd = {sp: _try(seed_mean, base, "ddae", sp) for sp in splits}
    fr = {sp: _try(seed_mean, FRAME_RUNS, "spe", sp) for sp in splits}
    ed = {sp: _try(system, E_RUN, "ddae", sp) for sp in splits}
    es = {sp: _try(system, E_RUN, "spe", sp) for sp in splits}
    lines = [f"% generated by tools/spl_tables.py from runs/*/eval*/scores.csv; {TBD} = not run yet",
             r"\begin{table*}[!ht]", r"\centering",
             r"\caption{The per-frame speaker feature and the 2019 settings (Table~\ref{tab:s-diff}) "
             r"on the data of the paper. The per-frame SaDAE uses the baseline recipe and is paired "
             r"with its backbone (3 seeds); the 2019 settings use seed 2019. $\Delta$: SaDAE $-$ backbone (2019 settings: $-$ DDAE); "
             r"$^\dagger$: 95\% CI over talkers and seeds includes 0.}",
             r"\label{tab:s-baseline}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}", *MAIN_HEAD,
             r"\midrule",
             r"\multicolumn{10}{l}{\textit{Baseline recipe, per-frame $\tilde{S}$ (3 seeds)}} \\",
             main_row("Backbone", dd), main_row(r"SaDAE-MLP, per-frame $\tilde{S}$", fr), main_drow(dd, fr),
             r"\midrule",
             r"\multicolumn{10}{l}{\textit{2019 settings (seed 2019)}} \\",
             main_row("DDAE", ed), main_row("SaDAE-MLP", es), main_drow(ed, es),
             r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def sup_dropout() -> str:
    """Table S11: the dropout sweep (seed 2019) and the 3-seed pairs at dropout 0.2 and 0."""
    out = [f"% generated by tools/spl_tables.py from runs/*/eval*/scores.csv; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{Dropout of the improved recipe (gain mask, dynamic mixing, 200 epochs; PESQ-NB). "
           r"Top: the sweep, seed 2019; each network selects the dropout with the highest test score "
           r"(both: 0). Bottom: three seeds at dropout 0.2, as first run, and at 0 (Table~I of the "
           r"paper), the change from 0.2 to 0, and SaDAE against the backbone when only one of them has "
           r"dropout 0 (dropout of SaDAE, of the backbone). Last rows: the registered backbone with mapping "
           r"(dynamic mixing, 200 epochs) against the mask SaDAE, both at dropout 0.2. 95\% CI over "
           r"talkers (seed 2019) and over talkers and seeds (three seeds).}",
           r"\label{tab:s-dropout}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l l ccc}", r"\toprule",
           r"System & Dropout & Test & Seen & Held-out \\", r"\midrule",
           r"\multicolumn{5}{l}{\textit{Seed 2019}} \\"]
    sweep = {dp: {sp: (system(dr, "ddae", sp), system(sr, "spe", sp)) for sp in SPLITS}
             for dp, sr, dr in DROPOUT_SWEEP}
    for k, label in ((0, "Backbone"), (1, "SaDAE-MLP")):
        for dp in sweep:
            out.append(f"{label} & {dp} & " + " & ".join(
                f"{sweep[dp][sp][k].pesq.mean():.3f}" for sp in SPLITS) + r" \\")
    for dp in sweep:
        out.append(rf"$\Delta$ & {dp} & " + " & ".join(
            _cell(gain(*sweep[dp][sp], "pesq")) for sp in SPLITS) + r" \\")
    pairs = {sp: dropout_pairs(sp) for sp in SPLITS}
    out += [r"\midrule", r"\multicolumn{5}{l}{\textit{Three seeds}} \\"]
    for k, label in ((0, "Backbone"), (1, "SaDAE-MLP")):
        for j, dp in ((0, "0.2"), (1, "0")):
            out.append(f"{label} & {dp} & " + " & ".join(
                f"{pairs[sp][j][k].pesq.mean():.3f}" for sp in SPLITS) + r" \\")
    for j, dp in ((0, "0.2"), (1, "0")):
        out.append(rf"$\Delta$ & {dp} & " + " & ".join(
            _cell(gain(*pairs[sp][j], "pesq")) for sp in SPLITS) + r" \\")
    out += [r"\midrule", r"\multicolumn{5}{l}{\textit{Change from dropout 0.2 to 0, three seeds}} \\",
            "Backbone & & " + " & ".join(_cell(indep(pairs[sp][0][0], pairs[sp][1][0], "pesq")) for sp in SPLITS) + r" \\",
            "SaDAE-MLP & & " + " & ".join(_cell(indep(pairs[sp][0][1], pairs[sp][1][1], "pesq")) for sp in SPLITS) + r" \\",
            r"$\Delta$ & & " + " & ".join(_cell(contrast([(1, *pairs[sp][1]), (-1, *pairs[sp][0])], "pesq"))
                                         for sp in SPLITS) + r" \\",
            r"\midrule", r"\multicolumn{5}{l}{\textit{One network at dropout 0, three seeds}} \\",
            r"SaDAE $-$ backbone & 0.2, 0 & " + " & ".join(
                _cell(indep(pairs[sp][1][0], pairs[sp][0][1], "pesq")) for sp in SPLITS) + r" \\",
            r"SaDAE $-$ backbone & 0, 0.2 & " + " & ".join(
                _cell(indep(pairs[sp][0][0], pairs[sp][1][1], "pesq")) for sp in SPLITS) + r" \\"]
    mapdm = {sp: _try(seed_mean, MAPDM_E200, "ddae", sp) for sp in SPLITS}
    if all(v is not None for v in mapdm.values()):
        out += [r"\midrule", r"\multicolumn{5}{l}{\textit{Backbone with mapping, dropout 0.2, three seeds}} \\",
                "Backbone & 0.2 & " + " & ".join(f"{mapdm[sp].pesq.mean():.3f}" for sp in SPLITS) + r" \\",
                r"SaDAE $-$ backbone & 0.2, 0.2 & " + " & ".join(
                    _cell(indep(mapdm[sp], pairs[sp][0][1], "pesq")) for sp in SPLITS) + r" \\"]
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


def sup_more() -> str:
    """Table S12: numbers of Section IV of the paper that no other table
    shows: the benefit by SNR, the talkers with a positive benefit, the difference between the
    two recipes' benefits, and STOI on the held-out set."""
    snrs = (-5, 0, 5, 10)
    fr = {sp: {k: (seed_mean(r["runs"], "ddae", sp), seed_mean(r["runs"], "spe", sp))
               for k, r in RECIPES.items()} for sp in SPLITS}
    out = [f"% generated by tools/spl_tables.py from runs/*/eval*/scores.csv; {TBD} = not run yet",
           r"\begin{table*}[!ht]", r"\centering",
           r"\caption{Further results of the two recipes of Table~I of the paper (SaDAE-MLP, 3 seeds): "
           r"the PESQ-NB benefit $\Delta$ by SNR, the talkers with a positive mean $\Delta$, the "
           r"difference between the two recipes' $\Delta$ (seeds of the two recipes drawn "
           r"independently), and STOI on the held-out set. 95\% CI over talkers and seeds.}",
           r"\label{tab:s-more}", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
           r"\begin{tabular}{l l cccc}", r"\toprule",
           r"\multicolumn{6}{l}{\textit{PESQ-NB benefit $\Delta$ by SNR}} \\",
           r"Set & Recipe & " + " & ".join(f"{_tex(f'{s:+d}') if s else '0'}\\,dB" for s in snrs) + r" \\",
           r"\midrule"]
    for sp in SPLITS:
        for k in RECIPES:
            dd, sa = fr[sp][k]
            out.append((SPLIT_TEX[sp] if k == "baseline" else "") + f" & {k} & " + " & ".join(
                _cell(gain(dd[dd.snr == s], sa[sa.snr == s], "pesq")) for s in snrs) + r" \\")
    out += [r"\midrule", r" & & Test & Seen & Held-out & \\", r"\midrule"]
    for k in RECIPES:
        out.append(rf"Talkers with $\Delta>0$ & {k} & " + " & ".join(
            f"{wins(*fr[sp][k], 'pesq')}/{fr[sp][k][0].speaker.nunique()}" for sp in SPLITS) + r" & \\")
    out.append(r"$\Delta$, improved $-$ baseline & & " + " & ".join(
        _cell(contrast([(1, *fr[sp]["improved"]), (-1, *fr[sp]["baseline"])], "pesq")) for sp in SPLITS)
        + r" & \\")
    noisy = system(ORACLE, "noisy", HELDOUT)
    out += [r"\midrule", r" & & Noisy & Backbone & SaDAE & $\Delta$ \\", r"\midrule"]
    for k in RECIPES:
        dd, sa = fr[HELDOUT][k]
        out.append(rf"Held-out STOI & {k} & {noisy.stoi.mean():.3f} & {dd.stoi.mean():.3f} & "
                   rf"{sa.stoi.mean():.3f} & {_cell(gain(dd, sa, 'stoi'), 'stoi')} \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""]
    return "\n".join(out)


# Chinese labels: when tools/spl_tables_zh.py is present, the same builders also write a
# copy of each float with its captions and labels replaced by the pairs in that file;
# without it, only the English floats are written. The Chinese edition keeps the rows of
# A and E in Table I (tab_main(extra=True)) and has no tab_probe.
try:
    from spl_tables_zh import ZH
except ImportError:
    ZH = None


def zh_tex(name: str, tex: str) -> str:
    """The Chinese edition of a generated float: replace each English string, longest first."""
    for a, b in sorted(ZH[name], key=lambda ab: -len(ab[0])):
        if a not in tex:
            raise KeyError(f"zh {name}: {a!r} not found")
        tex = tex.replace(a, b)
    return tex.replace("% generated by tools/spl_tables.py", "% generated by tools/spl_tables.py "
                       "(Chinese edition)", 1)


def paper_floats_zh(latex: Path) -> List[str]:
    if ZH is None:
        return ["zh floats skipped: tools/spl_tables_zh.py not found"]
    latex.mkdir(parents=True, exist_ok=True)
    made = []
    for name, build in (("tab_main", lambda: tab_main(extra=True)), ("tab_recipe", tab_recipe),
                        ("tab_backbone", tab_backbone), ("fig_swap", fig_swap_float),
                        ("sup_env", sup_env), ("sup_seeds", sup_seeds), ("sup_adjacent", sup_adjacent),
                        ("sup_fig_ddae", sup_fig_ddae), ("sup_gender", sup_gender),
                        ("sup_controls", sup_controls), ("sup_swap", sup_swap),
                        ("sup_baseline", sup_baseline), ("sup_dropout", sup_dropout),
                        ("sup_more", sup_more)):
        try:
            (latex / f"{name}.tex").write_text(zh_tex(name, build()), encoding="utf-8")
            made.append(f"{latex.as_posix()}/{name}.tex")
        except (FileNotFoundError, KeyError, ValueError) as e:
            made.append(f"zh {name} failed: {type(e).__name__}: {e}")
    return made


def paper_floats(latex: Path) -> List[str]:
    latex.mkdir(parents=True, exist_ok=True)
    made = []
    for name, build in (("tab_main", tab_main), ("tab_recipe", tab_recipe),
                        ("tab_backbone", tab_backbone), ("tab_probe", tab_probe),
                        ("fig_swap", fig_swap_float), ("sup_env", sup_env), ("sup_seeds", sup_seeds),
                        ("sup_adjacent", sup_adjacent), ("sup_fig_ddae", sup_fig_ddae),
                        ("sup_gender", sup_gender), ("sup_controls", sup_controls),
                        ("sup_swap", sup_swap), ("sup_baseline", sup_baseline),
                        ("sup_dropout", sup_dropout), ("sup_more", sup_more)):
        try:
            (latex / f"{name}.tex").write_text(build(), encoding="utf-8")
            made.append(f"{latex.as_posix()}/{name}.tex")
        except (FileNotFoundError, KeyError, ValueError) as e:
            made.append(f"{name} failed: {type(e).__name__}: {e}")
    return made


def check_rescoring() -> List[str]:
    """Each re-scored copy (kudio 3.9, CPU) against the run it was copied from."""
    md = ["### Re-scoring check (original vs. copy)\n",
          "Every score in the paper comes from kudio 3.9. Runs scored before "
          "the upgrade (2026-10-19 14:44; kudio 3.7.0, or 3.7.1 for "
          "is27_res5do00_e100) were re-scored in copies (`runs/is27_wb_*`, see SOURCE.txt). "
          "kudio 3.7.0 and 3.9.0 give bit-identical mixtures and features; 3.8.0 changed "
          "`STFT.inverse` for the last `len(y) % hop` samples. Most originals were also enhanced on "
          "the GPU and the copies on the CPU; PESQ's time alignment is discontinuous on a few "
          "low-quality files, so single files can move while the means agree.\n",
          "| copy | original | system | split | metric | mean (orig.) | mean (copy) | mean diff "
          "| max per-file diff |", "|---|---|---|---|---|---|---|---|---|"]
    pairs = [("is27_wb_v5_s2019", "v5_spe_wdls", "spe"), ("is27_wb_v5_s2019", "v5", "ddae"),
             ("is27_wb_v5_s2020", "v5_spe_wdls_s2", "spe"), ("is27_wb_v5_s2020", "v5_ddae_s2", "ddae"),
             ("is27_wb_v5_s2021", "v5_spe_wdls_s3", "spe"), ("is27_wb_v5_s2021", "v5_ddae_s3", "ddae"),
             ("is27_wb_v7_e200", "v7_e200", "spe"), ("is27_wb_v7_e200", "v7_e200", "ddae"),
             ("is27_wb_v7_e100", "v7_e100", "spe"), ("is27_wb_v7_e100", "v7_e100", "ddae"),
             ("is27_wb_v7_s2020", "is27_v7_s2020", "spe"), ("is27_wb_v7_s2020", "is27_v7_s2020", "ddae"),
             ("is27_wb_v7_s2021", "is27_v7_s2021", "spe"), ("is27_wb_v7_s2021", "is27_v7_s2021", "ddae"),
             ("is27_wb_res5do00_e100", "is27_res5do00_e100", "spe"),
             ("is27_wb_res5do00_e100", "is27_res5do00_e100", "ddae"),
             ("is27_wb_v7_w3072_e100", "v7_w3072_e100", "spe"),
             ("is27_wb_v7_w3072_e100", "v7_w3072_e100", "ddae")]
    worst: Dict[str, Tuple[float, float]] = {}
    for copy, orig, kind in pairs:
        for split in ("test", "test_seen"):
            try:
                a, b = system(orig, kind, split), system(copy, kind, split)
            except (FileNotFoundError, ValueError) as e:
                md.append(f"| {copy} | {orig} | {kind} | {split} | missing ({type(e).__name__}) "
                          "| | | | |")
                continue
            for m in METRICS:
                if m not in a or m not in b or a[m].isna().any() or b[m].isna().any():
                    continue
                d = b[m] - a[m]
                md.append(f"| {copy} | {orig} | {kind} | {split} | {HEAD[m]} | {a[m].mean():.4f} | "
                          f"{b[m].mean():.4f} | {d.mean():+.1e} | {d.abs().max():.1e} |")
                w = worst.get(m, (0.0, 0.0))
                worst[m] = (max(w[0], abs(d.mean())), max(w[1], d.abs().max()))
    md += [""]
    try:     # the speaker-feature swap: old (v7_e200, kudio 3.7.0) against the copy
        old = pd.read_csv(RUNS / "v7_e200" / "eval_swap" / "scores.csv")
        new = pd.read_csv(RUNS / SWAP_COPY / "eval_swap" / "scores.csv")
        md += [f"Swap (v7_e200 vs {SWAP_COPY}, test, PESQ-NB gain over backbone per condition):", ""]
        go, gn = {}, {}
        for df, g in ((old, go), (new, gn)):
            piv = {c: x.set_index("file").sort_index() for c, x in df.groupby("condition")}
            for c in SWAP_LABELS:
                if c in piv:
                    g[c] = piv[c].pesq - piv["ddae"].pesq
        for c in (c for c in SWAP_LABELS if c in go and c in gn):
            d = gn[c] - go[c]
            md.append(f"- {c}: {go[c].mean():+.4f} vs {gn[c].mean():+.4f} (mean diff {d.mean():+.1e}, "
                      f"max per-file {d.abs().max():.1e})")
        md.append("")
    except (FileNotFoundError, KeyError) as e:
        md += [f"Swap comparison: not available yet ({type(e).__name__}: {e})", ""]
    md += ["Largest differences over all pairs (|mean diff|, max per-file |diff|): " + "; ".join(
        f"{HEAD[m]} {v[0]:.1e}, {v[1]:.1e}" for m, v in worst.items()), ""]
    return md


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="paper/sadae_spl")
    ap.add_argument("--latex", help="where the paper floats go (default <out>/generated)")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = ["# SaDAE paper: results ledger\n",
          "Generated by `py -3.10 tools/spl_tables.py`; do not edit by hand. TIMIT core test "
          "(24 unseen talkers); `test` = unseen noises (DEMAND metro/street/cafeteria, NOISEX "
          "babble), `test_seen` = three training noises; SNR -5/0/5/10 dB. Gains: SaDAE - backbone, "
          "95% CI from a bootstrap over talkers and seeds (one-seed rows: talkers only; the "
          "talker-only intervals of multi-seed rows are listed under Further analyses).\n"]
    for name, build in (("main_test", lambda: table_main("test")),
                        ("main_test_seen", lambda: table_main("test_seen")),
                        ("main_heldout", lambda: table_main(HELDOUT)),
                        ("t7", table_t7), ("backbone", table_backbone), ("swap", table_swap),
                        ("probe", table_probe),
                        ("controls, 3 seeds", lambda: (table_controls3(), [])),
                        ("controls", lambda: (table_controls(), [])),
                        ("E", lambda: (table_e(), [])),
                        ("frame", lambda: (table_frame(), [])),
                        ("swap by backbone", lambda: (swap_backbones(), []))):
        try:
            m, _ = build()
        except (FileNotFoundError, ValueError, KeyError) as e:
            md += [f"### {name}: not available yet ({type(e).__name__}: {e})", ""]
            continue
        md += m
    try:
        md += by_snr("test") + by_snr("test_seen")
    except (FileNotFoundError, ValueError) as e:
        md += [f"### by SNR: not available yet ({e})", ""]
    md += ["## Further analyses\n"]
    for name, build in (("intervals", ci_comparison), ("per seed", seed_table),
                        ("adjacent backbones", adjacent_backbones), ("environments", environments),
                        ("mask effect", mask_effect), ("dropout", dropout_effect)):
        try:
            md += build()
        except (FileNotFoundError, ValueError, KeyError) as e:
            md += [f"### {name}: not available yet ({type(e).__name__}: {e})", ""]
    md += check_rescoring()
    latex = Path(args.latex) if args.latex else out / "generated"
    made = paper_floats(latex) + paper_floats_zh(latex / "zh")
    md += ["### Paper floats\n"] + [f"- {m}" for m in made] + [""]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
