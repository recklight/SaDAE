"""Speaker-feature extractors for the training controls C1 and C2 (no training needed).

    python tools/control_sfe.py

Writes two stand-ins for ``runs/sfe5_wd05_ls10/sfe.pt``, the SFE every SaDAE-MLP
borrows, each with that run's standardizer so ``train.sfe_from`` accepts it:

``runs/is27_ctx_sfe/sfe.pt``  C1, kind ``ctx`` (``sadae.models.ContextFeatures``): the
                              pooled feature is the mean and mean square of the
                              utterance's standardised noisy log-power spectrum
                              (514 values), no speaker labels
``runs/is27_rnd_sfe/sfe.pt``  C2, an SFE of the same shape, randomly initialised
                              as ``train sfe`` would (N(0, 0.05), seed 2019) and
                              never trained: random ReLU features of the window.
                              Its last hidden layer is scaled (ReLU layers are
                              positively homogeneous) so that the pooled feature
                              has the trained SFE's RMS on 50 training mixtures;
                              unscaled it is about 4 times larger

A SaDAE trained with ``--set train.sfe_from=is27_ctx_sfe`` (or ``is27_rnd_sfe``)
is then the control; it is evaluated with the same ``--set``. The capacity
control C3 needs no new run: ``v7_w3072_e100`` is a DDAE with twice the SaDAE's
parameters. Run from the repository root.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import kudio
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sadae.config import load_config  # noqa: E402
from sadae.features import logspec, make_stft  # noqa: E402
from sadae.models import SFE, ContextFeatures, init_normal_  # noqa: E402
from sadae.speaker import pool, speech_weight  # noqa: E402

RUNS = Path("runs")
SOURCE = "sfe5_wd05_ls10"


def save(run: str, kind: str, model, note: str, ref: dict) -> None:
    d = RUNS / run
    d.mkdir(parents=True, exist_ok=True)
    out = d / "sfe.pt"
    if out.exists():
        print(f"{out} exists, kept")
        return
    torch.save({"kind": kind, "hparams": model.hparams, "state_dict": model.state_dict(),
                "epoch": 0, "metrics": {}, "config": ref["config"]}, out)
    shutil.copyfile(RUNS / SOURCE / "standardizer.npz", d / "standardizer.npz")
    (d / "SOURCE.txt").write_text(note + "\n", encoding="utf-8")
    print(f"wrote {out}: {note}")


@torch.no_grad()
def pooled_rms(models, n: int = 50):
    """RMS of the pooled feature of each model over the first *n* training mixtures."""
    cfg = load_config("configs/v7.yaml", name="is27_rnd_sfe")
    std = kudio.Standardizer.load(RUNS / SOURCE / "standardizer.npz")
    stft = make_stft(cfg)
    pairs = kudio.load_manifest(cfg.path("work") / "manifests" / "train.json")[:n]
    sq = [0.0] * len(models)
    for p in pairs:
        z = std.transform(logspec(stft, kudio.file_load(p.noisy)[0]))
        x = torch.from_numpy(kudio.stack_context(z, cfg.features.context, pad="edge"))
        for k, m in enumerate(models):
            e, logits = m.features(x)
            sq[k] += float((pool(e, speech_weight(logits))[0] ** 2).mean())
    return [(v / len(pairs)) ** 0.5 for v in sq]


def main() -> int:
    ref = torch.load(RUNS / SOURCE / "sfe.pt", map_location="cpu", weights_only=False)
    hp = ref["hparams"]
    bins = 257
    save("is27_ctx_sfe", "ctx", ContextFeatures(hp["in_dim"], bins),
         "C1: utterance mean and mean square of the standardised noisy LPS "
         f"(tools/control_sfe.py; standardizer from runs/{SOURCE})", ref)
    torch.manual_seed(2019)
    rnd = SFE(hp["in_dim"], hp["n_classes"], hp["hidden"], hp["dropout"])
    init_normal_(rnd, ref["config"]["model"]["init_std"])
    rnd.eval()
    trained = SFE(**hp)
    trained.load_state_dict(ref["state_dict"])
    trained.eval()
    want, got = pooled_rms([trained, rnd])
    last = [m for m in rnd.body if isinstance(m, torch.nn.Linear)][-1]
    last.weight.data.mul_(want / got)
    last.bias.data.mul_(want / got)
    check = pooled_rms([rnd])[0]
    save("is27_rnd_sfe", "sfe", rnd,
         f"C2: untrained SFE shaped like runs/{SOURCE} (N(0, "
         f"{ref['config']['model']['init_std']}), seed 2019), last hidden layer scaled by "
         f"{want / got:.4f} so the pooled RMS on 50 training mixtures is the trained SFE's "
         f"({want:.4f}; now {check:.4f}); tools/control_sfe.py", ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
