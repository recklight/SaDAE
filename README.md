# SaDAE: speaker-aware deep denoising autoencoder (PyTorch)

A PyTorch implementation and analysis of SaDAE, the speaker-aware deep denoising
autoencoder [1]. A speaker-feature extractor (SFE) computes a speaker feature from the
noisy input itself, without enrollment, and a denoising network conditioned on that
feature enhances the log-power spectrum (LPS).

The original 2019 implementation (MATLAB + Keras) is at
<https://github.com/recklight/SaDAE-matlab>. This repository re-implements SaDAE with
public noise corpora, matched controls without the speaker feature, several seeds, and talker-level bootstrap
confidence intervals. It also adds stronger training recipes and backbones, a held-out
test set, and the analyses of the paper [2].

## Papers

- [1] F.-K. Chuang, S.-S. Wang, J.-w. Hung, Y. Tsao, and S.-H. Fang, "Speaker-aware deep
  denoising autoencoder with embedded speaker identity for speech enhancement," in
  *Proc. Interspeech*, 2019, pp. 3173–3177.
  doi:[10.21437/Interspeech.2019-2108](https://doi.org/10.21437/Interspeech.2019-2108)
- [2] F.-K. Chuang, "Revisiting the speaker-aware deep denoising autoencoder:
  contributions of the training recipe and the embedded speaker feature"
  ([PDF](paper/sadae.pdf); supplementary material: [PDF](paper/sadae-supplement.pdf);
  DOI: [10.5281/zenodo.25459538](https://doi.org/10.5281/zenodo.25459538)).

## Method

1. **Features.** 16 kHz audio, 512-sample Hamming frames with a 256-sample shift
   (32 / 16 ms), and the 257-bin log10 power spectrum. The input is the centre frame plus
   five frames on each side (2,827 values), standardized with training-set statistics.
2. **SFE.** Three hidden layers of 1,024 ReLU units, followed by a softmax over the 462
   TIMIT training talkers plus a non-speech class. The last hidden layer is the speaker
   feature. It is averaged over the utterance, weighted by the speech-presence
   probability 1 − p(non-speech) (`model.speaker_pooling: utterance`; the 2019 paper used
   the per-frame output, `frame`). The SFE is trained first and then frozen.
3. **Denoising network.** SaDAE-MLP has five hidden layers of 2,048 units, and the
   speaker feature is concatenated after the second. The backbone, the same network
   without the speaker feature, serves as the control. The output is either the clean LPS (`model.output:
   mapping`, as in 2019) or a gain mask added to the noisy centre frame (`mask`: log10 of
   a sigmoid power mask, at most 0 dB).
4. **Reconstruction.** The enhanced LPS is converted to a magnitude spectrum, combined
   with the noisy phase, and inverted by the ISTFT.

**Naming.** The network without the speaker feature is called the backbone (MLP for
SaDAE-MLP, ResMLP for SaDAE-ResMLP, and so on); Δ = SaDAE − backbone. The command
`train ddae`, the checkpoint `ddae.pt`, and the system `ddae` in `scores.csv` train and
score this backbone. The names come from the DDAE (deep denoising autoencoder) baseline of
the 2019 paper and are kept so that the runs listed in `tools/spl_runs.md` stay valid; in
paper [2], DDAE refers only to that fixed network (Lu et al., 2013) and to the 2019
baseline.

The backbones of the paper replace the sigmoid MLP with the following:

| Name | Network | Configuration |
|---|---|---|
| SaDAE-MLP | 5 × 2,048 sigmoid; dropout 0.2, or 0 in the improved recipe of Table I | `configs/v5.yaml`, `configs/v7.yaml` |
| SaDAE-ResMLP | 5 × 2,048 ReLU, pre-norm residual blocks, layer normalization | `configs/v8_res5.yaml` |
| SaDAE-CNN | ResMLP after 1-D convolutions along frequency (11 or 31 input frames) | `configs/v8_res5.yaml` + `--set model.frontend=conv` |
| SaDAE-CRN | the CNN front end and a 2-layer bidirectional LSTM over the utterance | `configs/v8.yaml` |

The repository also contains a port of MP-SENet (`sadae/mpsenet.py` and
`sadae/wave_train.py`, MIT License, see NOTICE) with waveform training on
VoiceBank+DEMAND (`train mpsenet`), and the composite measures CSIG, CBAK, COVL, and SSNR
(`sadae/composite.py`).

## Code layout

| Path | Contents |
|---|---|
| `sadae/prepare.py`, `noise.py`, `timit.py`, `heldout.py`, `tsi.py`, `vbd.py` | noisy corpora: TIMIT mixtures, the held-out set `test_libri`, the competing-talker set `test_tsi`, VoiceBank+DEMAND |
| `sadae/features.py`, `data.py`, `mixer.py`, `augment.py` | LPS features, SFE labels, GPU-resident frames, and dynamic mixing on the GPU |
| `sadae/models.py`, `speaker.py`, `train.py` | the SFE, the denoising networks, speaker pooling, and two-stage training |
| `sadae/enhance.py`, `evaluate.py`, `metrics.py`, `composite.py`, `stats.py` | enhancement, scoring, and paired statistics with a talker bootstrap |
| `sadae/swap.py`, `probe.py`, `oracle.py`, `sfe_eval.py` | analyses: swapping the speaker feature, linear probes, oracle bounds, SFE quality |
| `sadae/mpsenet.py`, `wave_train.py` | MP-SENet and waveform-segment training |
| `configs/` | one YAML file per configuration; each file starts with a description |
| `tools/spl_tables.py` | the tables and figures of the paper [2], computed from `runs/*/eval*/scores.csv` |
| `tools/control_sfe.py` | the stand-in feature extractors of the controls C1 and C2 |
| `tools/spl_runs.md` | every run that `tools/spl_tables.py` reads, with the commands that trained and scored it |
| `tests/` | unit tests (`unittest`; no corpus needed) |

Audio I/O, the STFT, mixing, voice activity detection, and the metrics use
[kudio](https://github.com/recklight/Kudio), the author's audio toolkit.

## Install

```bash
pip install -r requirements.txt
```

- Python 3.10 or later. `requirements.txt` pins the tested versions: Windows 11,
  CPython 3.10.11, and PyTorch 2.6.0 with CUDA 12.4. On other platforms, replace the
  torch line with the wheel for your CUDA or CPU build.
- All scores were computed with kudio 3.9.0. kudio 3.8.0 changed the last samples of
  the inverse STFT, so earlier versions do not reproduce the scores exactly.
- `pesq` has no Windows wheel on PyPI and is built from source, which needs the MSVC
  C++ build tools.
- Training keeps all training frames on the GPU. The experiments ran on one 12 GB GPU
  (RTX A2000).

## Data (not distributed)

| Corpus | Use | License |
|---|---|---|
| TIMIT (LDC93S1) | clean speech: 462 training talkers (SI + SX), the 24-talker core test | LDC |
| MUSAN, noise part | training noise; three files also form `test_seen` | public domain / CC BY 3.0 |
| DEMAND, channel 1 | test noise (metro, street, cafeteria); held-out noise (station, square, meeting, kitchen) | CC BY 4.0 |
| NOISEX-92 babble | test noise | not stated |
| LibriSpeech test-clean | clean speech of the held-out set (40 talkers) | CC BY 4.0 |
| VoiceBank+DEMAND, 28 talkers | optional benchmark (`configs/vbd.yaml`) | CC BY 4.0 |

Sources, checksums, and the expected layout under `data/` are in
[`docs/data.md`](docs/data.md). Trained models are not released.

## Usage

Options go before the command: `--config FILE` (default `configs/v7.yaml`),
`--run NAME` (output in `runs/NAME/`, default the configuration's name), and
`--set key=value` (override one setting; repeatable).

```bash
python -m sadae --config configs/v5.yaml prepare      # noisy training and test sets
python -m sadae --config configs/v5.yaml features     # LPS frames, SFE labels, standardizer
```

The SFE of the paper (weight decay 0.05, label smoothing 0.1). Every SaDAE-MLP
borrows it through `train.sfe_from`:

```bash
python -m sadae --config configs/v5.yaml --run sfe5_wd05_ls10 --set train.sfe_weight_decay=0.05 --set train.sfe_label_smoothing=0.1 train sfe
python -m sadae --config configs/v5.yaml --run sfe5_wd05_ls10 sfe-eval
```

The two recipes, each with its backbone:

```bash
# 2019 recipe: mapping output, fixed mixtures, 50 epochs
python -m sadae --config configs/v5.yaml --run v5_spe_wdls --set train.sfe_from=sfe5_wd05_ls10 train spe
python -m sadae --config configs/v5.yaml --run v5 train ddae
# improved recipe as in Table I: gain mask, dynamic mixing, 200 epochs, dropout 0 in both
# networks (about 3.4 h and 3.1 h on an RTX A2000)
python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 train spe
python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2019 train ddae
```

The dropout 0.2 of `configs/v7.yaml` is the setting of the paper's Table II, Fig. 2, and
the controls; there one run holds both networks (`--run v7_e200 train spe`, then
`train ddae`).

Evaluation writes per-file scores to `runs/<run>/eval*/scores.csv` and a summary to
`summary.md` beside it:

```bash
python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 evaluate noisy spe                    # test: unseen noises
python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 evaluate noisy spe --split test_seen  # training noises
python -m sadae --config configs/v7.yaml prepare --splits test_libri                                                           # held-out set, once
python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 evaluate spe --split test_libri
```

Analyses of a trained run:

```bash
python -m sadae --config configs/v7.yaml --run v7_e200 speaker-swap   # replace the speaker feature at inference
python -m sadae --config configs/v7.yaml --run v7_e200 probe          # linear probes of the speaker feature
python -m sadae --config configs/v7.yaml --run oracle evaluate noisy oracle_mask oracle_lps
```

Seeds: `--set train.seed=2020`. The backbones of the paper use `configs/v8_res5.yaml`
or `configs/v8.yaml` with `--set model.dropout=0.0`; the 31-frame front end adds
`--set model.frontend=conv --set model.context_past=15 --set model.context_future=15`.
The tables and figures of the paper are written by
`python tools/spl_tables.py --out <dir>` from the scores of the runs it names; every one
of those runs, with its commands, is listed in [`tools/spl_runs.md`](tools/spl_runs.md).

## Configurations

| File | Contents |
|---|---|
| `configs/v5.yaml` | public noise corpora; the 2019 recipe (mapping output, fixed mixtures, 50 epochs) |
| `configs/v5_2019.yaml` | the networks and training of the 2019 paper and code on the data of `v5.yaml` |
| `configs/v7.yaml` | the improved recipe (gain mask, dynamic mixing, 200 epochs; dropout 0.2, Table I uses 0); the default |
| `configs/v8_res5.yaml` | SaDAE-ResMLP (and SaDAE-CNN with `model.frontend=conv`), 100 epochs |
| `configs/v8.yaml` | SaDAE-CRN, 100 epochs |
| `configs/vbd.yaml` | VoiceBank+DEMAND with SaDAE-ResMLP |

## Results

Table I of the paper [2]: SaDAE-MLP and its backbone, PESQ (narrow-band, raw P.862
score), the mean of three seeds. Δ = SaDAE − backbone, with a 95% confidence interval from a
bootstrap over talkers and seeds. Test: the TIMIT core test (24 talkers) with four unseen
noises; seen: the same talkers with three training noises; held-out: LibriSpeech
test-clean (40 talkers) with four unused DEMAND environments, scored once per system.

| Set | Noisy | Baseline backbone | Baseline SaDAE | Baseline Δ | Improved backbone | Improved SaDAE | Improved Δ |
|---|---|---|---|---|---|---|---|
| test | 2.247 | 2.568 | 2.583 | +0.015 [+0.007, +0.024] | 2.708 | 2.742 | +0.034 [+0.024, +0.043] |
| seen | 2.003 | 2.691 | 2.700 | +0.008 [−0.004, +0.020] | 2.952 | 2.927 | −0.024 [−0.034, −0.015] |
| held-out | 2.398 | 2.393 | 2.439 | +0.046 [+0.029, +0.063] | 2.515 | 2.574 | +0.059 [+0.036, +0.080] |

On the held-out set, the benefit comes almost entirely from one environment (kitchen).
The other results of the paper (wide-band PESQ, STOI, ESTOI, SI-SDR, the controls, the
backbones) are written by `tools/spl_tables.py` to `results.md` in its output folder.

## Tests

```bash
python -m unittest discover -s tests -t .
```

Tests that need TIMIT are skipped when it is not present.

## License

Apache License 2.0 (see `LICENSE`). Third-party notices, including the MIT notice of
MP-SENet, are in `NOTICE` and `LICENSES/`. **Patent notice:** Taiwan patent TWI749547 is
described in `NOTICE`.

The paper and the supplementary material in `paper/` are licensed under CC BY 4.0
(<https://creativecommons.org/licenses/by/4.0/>).

## Citation

Please cite [1] for the method and [2] for this implementation and its analyses.

```bibtex
@misc{chuang2026sadae,
  author       = {Fu-Kai Chuang},
  title        = {Revisiting the Speaker-Aware Deep Denoising Autoencoder: Contributions of the Training Recipe and the Embedded Speaker Feature},
  year         = {2026},
  howpublished = {\url{https://github.com/recklight/SaDAE}},
  note         = {v1.0},
  doi          = {10.5281/zenodo.25459538}
}
```

## Acknowledgment

The code and documentation of this repository were written with Claude Opus 5.5
(Anthropic), a large language model, through Claude Code. The same model ran the
experiments and the statistical analysis of the paper [2]. SaDAE itself [1] is earlier
work of the author and colleagues. The author reviewed all content and takes full
responsibility for it.
