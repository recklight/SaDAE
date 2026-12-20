# Runs of the paper

Every number of the paper [2] is computed by `tools/spl_tables.py` from the per-file scores
`runs/<run>/eval/scores.csv` (test: unseen noises), `eval_test_seen/scores.csv` (seen noises),
and `eval_test_libri/scores.csv` (the held-out set) of the runs below. The run names are the
ones `tools/spl_tables.py` reads. Each command follows `python -m sadae` and runs from the
repository root.

Before the runs:

```bash
python -m sadae --config configs/v5.yaml prepare
python -m sadae --config configs/v5.yaml prepare --splits test_libri
python -m sadae --config configs/v5.yaml features
python -m sadae --config configs/v5.yaml --run sfe5_wd05_ls10 --set train.sfe_weight_decay=0.05 --set train.sfe_label_smoothing=0.1 train sfe
python tools/control_sfe.py        # the feature extractors of the controls C1 and C2
```

- `train ddae` trains the backbone, the same network without the speaker feature, and
  `ddae.pt` and the system `ddae` in `scores.csv` are its checkpoint and scores. The names
  come from the DDAE baseline of the 2019 paper and are kept so that the runs stay valid.
- The SFE `sfe5_wd05_ls10` is shared by every SaDAE-MLP through `train.sfe_from`; the
  backbones of Table III and `configs/v7.yaml` set it already.
- Runs whose names start with `is27_wb_` are rescoring copies: the checkpoints and the
  standardizer of the named run were copied into a new run folder and scored there with
  kudio 3.9.0, so that every score of the paper comes from the same kudio version.
- Some runs were trained before their commands were logged. Their commands
  below match the configuration stored in each checkpoint (`config` in `spe.pt` or
  `ddae.pt`).
- Scores on the GPU can differ by about 2e-4 PESQ between two runs of the same checkpoint;
  the scores of the paper were computed on the CPU (`CUDA_VISIBLE_DEVICES=-1`).

## Table I, baseline recipe

- `is27_wb_v5_s2019` (scores: test, test_seen, test_libri). Rescoring copy for WB-PESQ/ESTOI (2026-10-27): spe.pt <- runs/v5_spe_wdls/spe.pt, ddae.pt <- runs/v5/ddae.pt; the original eval/ is untouched.

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls --set train.sfe_from=sfe5_wd05_ls10 train spe
  python -m sadae --config configs/v5.yaml --run v5 train ddae
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2019 evaluate ddae spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2019 evaluate ddae spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2019 evaluate ddae spe --split test_libri
  ```

- `is27_wb_v5_s2020` (scores: test, test_seen, test_libri). Rescoring copy for WB-PESQ/ESTOI (2026-10-27): spe.pt <- runs/v5_spe_wdls_s2/spe.pt, ddae.pt <- runs/v5_ddae_s2/ddae.pt; the original eval/ is untouched.

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s2 --set train.sfe_from=sfe5_wd05_ls10 --set train.seed=2020 train spe
  python -m sadae --config configs/v5.yaml --run v5_ddae_s2 --set train.seed=2020 train ddae
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2020 evaluate ddae spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2020 evaluate ddae spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2020 evaluate ddae spe --split test_libri
  ```

- `is27_wb_v5_s2021` (scores: test, test_seen, test_libri). Rescoring copy for WB-PESQ/ESTOI (2026-10-27): spe.pt <- runs/v5_spe_wdls_s3/spe.pt, ddae.pt <- runs/v5_ddae_s3/ddae.pt; the original eval/ is untouched.

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s3 --set train.sfe_from=sfe5_wd05_ls10 --set train.seed=2021 train spe
  python -m sadae --config configs/v5.yaml --run v5_ddae_s3 --set train.seed=2021 train ddae
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2021 evaluate ddae spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2021 evaluate ddae spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --run is27_wb_v5_s2021 evaluate ddae spe --split test_libri
  ```

- `v5_spe_wdls` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls --set train.sfe_from=sfe5_wd05_ls10 train spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe --split test_seen
  ```

- `v5` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5 train ddae
  python -m sadae --config configs/v5.yaml --run v5 evaluate noisy ddae
  python -m sadae --config configs/v5.yaml --run v5 evaluate noisy ddae --split test_seen
  ```

- `v5_spe_wdls_s2` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s2 --set train.sfe_from=sfe5_wd05_ls10 --set train.seed=2020 train spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s2 --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s2 --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe --split test_seen
  ```

- `v5_ddae_s2` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_ddae_s2 --set train.seed=2020 train ddae
  python -m sadae --config configs/v5.yaml --run v5_ddae_s2 evaluate noisy ddae
  python -m sadae --config configs/v5.yaml --run v5_ddae_s2 evaluate noisy ddae --split test_seen
  ```

- `v5_spe_wdls_s3` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s3 --set train.sfe_from=sfe5_wd05_ls10 --set train.seed=2021 train spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s3 --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe
  python -m sadae --config configs/v5.yaml --run v5_spe_wdls_s3 --set train.sfe_from=sfe5_wd05_ls10 evaluate noisy spe --split test_seen
  ```

- `v5_ddae_s3` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v5.yaml --run v5_ddae_s3 --set train.seed=2021 train ddae
  python -m sadae --config configs/v5.yaml --run v5_ddae_s3 evaluate noisy ddae
  python -m sadae --config configs/v5.yaml --run v5_ddae_s3 evaluate noisy ddae --split test_seen
  ```

## Table I, improved recipe

- `pap_spe_do00_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 --set train.seed=2019 evaluate noisy spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 --set train.seed=2019 evaluate noisy spe --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2019 --set train.seed=2019 evaluate spe --split test_libri
  ```

- `pap_ddae_do00_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2019 --set train.seed=2019 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2019 --set train.seed=2019 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2019 --set train.seed=2019 evaluate ddae --split test_libri
  ```

- `pap_spe_do00_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2020 --set train.seed=2020 evaluate noisy spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2020 --set train.seed=2020 evaluate noisy spe --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2020 --set train.seed=2020 evaluate spe --split test_libri
  ```

- `pap_ddae_do00_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2020 --set train.seed=2020 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2020 --set train.seed=2020 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2020 --set train.seed=2020 evaluate ddae --split test_libri
  ```

- `pap_spe_do00_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2021 --set train.seed=2021 evaluate noisy spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2021 --set train.seed=2021 evaluate noisy spe --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_spe_do00_s2021 --set train.seed=2021 evaluate spe --split test_libri
  ```

- `pap_ddae_do00_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2021 --set train.seed=2021 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2021 --set train.seed=2021 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.0 --run pap_ddae_do00_s2021 --set train.seed=2021 evaluate ddae --split test_libri
  ```

## Improved recipe at dropout 0.2 (Table II, Fig. 2, controls)

- `is27_wb_v7_e200` (scores: test, test_seen, test_libri). Rescoring copy for WB-PESQ/ESTOI (2026-10-27): spe.pt <- runs/v7_e200/spe.pt, ddae.pt <- runs/v7_e200/ddae.pt; the original eval/ is untouched.

  ```bash
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e200 evaluate ddae spe
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e200 evaluate ddae spe --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e200 evaluate ddae spe --split test_libri
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e200 speaker-swap
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e200 probe
  ```

- `is27_wb_v7_s2020` (scores: test, test_seen, test_libri). Rescoring copy with kudio 3.9.0 (2026-10-27): spe.pt, ddae.pt, standardizer.npz <- runs/is27_v7_s2020/. The original eval*/ of is27_v7_s2020 (kudio 3.7.0) are untouched. eval_test_libri/ copied from runs/is27_v7_s2020/ (scored with kudio 3.9.0 on 2026-10-27; the held-out set is scored once).

  ```bash
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_s2020 evaluate
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_s2020 evaluate --split test_seen
  ```

- `is27_wb_v7_s2021` (scores: test, test_seen, test_libri). Rescoring copy with kudio 3.9.0 (2026-10-27): spe.pt, ddae.pt, standardizer.npz <- runs/is27_v7_s2021/. The original eval*/ of is27_v7_s2021 (kudio 3.7.0) are untouched. eval_test_libri/ copied from runs/is27_v7_s2021/ (scored with kudio 3.9.0 on 2026-10-27; the held-out set is scored once).

  ```bash
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_s2021 evaluate
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_s2021 evaluate --split test_seen
  ```

## Dropout of the improved recipe (Table S11)

- `is27_wb_v7_e200`: see above.

- `pap_spe_do10_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_spe_do10_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_spe_do10_s2019 --set train.seed=2019 evaluate noisy spe
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_spe_do10_s2019 --set train.seed=2019 evaluate noisy spe --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_spe_do10_s2019 --set train.seed=2019 evaluate spe --split test_libri
  ```

- `pap_ddae_do10_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_ddae_do10_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_ddae_do10_s2019 --set train.seed=2019 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_ddae_do10_s2019 --set train.seed=2019 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.dropout=0.1 --run pap_ddae_do10_s2019 --set train.seed=2019 evaluate ddae --split test_libri
  ```

- `pap_spe_do00_s2019`: see above.

- `pap_ddae_do00_s2019`: see above.

## Mapping output with dynamic mixing, 200 epochs (Table S11)

- `pap_mapdm_e200_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2019 --set train.seed=2019 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2019 --set train.seed=2019 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2019 --set train.seed=2019 evaluate ddae --split test_libri
  ```

- `pap_mapdm_e200_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2020 --set train.seed=2020 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2020 --set train.seed=2020 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2020 --set train.seed=2020 evaluate ddae --split test_libri
  ```

- `pap_mapdm_e200_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2021 --set train.seed=2021 evaluate noisy ddae
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2021 --set train.seed=2021 evaluate noisy ddae --split test_seen
  python -m sadae --config configs/v7.yaml --set model.output=mapping --run pap_mapdm_e200_s2021 --set train.seed=2021 evaluate ddae --split test_libri
  ```

## Oracle bounds (Section S-XI)

- `is27_oracle` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --run is27_oracle evaluate noisy oracle_mask oracle_lps
  python -m sadae --config configs/v7.yaml --run is27_oracle evaluate noisy oracle_mask oracle_lps --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_oracle evaluate noisy oracle_mask oracle_lps --split test_libri
  ```

## Output form x mixing at 100 epochs (Table II)

- `is27_t7mlp_mapfix` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapfix --set model.output=mapping --set train.dae_dynamic_mix=false train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapfix --set model.output=mapping --set train.dae_dynamic_mix=false train ddae
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapfix --set model.output=mapping --set train.dae_dynamic_mix=false evaluate
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapfix --set model.output=mapping --set train.dae_dynamic_mix=false evaluate --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_t7mlp_mapfix evaluate ddae spe --split test_libri
  ```

- `is27_t7mlp_mapdm` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapdm --set model.output=mapping train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapdm --set model.output=mapping train ddae
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapdm --set model.output=mapping evaluate
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_mapdm --set model.output=mapping evaluate --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_t7mlp_mapdm evaluate ddae spe --split test_libri
  ```

- `is27_t7mlp_maskfix` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_maskfix --set train.dae_dynamic_mix=false train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_maskfix --set train.dae_dynamic_mix=false train ddae
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_maskfix --set train.dae_dynamic_mix=false evaluate
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run is27_t7mlp_maskfix --set train.dae_dynamic_mix=false evaluate --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_t7mlp_maskfix evaluate ddae spe --split test_libri
  ```

- `is27_wb_v7_e100` (scores: test, test_seen, test_libri). Rescoring copy for WB-PESQ/ESTOI (2026-10-27): spe.pt <- runs/v7_e100/spe.pt, ddae.pt <- runs/v7_e100/ddae.pt; the original eval/ is untouched.

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run v7_e100 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run v7_e100 train ddae
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e100 evaluate ddae spe
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e100 evaluate ddae spe --split test_seen
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_e100 evaluate ddae spe --split test_libri
  ```

## Controls C1-C3, seed 2019 (Table II)

- `is27_c1ctx` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.sfe_from=is27_ctx_sfe --run is27_c1ctx train spe
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_ctx_sfe --run is27_c1ctx evaluate spe
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_ctx_sfe --run is27_c1ctx evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_ctx_sfe --run is27_c1ctx evaluate spe --split test_libri
  ```

- `is27_c2rnd` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.sfe_from=is27_rnd_sfe --run is27_c2rnd train spe
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_rnd_sfe --run is27_c2rnd evaluate spe
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_rnd_sfe --run is27_c2rnd evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_rnd_sfe --run is27_c2rnd evaluate spe --split test_libri
  python -m sadae --config configs/v7.yaml --set train.sfe_from=is27_rnd_sfe --run is27_c2rnd probe --split test
  ```

- `is27_wb_v7_w3072_e100` (scores: test, test_seen). Rescoring copy with kudio 3.9.0 (2026-10-27): spe.pt, ddae.pt, standardizer.npz <- runs/v7_w3072_e100/. The original eval*/ of v7_w3072_e100 (kudio 3.7.0) are untouched.

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set model.dae_hidden=3072 --run v7_w3072_e100 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set model.dae_hidden=3072 --run v7_w3072_e100 train ddae
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_w3072_e100 evaluate
  python -m sadae --config configs/v7.yaml --run is27_wb_v7_w3072_e100 evaluate --split test_seen
  ```

## Controls C1 and C2, three seeds (Table S8)

- `is27_wb_v7_e100`: see above.

- `pap_v7e100_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2020 --set train.seed=2020 evaluate ddae spe --split test_libri
  ```

- `pap_v7e100_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --run pap_v7e100_s2021 --set train.seed=2021 evaluate ddae spe --split test_libri
  ```

- `is27_c1ctx`: see above.

- `pap_c1ctx_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2020 --set train.seed=2020 evaluate spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2020 --set train.seed=2020 evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2020 --set train.seed=2020 evaluate spe --split test_libri
  ```

- `pap_c1ctx_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2021 --set train.seed=2021 evaluate spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2021 --set train.seed=2021 evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_ctx_sfe --run pap_c1ctx_s2021 --set train.seed=2021 evaluate spe --split test_libri
  ```

- `is27_c2rnd`: see above.

- `pap_c2rnd_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2020 --set train.seed=2020 evaluate spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2020 --set train.seed=2020 evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2020 --set train.seed=2020 evaluate spe --split test_libri
  ```

- `pap_c2rnd_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2021 --set train.seed=2021 evaluate spe
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2021 --set train.seed=2021 evaluate spe --split test_seen
  python -m sadae --config configs/v7.yaml --set train.spe_epochs=100 --set train.ddae_epochs=100 --set train.sfe_from=is27_rnd_sfe --run pap_c2rnd_s2021 --set train.seed=2021 evaluate spe --split test_libri
  ```

## Backbone MLP-11 (Table III)

- `pap_spe_do00_s2019`: see above.

- `pap_ddae_do00_s2019`: see above.

- `pap_spe_do00_s2020`: see above.

- `pap_ddae_do00_s2020`: see above.

- `pap_spe_do00_s2021`: see above.

- `pap_ddae_do00_s2021`: see above.

- `v7_e200` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v7.yaml --run v7_e200 evaluate noisy ddae spe --split test_tsi
  python -m sadae --config configs/v7.yaml --run v7_e200 speaker-swap --split test_tsi --conditions self enroll_clean spk_other_utt other_same_gender other_cross_gender clean
  python -m sadae --config configs/v7.yaml --run v7_e200 probe --split test_libri
  python -m sadae --config configs/v7.yaml --run v7_e200 speaker-swap --split test_libri --fraction 0.25
  ```

## Backbone ResMLP-11 (Table III)

- `is27_wb_res5do00_e100` (scores: test, test_seen, test_libri). Rescoring copy with kudio 3.9.0 (2026-10-27): spe.pt, ddae.pt, standardizer.npz <- runs/is27_res5do00_e100/. The original eval*/ of is27_res5do00_e100 (kudio 3.7.1) are untouched.

  ```bash
  python -m sadae --config configs/v8_res5.yaml --run is27_res5do00_e100 --set model.dropout=0.0 train spe
  python -m sadae --config configs/v8_res5.yaml --run is27_res5do00_e100 --set model.dropout=0.0 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run is27_wb_res5do00_e100 evaluate ddae spe --split test_libri
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run is27_wb_res5do00_e100 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run is27_wb_res5do00_e100 evaluate --split test_seen
  ```

- `pap_res5_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2020 evaluate ddae spe --split test_libri
  ```

- `pap_res5_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run pap_res5_s2021 evaluate ddae spe --split test_libri
  ```

## Backbone ResMLP-31 (Table III)

- `pap_flat15_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2019 --set train.seed=2019 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2019 --set train.seed=2019 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2019 --set train.seed=2019 evaluate ddae spe --split test_libri
  ```

- `pap_flat15_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2020 --set train.seed=2020 evaluate ddae spe --split test_libri
  ```

- `pap_flat15_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.context_past=15 --set model.context_future=15 --run pap_flat15_s2021 --set train.seed=2021 evaluate ddae spe --split test_libri
  ```

## Backbone CNN-11 (Table III)

- `pap_cnn5_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2019 --set train.seed=2019 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2019 --set train.seed=2019 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2019 evaluate ddae spe --split test_libri
  ```

- `pap_cnn5_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2020 evaluate ddae spe --split test_libri
  ```

- `pap_cnn5_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --run pap_cnn5_s2021 evaluate ddae spe --split test_libri
  ```

## Backbone CNN-31 (Table III)

- `p0_cnn15_e100` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run p0_cnn15_e100 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run p0_cnn15_e100 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run p0_cnn15_e100 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --run p0_cnn15_e100 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100 speaker-swap
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100 evaluate ddae spe --split test_tsi
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100 evaluate ddae spe --split test_libri
  ```

- `p0_cnn15_e100_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2020 evaluate ddae spe --split test_libri
  ```

- `p0_cnn15_e100_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v8_res5.yaml --set model.dropout=0.0 --set model.frontend=conv --set model.context_past=15 --set model.context_future=15 --run p0_cnn15_e100_s2021 evaluate ddae spe --split test_libri
  ```

## Backbone CRN-utt. (Table III)

- `pap_crn_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 --set train.seed=2019 train ddae
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 --set train.seed=2019 evaluate
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 --set train.seed=2019 evaluate --split test_seen
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 evaluate ddae spe --split test_libri
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2019 speaker-swap
  ```

- `pap_crn_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2020 --set train.seed=2020 train ddae
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2020 --set train.seed=2020 evaluate
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2020 --set train.seed=2020 evaluate --split test_seen
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2020 evaluate ddae spe --split test_libri
  ```

- `pap_crn_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2021 --set train.seed=2021 train ddae
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2021 --set train.seed=2021 evaluate
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2021 --set train.seed=2021 evaluate --split test_seen
  python -m sadae --config configs/v8.yaml --set model.dropout=0.0 --run pap_crn_s2021 evaluate ddae spe --split test_libri
  ```

- `v8_crnn_e100` (scores: test, test_seen)

  ```bash
  python -m sadae --config configs/v8.yaml --run v8_crnn_e100 evaluate ddae spe --split test_tsi
  ```

## Speaker-feature swap and probes (Fig. 2, Table S9, Section IV-E)

- `is27_wb_v7_e200`: see above.

- `v7_e200`: see above.

- `p0_cnn15_e100`: see above.

- `pap_crn_s2019`: see above.

## The per-frame feature (Table S10)

- `pap_v5frame_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2019 --set train.seed=2019 train spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2019 --set train.seed=2019 evaluate spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2019 --set train.seed=2019 evaluate spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2019 --set train.seed=2019 evaluate spe --split test_libri
  ```

- `pap_v5frame_s2020` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2020 --set train.seed=2020 train spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2020 --set train.seed=2020 evaluate spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2020 --set train.seed=2020 evaluate spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2020 --set train.seed=2020 evaluate spe --split test_libri
  ```

- `pap_v5frame_s2021` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2021 --set train.seed=2021 train spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2021 --set train.seed=2021 evaluate spe
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2021 --set train.seed=2021 evaluate spe --split test_seen
  python -m sadae --config configs/v5.yaml --set train.sfe_from=sfe5_wd05_ls10 --set model.speaker_pooling=frame --run pap_v5frame_s2021 --set train.seed=2021 evaluate spe --split test_libri
  ```

## The 2019 settings (Table S10)

- `pap_e2019_s2019` (scores: test, test_seen, test_libri)

  ```bash
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 train sfe
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 train spe
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 train ddae
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 evaluate
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 evaluate --split test_seen
  python -m sadae --config configs/v5_2019.yaml --run pap_e2019_s2019 evaluate ddae spe --split test_libri
  ```
