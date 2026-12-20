# Data

No audio is distributed with this repository. The configurations expect the layout
below, relative to the repository root.

| Path | Contents |
|---|---|
| `data/TIMIT/` | LDC TIMIT (LDC93S1): `train/` and `test/`, `drN/<speaker>/<utt>.wav` and `.phn` (NIST SPHERE; lower-case file names) |
| `data/noise_db/musan/noise/` | MUSAN, noise part: training noise |
| `data/noise_db/demand/<ENV>/ch01.wav` | DEMAND, channel 1: TMETRO, STRAFFIC, PCAFETER (test); PSTATION, SPSQUARE, OMEETING, DKITCHEN (held-out) |
| `data/noise_db/noisex92/babble.mat` | NOISEX-92 speech babble (test) |
| `data/librispeech/LibriSpeech/test-clean/` | LibriSpeech test-clean (held-out set) |
| `data/vbd/` | VoiceBank+DEMAND, 28-talker version (optional) |

`prepare`, `features`, and training write everything they generate to `data/work_v5/`
(VoiceBank+DEMAND: `data/work_vbd/`) and `runs/`.

## TIMIT

LDC93S1 from the Linguistic Data Consortium. Training uses the SI and SX sentences of
the 462 training talkers (3,696 utterances), and testing uses the 24-talker core test
(192 utterances). The SA sentences are not used for training.

## Noise

| File | Source | Size | License |
|---|---|---|---|
| `musan.tar.gz` | MUSAN, <https://www.openslr.org/17/> | 11.1 GB (`noise/` about 690 MB) | public domain / CC BY 3.0 |
| `TMETRO_16k.zip`, `STRAFFIC_16k.zip`, `PCAFETER_16k.zip` | DEMAND, <https://zenodo.org/records/1227121> | 353 MB in total | CC BY 4.0 |
| `PSTATION_16k.zip`, `SPSQUARE_16k.zip`, `OMEETING_16k.zip`, `DKITCHEN_16k.zip` | DEMAND (held-out set), same record | | CC BY 4.0 |
| `babble.mat` | NOISEX-92, <http://spib.linse.ufsc.br/noise.html> (Speech Babble) | 12.5 MB | not stated |

MD5 sums. The DEMAND sums are those listed on Zenodo; the MUSAN and NOISEX-92 sums were
computed after download:

```text
0c472d4fc0c5141eca47ad1ffeb2a7df  musan.tar.gz
95daf4df678e13b120e14211e6d89571  TMETRO_16k.zip
2efa87262f272bbf9ba578088e81939c  STRAFFIC_16k.zip
99927d148128254141a9417d051510bb  PCAFETER_16k.zip
d7448009f6c2aeb6ba570375df1750a3  PSTATION_16k.zip
205d0e7b8fe74504a2f8d252fc414b9e  SPSQUARE_16k.zip
62f7cfe7fe6d30b7d8a215fe37c2dfd2  OMEETING_16k.zip
7ffbf52d7f4699f96927846103dc8788  DKITCHEN_16k.zip
bc34bef82da513a585485ceaf0769c19  babble.mat
```

```bash
tar -xzf musan.tar.gz -C data/noise_db musan/noise
for z in TMETRO STRAFFIC PCAFETER PSTATION SPSQUARE OMEETING DKITCHEN; do unzip -q "${z}_16k.zip" -d data/noise_db/demand; done
mkdir -p data/noise_db/noisex92 && cp babble.mat data/noise_db/noisex92/
```

- MUSAN files shorter than 1 s are not used (`data.noise_min_seconds`).
- Only channel 1 of the 16-channel DEMAND recordings is used.
- The traffic noise is TMETRO, not TCAR or TBUS. More than 99.6% of the energy of TCAR
  and TBUS lies below 300 Hz, which narrowband PESQ filters out, so their noisy mixtures
  score almost as high as clean speech.
- The NOISEX-92 `.mat` files store no sampling rate; they are 19.98 kHz, and `prepare`
  resamples them to 16 kHz.

## Held-out set (`test_libri`)

LibriSpeech test-clean (<https://www.openslr.org/12/>, `test-clean.tar.gz`, MD5
`32fa31d27d2e1cad72775fee3f4849a9`, CC BY 4.0), extracted into `data/librispeech/`. The
set uses 8 utterances of 2–10 s from each of the 40 talkers, chosen with `data.seed`.
Each is loudness-normalized to the median level of the TIMIT training utterances
(−36.5 LUFS) and mixed with the four held-out DEMAND noises at −5, 0, 5, and 10 dB,
giving 5,120 mixtures (`sadae/heldout.py`):

```bash
tar -xzf test-clean.tar.gz -C data/librispeech
python -m sadae --config configs/v7.yaml prepare --splits test_libri
```

The set was frozen before any system was scored on it, and each system is scored on it
once.

## VoiceBank+DEMAND (optional)

The 28-talker version from the University of Edinburgh DataShare
(<https://datashare.ed.ac.uk/handle/10283/2791>, CC BY 4.0): `clean_trainset_28spk_wav.zip`,
`noisy_trainset_28spk_wav.zip`, `clean_testset_wav.zip`, and `noisy_testset_wav.zip`
(5.27 GB in total, 48 kHz). Check them against the MD5 sums published on DataShare, then
extract the four `*_wav` folders into `data/vbd/`. `prepare` with `configs/vbd.yaml`
resamples them to 16 kHz.
