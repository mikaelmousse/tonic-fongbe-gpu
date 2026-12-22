# Tone-noise correction for fine-tuned Fongbe ASR (ToNiC-GPU)

Code, run plan and Kaggle notebooks behind the paper

> **Tone-Noise Correction for Fine-Tuned Fongbe Speech Recognition**
> Mikaël A. Mousse, Institut Universitaire de Technologie, Université de Parakou, Benin (2026).
> Preprint: link to be added.

The paper fine-tunes mHuBERT-147 for tone-marked Fongbe ASR on JML-fon-speech-v1 and compares three tone
channels used during training: none, a speaker-conditioned channel learned with the model (ToNiC), and a fixed,
known channel. Main findings: the learned channel collapses to the identity and does not help; a known channel
cancels the high-tone under-marking caused by omissions and cuts the tone error rate by 1.93 points at 30 %
synthetic omission.

## Main results (test_unseen: 2,676 utterances, 60 unseen speakers)

All numbers come from the `03_report` notebook (speaker-cluster bootstrap, 95 % intervals). SER = toned-syllable
error rate, TER = tone error rate on segmentally matched syllables, TER_agreed = TER on the consensus positions of
the `agree` set.

Real labels, train100 (100 h), 8 epochs:

| run | SER | TER | TER_agreed |
| --- | --- | --- | --- |
| `A_base_s0` | 18.48 [16.41, 20.92] | 5.86 [5.40, 6.38] | 1.64 |
| `A_base_s1` | 19.15 [17.06, 21.65] | 6.10 [5.59, 6.61] | 1.75 |
| `A_tonic_s0` (learned T) | 18.44 [16.32, 20.93] | 5.86 [5.41, 6.36] | 1.64 |
| `A_tonic_s1` (learned T) | 18.41 [16.35, 20.77] | 5.80 [5.32, 6.28] | 1.59 |
| `A_fixedT_s0` (measured T) | 18.48 [16.44, 20.89] | 5.83 [5.39, 6.32] | 1.59 |

Synthetic H→U omissions in the train50 labels (50 h, 12 epochs, seed 0), TER on test_unseen:

| mean omission rate | base | learned T (`_tonic`) | known T (`_oracleT`) |
| --- | --- | --- | --- |
| 10 % (`B_inj10_*`) | 6.74 | 7.00 | 6.55 |
| 20 % (`B_inj20_*`) | 7.40 | 7.68 | 7.34 |
| 30 % (`B_inj30_*`) | 9.19 | 8.99 | **7.26** |

Paired difference known − base at 30 %: −1.93 TER points [−2.13, −1.76]. Second seed at 30 %: `B_inj30_base_s1`
gives 8.18 TER; `B_inj30_oracleT_s1` was stopped after 9 of 12 epochs by the GPU quota and is reported as
preliminary in the paper.

## Reproduce

Everything runs on Kaggle (2 x T4, Internet on); a Kaggle account with a verified phone number is needed for GPUs.

1. **`kaggle/00_prepare_data.ipynb`**: downloads JML-fon-speech-v1 one archive at a time, checks every
   SHA-256, rebuilds the splits (checked against `data/splits_ids/SHA256SUMS_full_splits`) and packs the 51,863
   needed WAV files into shards with a random-access index.
2. **`kaggle/01_pilot.ipynb`** (optional, about 12 min of GPU): measures speed and memory and prints the GPU-hour plan.
3. **`kaggle/02_train.ipynb`**: set `RUNS`, then *Save & Run All*. Add the output of `00_prepare_data` as input and,
   from the second session on, the output of the previous `02_train` version (finished runs are carried over,
   interrupted ones resume from `last.pt`). If little weekly quota is left, lower `SESSION_HOURS` so that the
   session stops cleanly before the quota runs out. The paper used four sessions:

   | session | `RUNS` | GPU time |
   | --- | --- | --- |
   | 1 | `A_base_s0`, `A_tonic_s0` | 4.4 h |
   | 2 | `B_inj20_base`, `B_inj20_tonic`, `B_inj10_base`, `B_inj10_tonic`, `B_inj30_base`, `B_inj30_tonic` | 10.0 h |
   | 3 | `B_inj20_oracleT`, `B_inj30_oracleT`, `B_inj10_oracleT`, `A_fixedT_s0`, `A_base_s1`, `A_tonic_s1` | 10.8 h |
   | 4 | `A_tonic_s1` (resumed), `B_inj30_base_s1`, `B_inj30_oracleT_s1` (`SESSION_HOURS = 4.2`) | 3.8 h |

4. **`kaggle/03_report.ipynb`** (CPU, about 7 min): input = output of the latest `02_train` version. Prints the
   per-run table with intervals, the paired differences of the paper (`evaluation/paired.py`) and the tone
   confusions used for the high-tone marking analysis.

The exact command line of each run is in `kaggle/run_plan.py` (`PLAN[run_id]`). Each run writes `config.json`,
`log.csv` (per-epoch dev scores and learned noise rate), `results.json`, `hyp_*.csv` and `stats_*.pkl`.

| paper item | runs / script |
| --- | --- |
| Table 2 (real labels) | `A_*`; `03_report`, `evaluation/paired.py` |
| Tables 3–4, Figures 1 and 3 (synthetic omissions) | `B_inj{10,20,30}_{base,tonic,oracleT}` |
| Figure 2 (learned noise rate) | `eps` column of `log.csv` of the `_tonic` runs |
| Figure 4 (high-tone marking) | `CONF` lines printed by `03_report` |
| Figure 5 (second seed) | `log.csv` of `B_inj30_base_s1`, `B_inj30_oracleT_s1` |
| known channel | `--oracle_T` in `training/finetune.py`, `T_fixed` in `models/finetune_model.py` |
| channel prior | `results/tone_confusion_prior.json` (`preprocessing/tone_confusion_prior.py`) |

---

## Reference: the CPU study (frozen encoder)

Code, splits and results for *Measuring and modelling tonal annotation noise for frugal Fongbe ASR*.
Everything runs on CPU (2 cores, 8 GB RAM); no GPU is needed.

- **Corpus**: [JML-fon-speech-v1](https://huggingface.co/datasets/JaimeMaLangue/JML-fon-speech-v1) (CC-BY-4.0, J'aime Ma Langue). It is not redistributed here: the scripts download it and check its SHA-256 sums.
- **Encoder**: [mHuBERT-147](https://huggingface.co/utter-project/mHuBERT-147), frozen, layer 7. Its licence is **CC-BY-NC-SA-4.0**, so models trained with this code inherit a non-commercial restriction. The weights are downloaded, never redistributed.
- **Code licence**: MIT (see `LICENSE`).

## What ToNiC is

A CTC objective for tonal ASR in which each predicted vowel tone passes, during training only, through a learned noise matrix

    T_s = (1 - eps_s) I + eps_s Q

where Q (the drift directions) is shared and eps_s depends on the speaker. Inference uses the clean emission, so the method costs nothing at test time. It comes in two variants: a flat softmax over 59 symbols, and a factorised base x tone output. The implementation is in `models/tonic.py` (`ASR.transition`, `ASR.forward`); the loss is in `training/train.py`.

**Result in the frugal setting of the paper** (20 h, frozen encoder, 8 epochs): ToNiC does **not** improve significantly on the plain CTC baseline. The baseline reaches SER 34.2 % and TER 9.3 % on 60 unseen speakers, at RTF 0.11 on one CPU core. Full numbers are in `results/summary.json`; Sections 7–9 of the paper analyse why.

## Repository layout

```
preprocessing/   text.py            NFD normalisation, syllabification, tone extraction
                 build_norm.py      normalised transcripts + text/tone audit
                 make_splits.py     speaker- and text-disjoint splits (seed 13)
                 select_subsets.py  train20 (20 h) / dev15 subsets, list of audio to fetch
                 make_probe_sets.py layer-probe subsets from data/splits_ids/
                 select_large.py    nested 50 h / 100 h training subsets for the GPU phase
                 pack_shards.py     WAV shards with a random-access index (Kaggle)
                 fetch_audio.py     download archive, check SHA-256, extract needed WAVs, delete archive
                 features.py        frozen SSL layers + prosody (log-F0, voicing, energy) at 50 Hz; log-Mel
                 audio_audit.py     format / level / silence / F0 audit
                 tone_confusion_prior.py  empirical tone-confusion prior from multiply-transcribed texts
models/          tonic.py           flat & factorised CTC heads, prosody branch, noise matrices, encoders
                 finetune_model.py  end-to-end encoder + CTC head + ToNiC noise model (GPU phase)
training/        train.py           training on frozen features (CPU phase)
                 finetune.py        end-to-end fine-tuning (GPU phase, Kaggle)
evaluation/      metrics.py         CER, WER, SER, TER (tone error on segmental hits), S/D/I, speaker bootstrap
                 agree_eval.py      tone scores on inter-annotator-agreement positions
                 report.py          tables, CIs, paired differences -> results/summary.json
                 measure_cost.py    single-core RTF, peak memory, size
                 audit_figures.py   audit figures
experiments/     layer_probe.py, and one folder per run (config.json, log.csv, results.json)
scripts/         prepare_data.sh, extract_features.sh, run_experiments.sh, report.sh (CPU phase)
kaggle/          00_prepare_data, 01_pilot, 02_train, 03_report notebooks + run_plan.py
data/splits_ids/ id + speaker_id of every split used in the paper, and SHA-256 of the full split files
results/         summary.json, tone_confusion_prior.json, layer_probe.json, cost_E1_flat.json, audit/
docs/            method_fr.md (method notes, French), references.md
```

## Reproduce

Tested with Python 3.13, torch 2.15, transformers 5.27. Network access to `huggingface.co` and `*.hf.co` is required.

```bash
pip install -r requirements.txt
./scripts/prepare_data.sh      # metadata, audit, splits (verified against SHA256SUMS_full_splits), ~54 GB downloaded one archive at a time (peak ~2 GB), ~3.5 GB of audio kept
./scripts/extract_features.sh  # ~2.5 h on 2 cores, ~19 GB of features (incl. 12-layer probe features)
./scripts/run_experiments.sh   # 10 runs + layer probe, ~5-6 h on 2 cores, restartable
./scripts/report.sh            # results/summary.json, cost, figures
```

| Run | Description |
| --- | --- |
| E0 | log-Mel, flat CTC (light baseline, no pre-training) |
| E1 | frozen mHuBERT-147 L7, flat CTC (baseline) |
| E2 | E1 + prosody at encoder input (pitch fusion) |
| E3 | factorised base x tone output |
| E4 | E3 + prosody branch in the tone head |
| E5 / E6 | ToNiC v1 on E4, per-speaker / global (noise parameters shared the main optimiser: they did not move) |
| E7 / E8 | ToNiC v2, flat / factorised (separate optimiser, empirical prior) |
| E9 | forward correction with T fixed to the empirical prior (flat) |

## GPU phase (Kaggle)

`training/finetune.py` fine-tunes the whole encoder (mHuBERT-147, MMS-300M or any wav2vec2/HuBERT model) with flat or
factorised CTC and ToNiC, with fp16, two-GPU DDP, checkpoints and exact resume. It can also inject controlled,
speaker-dependent tone-annotation noise into the training labels. Notebooks and the run plan are in `kaggle/`
(see `kaggle/README.md`).

## Data notes

- 31,067 transcribed rows (prefix `unt_`) have their audio in the `audio_untranscribed_*` archives; `fetch_audio.py` handles this.
- `test_unseen` (60 speakers) and `agree` (700 multiply-transcribed texts) are used only for final evaluation.
- The hidden test set of the related Zindi challenge was never used.

## Citation

See `CITATION.cff`. Please also cite the JML corpus: Laleye et al. (2026), *JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling*, arXiv:2612.00019.
