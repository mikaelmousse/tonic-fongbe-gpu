# ToNiC: tone-noise correction for Fongbe speech recognition (code, runs and model)

Code, run plan, notebooks, logs and results behind the article

> **ToNiC: Tone-Noise Correction With Annotation Channels Estimated From Repeated Transcriptions for Fongbe Speech
> Recognition.** Mikaël A. Mousse, Institut Universitaire de Technologie, Université de Parakou, Benin.
> Preprint: [arXiv:2612.46020](https://arxiv.org/abs/2612.46020) (2026). Manuscript under review at ACM TALLIP.

Fongbe transcriptions often omit written high tones. The article fine-tunes self-supervised encoders (mHuBERT-147,
XLS-R 300M, MMS-300M) with a CTC head on JML-fon-speech-v1 (speaker-disjoint splits) and studies forward loss
correction of this noise on the tonal tier. **ToNiC** is the version in which the noise channel is **estimated before
training from repeated transcriptions of the same texts, with a directional estimator, and kept fixed**
(`--est_T cond`). It is compared with no correction, the true (oracle) channel, misspecified channels, a symmetric
estimate, channels learned jointly with the model (full, and restricted to one H→U rate with or without the
least-noise penalty), label smoothing, a revision of the estimated channel during training (T-Revision style) and
generalised cross-entropy.

Main findings (test_unseen, paired speaker-cluster bootstrap):
- under 30 % injected omission of high tones, ToNiC lowers the tone error rate by 1.68 and 0.66 points in two
  noise realisations and restores the marking of high tones; it is 0.25 points behind the oracle with seed 0 and
  indistinguishable from it with seed 1; revised during training, the estimated channel reaches the oracle;
- a channel learned jointly with the model under the least-noise penalty collapses to the identity (the article
  explains why); without the penalty, a channel restricted to one H→U rate recovers the rate;
- a symmetric estimate, label smoothing and generalised cross-entropy do not remove the under-marking;
- on the labels as released (natural noise about 2 % per transcription), no correction is needed.

In earlier drafts of this repository "ToNiC" referred to the channel learned with the model (runs `*_tonic`); the run
identifiers were kept, but in the article these runs are the "learned, full" channel, not ToNiC.

## Where each run was executed

The article reports 40 fine-tuning runs, all defined in `kaggle/run_plan.py` (`PLAN[run_id]` gives the exact command
line of `training/finetune.py`).

**29 runs on Kaggle (2 × T4, public notebook [`02_train`](https://www.kaggle.com/code/mousseangemikal/02-train)).**
Each version of the notebook clones this repository and prints the commit it used. The light outputs of the 29 runs
are in the outputs of versions 5, 7 and 8 of `02_train` (finished runs are carried over from one version to the next).

| block | runs |
| --- | --- |
| real labels | `A_base_s0`, `A_base_s1`, `A_tonic_s0`, `A_tonic_s1`, `A_fixedT_s0` |
| encoders | `C_xlsr_base` |
| controlled omissions, true channel | `B_inj10_{base,tonic,oracleT}`, `B_inj20_{base,tonic,oracleT}`, `B_inj30_{base,tonic,oracleT}`, `B_inj30_{base,oracleT}_s1`, `B_inj30_{base,oracleT}_s2` |
| without the true rate | `B_inj20_estT`, `B_inj30_estT`, `B_inj30_estT_s1`, `B_inj30_estTsym`, `B_inj30_learnHU`, `B_inj30_learnHU_nopen`, `B_inj30_learnHU_nopen_s1`, `B_inj30_misT15`, `B_inj30_misT45` |
| other noise-robust training | `B_inj30_ls` |

**11 runs on Google Colab (one A100 40 GB, notebook `colab/colab_train.ipynb`).** Same code and run definitions; the
buckets are twice as large so that the effective batch and the number of steps per epoch equal those of the two
T4 GPUs. Light outputs (config, per-epoch log, training log, scores, test hypotheses) are in `results/colab_runs/<run>/`.

| block | runs |
| --- | --- |
| real labels | `A_base_s2`, `A_tonic_s2`, `A_fixedT_s1` |
| encoders | `C_mms_base` |
| controlled omissions, 20 %, seed 1 | `B_inj20_base_s1`, `B_inj20_oracleT_s1`, `B_inj20_estT_s1` |
| other noise-robust training | `B_inj30_estTrev`, `B_inj30_estTrev_s1`, `B_inj30_gce`, `B_inj30_gce_s1` |

The paired comparisons that cross hardware are marked in the article; the third seed of the uncorrected model on
real labels (A100) differs from seed 0 (T4) by −0.03 TER points [−0.14, +0.08].

## What is not in this repository

- **Model weights.** Only `C_xlsr_base` is released (Hugging Face, see below). The checkpoints of the other Kaggle runs
  were not published, and those of the 11 Colab runs were not kept (they stayed on the Colab machine, which was
  deleted after the runs).
- **Colab execution log.** The Colab notebook was run from this repository without saving its printed output;
  the per-run training logs (`train.log`) and per-epoch logs (`log.csv`) are in `results/colab_runs/`.
- **`stats_*.pkl`** of the Colab runs: not needed, `evaluation/paired_journal.py` recomputes everything from the
  hypothesis files.
- **Audio and transcripts of the corpus**: download JML-fon-speech-v1 from Hugging Face; `kaggle/00_prepare_data`
  rebuilds the splits and checks them against `data/splits_ids/SHA256SUMS_full_splits`.
- **Runs defined but never executed** (kept in `run_plan.py`, not used in the article): `A_fixedT_s2`,
  `B_inj10_{base,oracleT}_s{1,2}`, `B_inj20_{base,oracleT}_s2`, `C_mms_tonic`, `D_train{20,50}_{base,tonic}`,
  `E_fact_tonic`.
- **Language-model decoding**: all results use greedy CTC decoding.
- The folders `experiments/E*`, `training/train.py`, `preprocessing/features.py`, `experiments/layer_probe.py` and the
  scripts in `scripts/` belong to an earlier exploratory phase on frozen features and are not used by the article.

## Main results (test_unseen: 2,676 utterances, 60 unseen speakers)

Single-system numbers with 95 % speaker-cluster bootstrap intervals, as printed by the `03_report` notebook. SER = toned-syllable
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

Third seed and known channel with seed 1 (one A100, `results/colab_runs/`; SER / TER on test_unseen): `A_base_s2` 18.28 / 5.83, `A_tonic_s2` 18.26 / 5.81, `A_fixedT_s1` 17.95 / 5.73.

Synthetic H→U omissions in the train50 labels (50 h, 12 epochs, seed 0), TER on test_unseen:

| mean omission rate | base | learned T (`_tonic`) | known T (`_oracleT`) |
| --- | --- | --- | --- |
| 10 % (`B_inj10_*`) | 6.74 | 7.00 | 6.55 |
| 20 % (`B_inj20_*`) | 7.40 | 7.68 | 7.34 |
| 30 % (`B_inj30_*`) | 9.19 | 8.99 | **7.26** |

Paired difference known − base at 30 %: −1.93 TER points [−2.13, −1.76] (seed 0).

## Controlled omissions at 30 %: ToNiC and the other channels

ToNiC is forward correction on the tonal tier with a channel **fixed before training
from repeated transcriptions** (directional estimator, `--est_T cond`). All runs below are on train50 with 30 %
mean H→U omission; paired differences are speaker-cluster bootstrap, 1000 resamples, 95 % intervals, computed by
`evaluation/paired_journal.py` (output `results/paired_journal.json`). The high-tone ratio (H written / H in
reference) is computed by `evaluation/high_tone_ratio.py` (`results/high_tone_ratio.json`).

| channel | seed | TER | ΔTER vs base, same seed | ΔTER vs oracle, same seed | H ratio |
| --- | --- | --- | --- | --- | --- |
| none (`B_inj30_base`) | 0 / 1 / 2 | 9.19 / 8.18 / 8.76 | | | 0.841 / 0.893 / 0.862 |
| oracle (`_oracleT`) | 0 / 1 / 2 | 7.26 / 7.40 / 7.40 | −1.93 / −0.78 / −1.35 | | 1.000 / 1.013 / 0.995 |
| estimated, directional (`_estT`) | 0 | 7.51 | −1.68 [−1.87, −1.50] | +0.25 [+0.11, +0.39] | 0.979 |
| estimated, directional (`_estT_s1`) | 1 | 7.52 | −0.66 [−0.87, −0.49] | +0.12 [−0.03, +0.27] | 0.979 |
| learned H→U rate, no penalty (`_learnHU_nopen`) | 0 | 7.51 | −1.68 [−1.87, −1.50] | +0.25 [+0.13, +0.39] | 0.987 |
| learned H→U rate, no penalty (`_learnHU_nopen_s1`) | 1 | 7.53 | −0.65 [−0.90, −0.42] | +0.13 [−0.01, +0.27] | 0.999 |
| learned H→U rate, penalised (`_learnHU`) | 0 | 8.93 | −0.26 [−0.42, −0.11] | | 0.851 |
| estimated, symmetric (`_estTsym`) | 0 | 9.33 | +0.14 [−0.00, +0.28] | | 0.844 |
| fixed rate 0.15 / 0.45 (`_misT15`, `_misT45`) | 0 | 7.67 / 7.74 | −1.52 / −1.45 | +0.41 / +0.48 | 0.930 / 1.052 |
| label smoothing (`_ls`) | 0 | 8.72 | −0.47 [−0.65, −0.30] | | 0.877 |
| estimated, then revised (T-Revision style, `_estTrev`) † | 0 | 7.24 | −1.95 [−2.15, −1.77] | −0.02 [−0.18, +0.12] | 0.995 |
| estimated, then revised (`_estTrev_s1`) † | 1 | 7.11 | −1.06 [−1.27, −0.89] | −0.29 [−0.40, −0.16] | 0.992 |
| generalised cross-entropy, q = 0.7 (`_gce`) † | 0 | 8.33 | −0.86 [−1.00, −0.73] | | 0.877 |
| generalised cross-entropy (`_gce_s1`) † | 1 | 8.38 | +0.20 [+0.03, +0.37] | | 0.881 |

† Trained on one A100 (Google Colab, `colab/colab_train.ipynb`), the other runs on two T4 (Kaggle); the effective batch
and steps per epoch are the same. The revised channel improves on the fixed estimate in both seeds (−0.27 [−0.42, −0.13]
and −0.40 [−0.55, −0.26] TER points); GCE stays 0.82 and 0.86 points behind it and keeps the under-marking.
At 20 % with seed 1 (A100): base 7.12, oracle 7.00, estimated 7.03 TER (estimated − oracle +0.03 [−0.09, +0.17]).

Encoders on the released labels (train100, seed 0): XLS-R 300M (`C_xlsr_base`) reaches SER 15.26, TER 4.98,
WER 23.04 on test_unseen (−0.88 TER and −3.22 SER points against mHuBERT-147); MMS-300M (`C_mms_base`, A100) reaches
SER 14.95, TER 5.01, WER 22.32 (−0.85 TER and −3.53 SER points against mHuBERT-147). This model is published at
https://huggingface.co/mikaelmousse/fongbe-asr-xlsr300m-tones (converted by `tools/export_hf.py` in the Kaggle
notebook `04_export_hf`; `kaggle/05_check_hf.py` reloads it from the Hub and reproduces 40/40 test hypotheses).

Journal figures: `python evaluation/journal_figures.py results <run roots...>`. Uncertainty of the channel
estimators and the independence check on pairs of different speakers (Table 2 of the article):
`python evaluation/estimation_uncertainty.py data/splits/train_full.csv` (CPU, about 3 min; output
`results/estimation_uncertainty.json`). All Kaggle notebooks, with their full
logs, are public at https://www.kaggle.com/mousseangemikal/code. The eleven A100 runs were executed with
`colab/colab_train.ipynb`; their config, per-epoch log, training log, scores and test hypotheses are in
`results/colab_runs/<run>/`.

## Reproduce

**On Kaggle** (2 × T4, Internet on; a Kaggle account with a verified phone number is needed for GPUs):

1. **`kaggle/00_prepare_data.ipynb`**: downloads JML-fon-speech-v1 one archive at a time, checks every
   SHA-256, rebuilds the splits (checked against `data/splits_ids/SHA256SUMS_full_splits`) and packs the 51,863
   needed WAV files into shards with a random-access index.
2. **`kaggle/01_pilot.ipynb`** (optional, about 12 min of GPU): measures speed and memory.
3. **`kaggle/02_train.ipynb`**: put run identifiers in `RUNS`, then *Save & Run All*. Add the output of
   `00_prepare_data` as input and, from the second session on, the output of the previous `02_train` version
   (finished runs are carried over, interrupted ones resume from `last.pt`). Lower `SESSION_HOURS` if little weekly
   quota is left. A run on train50 takes about 1.6 h, a run of mHuBERT-147 on train100 about 2.2 h.
4. **`kaggle/03_report.ipynb`** (CPU): per-run table with intervals from the outputs of `02_train`.

**On Colab** (one GPU, A100 recommended): open `colab/colab_train.ipynb`, set `RUNS` and `PILOT = False`, run all
cells. The notebook rebuilds the same data, doubles the bucket size (`KAGGLE_GPUS = 2`) and copies the light outputs
of each run to Google Drive. On an A100 a run on train50 takes about 0.5 h, a run of mHuBERT-147 on train100 about
0.7 h and MMS-300M about 2 h. Any run identifier can be given to either notebook.

**Statistics, tables and figures of the article** (CPU), from the run folders (Kaggle outputs and
`results/colab_runs/`):

```
python evaluation/paired_journal.py <run roots...>      # all paired bootstrap differences -> results/paired_journal.json
python evaluation/high_tone_ratio.py <run roots...>     # high-tone ratios -> results/high_tone_ratio.json
python evaluation/estimation_uncertainty.py data/splits/train_full.csv   # Table 2 (channel estimates, about 3 min)
python evaluation/journal_figures.py results <run roots...>              # Figures 1-10 -> results/figures/
```

| article item | runs / script |
| --- | --- |
| Table 2 (estimates of the omission rate) | no training run; `evaluation/estimation_uncertainty.py` |
| Table 3 (experimental programme) | `kaggle/run_plan.py` |
| Table 4 (real labels) | `A_*`, `C_xlsr_base`, `C_mms_base` |
| Table 5 (controlled omissions) | `B_inj*` |
| Table 6 (paired differences) | `results/paired_journal.json` |
| Figure 1 (accuracy of the estimators) | no training run; `results/estimation_uncertainty.json` |
| Figure 2 (learned rate per epoch) | `log.csv` of `B_inj30_{tonic,learnHU,learnHU_nopen}`, `B_inj30_learnHU_nopen_s1` |
| Figure 3 (dev tone error per epoch) | `log.csv` of `B_inj30_{base,oracleT,estT,learnHU_nopen}` and their `_s1` |
| Figures 4–5 (paired differences, high-tone ratio) | `results/paired_journal.json`, `results/high_tone_ratio.json` |
| Figure 6 (dev gain per epoch) | `log.csv` of `B_inj30_{base,oracleT,estT,estTrev,learnHU_nopen,gce}` and their `_s1` |
| Figure 7 (test gains across settings) | `results/paired_journal.json` |
| Figures 8–9 (gain vs. omission rate, vs. assumed rate) | `results/paired_journal.json`, `results/high_tone_ratio.json` |
| Figure 10 (dev syllable error per epoch) | `log.csv` of `B_inj30_{base,oracleT,estT,estTrev,gce}` and their `_s1` |
| estimated channel | `--est_T cond` in `training/finetune.py`, `training/noise_estimation.py` |
| revised channel, GCE | `--revise_T`, `--gce_q` in `training/finetune.py`; `delta` in `models/finetune_model.py` |

## Repository layout

```
preprocessing/   text.py            NFD normalisation, syllabification, tone extraction
                 build_norm.py      normalised transcripts + text/tone audit
                 make_splits.py     speaker- and text-disjoint splits (seed 13)
                 select_subsets.py  dev15 subset, list of audio to fetch
                 select_large.py    nested 50 h / 100 h training subsets
                 pack_shards.py     WAV shards with a random-access index
                 fetch_audio.py     download archive, check SHA-256, extract needed WAVs, delete archive
                 tone_confusion_prior.py  natural tone-confusion channel from multiply-transcribed texts
models/          finetune_model.py  encoder + CTC head + tone-noise channel (fixed, estimated, revised or learned)
                 tonic.py           CTC heads, tone inventory, noise matrices
training/        finetune.py        end-to-end fine-tuning, noise injection, channels, label smoothing, GCE
                 noise_estimation.py  directional and symmetric channel estimators from repeated transcriptions
evaluation/      metrics.py         CER, WER, SER, TER (tone error on segmental hits), speaker bootstrap
                 paired_journal.py  paired speaker-cluster bootstrap of the article
                 high_tone_ratio.py high-tone marking ratio
                 estimation_uncertainty.py  bootstrap over texts of the channel estimates, independence check
                 journal_figures.py figures of the article
                 agree_eval.py, paired.py, report.py, measure_cost.py, audit_figures.py
kaggle/          00_prepare_data, 01_pilot, 02_train, 03_report notebooks, run_plan.py, 05_check_hf.py
colab/           colab_train.ipynb  the same runs on one Colab GPU
tools/           export_hf.py       conversion of a checkpoint to the Transformers format
data/splits_ids/ id + speaker_id of every split, and SHA-256 of the full split files
results/         paired_journal.json, high_tone_ratio.json, estimation_uncertainty.json, tone_confusion_prior.json,
                 figures/, colab_runs/ (11 A100 runs), audit/, and files of the earlier exploratory phase
docs/            method_fr.md (method notes, French), references.md
experiments/, scripts/, training/train.py, preprocessing/features.py: earlier exploratory phase (not used)
```

## Training code

`training/finetune.py` fine-tunes the whole encoder (mHuBERT-147, XLS-R, MMS-300M or any wav2vec2/HuBERT model) with a
CTC head and a tone-noise channel, with fp16, multi-GPU DDP, checkpoints and exact resume. It can also inject controlled,
speaker-dependent tone-annotation noise into the training labels. Notebooks and the run plan are in `kaggle/`
(see `kaggle/README.md`).

## Data notes

- 31,067 transcribed rows (prefix `unt_`) have their audio in the `audio_untranscribed_*` archives; `fetch_audio.py` handles this.
- `test_unseen` (60 speakers) and `agree` (700 multiply-transcribed texts) are used only for final evaluation.
- The hidden test set of the related Zindi challenge was never used.

## Citation

If you use this code, the run logs or the model, please cite the article:

```bibtex
@misc{mousse2026tonic,
  title         = {{ToNiC}: Tone-Noise Correction With Annotation Channels Estimated From Repeated Transcriptions for Fongbe Speech Recognition},
  author        = {Mousse, Mika{\"e}l A.},
  year          = {2026},
  eprint        = {2612.46020},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  doi           = {10.48550/arXiv.2612.46020},
  url           = {https://arxiv.org/abs/2612.46020}
}
```

See also `CITATION.cff`. Please also cite the JML corpus: Laleye et al. (2026), *JML: A Large-Scale Fongbe Speech Corpus for ASR and Tonal Modeling*, arXiv:2612.00019.
