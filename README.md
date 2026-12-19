# ToNiC-GPU — full fine-tuning study of tonal annotation noise for Fongbe ASR

This repository holds the **GPU study** that follows the frugal CPU study of ToNiC.
The CPU study (paper under review) and its code are frozen in a separate repository:
`https://github.com/mikaelmousse/tonic-fongbe`, release `v1.0`. Please cite both if you use this code.

What is new here:
- `training/finetune.py`, `models/finetune_model.py`: end-to-end fine-tuning of the speech encoder
  (mHuBERT-147, MMS-300M or any wav2vec2/HuBERT model) with flat or factorised CTC and ToNiC, fp16, two-GPU DDP,
  checkpoints and exact resume across Kaggle sessions;
- controlled, speaker-dependent synthetic tone-annotation noise (`--inject_rate`, `--inject_mode`);
- nested 50 h / 100 h training sets (`preprocessing/select_large.py`) and WAV shards with random access
  (`preprocessing/pack_shards.py`);
- Kaggle notebooks and the run plan in `kaggle/` (see `kaggle/README.md`).

The splits are identical to those of the CPU study (checked against `data/splits_ids/SHA256SUMS_full_splits`).
The CPU-phase code (`training/train.py`, `scripts/`) and its results (`experiments/E0_fbank` ... `E9_fixedT_flat`,
`results/`) are kept as the reference baseline of the frozen-encoder setting.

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
