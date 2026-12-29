# Notebooks and run plan (Kaggle and Colab)

Full fine-tuning of the speech encoder with a CTC head and a tone-noise channel (`training/finetune.py`). 29 of the 40
runs of the article were executed on Kaggle (2 x T4, 12 h sessions, about 30 GPU-hours per week) with these notebooks;
the other 11 were executed on one Colab A100 with `colab/colab_train.ipynb` (see the main README for the list).

| Notebook | Accelerator | Internet | Inputs | What it does |
| --- | --- | --- | --- | --- |
| `00_prepare_data` | None | On | — | splits (checked against the published SHA-256), nested 50 h / 100 h subsets, ~13 GB of WAV shards |
| `01_pilot` | GPU T4 x2 | On | 00 | 150 steps per encoder: speed, memory, GPU-hour estimate |
| `02_train` | GPU T4 x2 | On | 00 (+ its own previous version to resume) | runs listed in `RUNS`, resumable |
| `03_report` | None | On | every finished 02 version | per-run table with intervals |
| `04_export_hf` | None | On | 02 output with `C_xlsr_base` | conversion of the checkpoint to the Transformers format (`tools/export_hf.py`) |
| `05_check_hf` (`05_check_hf.py`) | None | On | 02 output | reloads the published model from the Hub and compares 40 transcriptions with the scored ones |

Run every notebook with **Save Version → Save & Run All** (batch mode: no idle timeout). `02_train` clones this
repository at the start of each session and prints the commit it used. The public notebooks, with their full logs:
https://www.kaggle.com/mousseangemikal/code.

## Run plan (`run_plan.py`)

`PLAN[run_id]` is the exact command line of each run. Identifiers used in the article:

| Block | Question in the article | Runs |
| --- | --- | --- |
| A | Do the released labels (natural noise) need correction? mHuBERT-147, train100 | `A_base_s{0,1,2}`, `A_tonic_s{0,1,2}` (learned, full), `A_fixedT_s{0,1}` (known natural channel) |
| B | Controlled H→U omissions at 10/20/30 %, mHuBERT-147, train50 | `B_inj{10,20,30}_{base,tonic,oracleT}`; seeds 1, 2 at 30 %, seed 1 at 20 % |
| B (30 %) | Channels without the true rate and other noise-robust training | `_estT` (ToNiC), `_estTsym`, `_learnHU`, `_learnHU_nopen`, `_misT15`, `_misT45`, `_ls`, `_estTrev`, `_gce` (+ `_s1` for `estT`, `learnHU_nopen`, `estTrev`, `gce`) |
| C | Other encoders, real labels | `C_xlsr_base`, `C_mms_base` |

The suffix `_tonic` is historical: in the article these runs are the channel learned jointly with the model
("learned, full"), and ToNiC is the fixed estimated channel (`_estT`).

Defined but never executed (not used in the article): `A_fixedT_s2`, `B_inj10_{base,oracleT}_s{1,2}`,
`B_inj20_{base,oracleT}_s2`, `C_mms_tonic`, `D_train{20,50}_{base,tonic}`, `E_fact_tonic`. `PRIORITY` and the hour
estimates in `run_plan.py` were used to plan the Kaggle sessions.

## Notes
- Dev and test labels are never corrupted; synthetic noise touches training labels only (`--inject_rate`).
- Resume requires the same number of GPUs as the interrupted session.
- `last.pt` is deleted when a run finishes, to stay under Kaggle's 20 GB output limit.
