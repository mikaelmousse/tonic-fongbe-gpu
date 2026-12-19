# GPU phase on Kaggle

Full fine-tuning of the speech encoder with flat CTC and ToNiC (`training/finetune.py`), run on Kaggle (2 x T4,
12 h sessions, about 30 GPU-hours per week).

| Notebook | Accelerator | Internet | Inputs | What it does |
| --- | --- | --- | --- | --- |
| `00_prepare_data` | None | On | — | splits (checked against the paper's SHA-256), nested 50 h / 100 h subsets, ~13 GB of WAV shards |
| `01_pilot` | GPU T4 x2 | On | 00 | 150 steps per encoder: speed, memory, GPU-hour estimate of the plan |
| `02_train` | GPU T4 x2 | On | 00 (+ its own previous version to resume) | runs listed in `RUNS`, resumable |
| `03_report` | None | On | every finished 02 version | CIs, paired differences, seed means, synthetic-noise table |

Run every notebook with **Save Version → Save & Run All** (batch mode: no idle timeout).

## Run plan (`run_plan.py`)

| Block | Question | Runs |
| --- | --- | --- |
| A | Does ToNiC help when the encoder can memorise label noise? mHuBERT-147, 100 h | baseline, ToNiC, fixed-T x 3 seeds |
| B | Does ToNiC recover clean tones under controlled, speaker-dependent H→U noise (10/20/30 %)? 50 h | baseline vs ToNiC per rate |
| C | Does it transfer to a larger encoder? MMS-300M, 100 h | baseline vs ToNiC |
| D | Data scaling, 20 h and 50 h | baseline vs ToNiC |
| E | Factorised head with ToNiC (optional) | 1 run |

`PRIORITY` orders the runs so that the first ~25 GPU-hours already answer the main question (A seed 0 + B 20 %).
Hours in `run_plan.py` are placeholders until `01_pilot` has measured the real speed.

## Notes
- Dev labels are never corrupted; synthetic noise touches training labels only (`--inject_rate`).
- Resume requires the same number of GPUs as the interrupted session.
- `last.pt` is deleted when a run finishes, to stay under Kaggle's 20 GB output limit.
