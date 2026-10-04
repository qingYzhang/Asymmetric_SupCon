# EHR representation learning experiments

Code for supervised contrastive learning and downstream prediction experiments on longitudinal electronic health records. The main training path is `scripts/rep_1.py` (encoder pretraining) followed by `scripts/rep_2.py` (classifier training and evaluation). The original experiment workspace is `rep_learn`; this folder is a source-only copy prepared for version control.

## Repository layout

| Path | Purpose |
| --- | --- |
| `scripts/rep_1.py` | Supervised contrastive encoder training |
| `scripts/rep_2.py` | Downstream classifier training and testing |
| `scripts/nhird_task_create.py` | Spark task construction for NHIRD |
| `scripts/cancer_task_create.py` | Spark cancer screening task construction |
| `scripts/mimic.py` | MIMIC-IV task construction |
| `scripts/pretokenize_*.py` | NHIRD code and text tokenization helpers |
| `scripts/icd10toicd9.py` | ICD mapping helper |
| `experiments/` | Earlier model variants and analysis scripts, preserved for reference |
| `jobs/` | Portable Slurm example |

## Setup

Use Python 3.10 or newer. Install the dependencies in `requirements.txt`. Spark scripts also need a working Java and Spark installation; text tokenization needs access to the relevant model tokenizer. Set `WANDB_MODE=offline` if you want local experiment logs.

The repository contains no patient records, generated task splits, trained weights, or source vocabularies. NHIRD requires separately authorized access to the underlying data. MIMIC-IV requires the appropriate PhysioNet credentialed access. Supply local paths to these inputs at runtime. The code expects a vocabulary JSON with a `code2idx` mapping. The MIMIC builder also expects an ICD-10 to ICD-9 GEM CSV with `icd10cm` and `icd9cm` columns.

## Data preparation

Build MIMIC task splits (each output task directory contains `train_pure_text.pkl`, `valid_pure_text.pkl`, and `test_pure_text.pkl`):

```bash
python scripts/mimic.py \
  --mimic_dir /path/to/mimiciv/hosp \
  --mapping_csv /path/to/icd10toicd9gem.csv \
  --vocab_json /path/to/vocabulary.json \
  --output_dir /path/to/mimic_tasks
```

For NHIRD, `scripts/nhird_task_create.py --help` lists task choices and required inputs. It writes Spark output; convert your generated task data to the three pickle splits expected by the training scripts. This repository does not contain a conversion pipeline for that step, so the NHIRD path needs additional preparation before the training commands below can run.

## Train and evaluate

Set `DATA_DIR` to a directory containing the three pickle splits. Run these commands from the repository root:

```bash
export WANDB_MODE=offline
DATA_DIR=/path/to/task/splits
TASK=mortality

python scripts/rep_1.py --task "$TASK" --data_dir "$DATA_DIR" --out_dir checkpoints
python scripts/rep_2.py --task "$TASK" --data_dir "$DATA_DIR" \
  --pretrained_weights "checkpoints/best_supcon_encoder_${TASK}.pth" \
  --out_dir checkpoints --mode train
python scripts/rep_2.py --task "$TASK" --data_dir "$DATA_DIR" \
  --out_dir checkpoints --mode test
```

The default sequence length is 2048; training and evaluation must use the same `--block_size` and `--vocab_size`. Omit `--pretrained_weights` during classifier training for a random initialization baseline. For MIMIC length of stay, use task name `long_length_of_stay` to match the data builder's output directory.

## Release notes

This copy preserves the research code and has not been validated against the restricted datasets. The `experiments/` scripts are historical variants and may contain paths specific to the original computing environment. Paper title, citation, and license should be added when publication details are available.
