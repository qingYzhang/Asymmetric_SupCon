#!/bin/bash
#SBATCH --job-name=ehr-rep-learn
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --gres=gpu:1

set -euo pipefail
: "${DATA_DIR:?Set DATA_DIR to a directory with train/valid/test_pure_text.pkl}"
: "${TASK:?Set TASK to the prediction task name}"

cd "${SLURM_SUBMIT_DIR:-.}"
export WANDB_MODE="${WANDB_MODE:-offline}"
OUT_DIR="${OUT_DIR:-checkpoints}"

python scripts/rep_1.py --task "$TASK" --data_dir "$DATA_DIR" --out_dir "$OUT_DIR"
python scripts/rep_2.py --task "$TASK" --data_dir "$DATA_DIR" \
  --pretrained_weights "$OUT_DIR/best_supcon_encoder_${TASK}.pth" \
  --out_dir "$OUT_DIR" --mode train
python scripts/rep_2.py --task "$TASK" --data_dir "$DATA_DIR" \
  --out_dir "$OUT_DIR" --mode test
