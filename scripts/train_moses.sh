#!/bin/bash
# ChiDFM MOSES Training Script
# Version without chiral branch
#
# Usage: bash scripts/train_moses.sh [GPU_ID] [N_EPOCHS] [RESUME_CKPT]
#
# Parameters:
#   GPU_ID      - GPU device ID to use (optional, default 0)
#   N_EPOCHS    - Number of training epochs (optional, default 300)
#   RESUME_CKPT - Checkpoint path to resume training from (optional, trains from scratch if omitted)
#
# Examples:
#   bash scripts/train_moses.sh              # Use default config
#   bash scripts/train_moses.sh 2 200        # GPU 2, 200 epochs
#   bash scripts/train_moses.sh 0 500 /path/to/epoch=199.ckpt  # Resume from checkpoint

set -e

# ========================================
# Parameter Setup
# ========================================
GPU_ID="${1:-0}"
N_EPOCHS="${2:-300}"
RESUME_CKPT="${3:-}"

export CUDA_VISIBLE_DEVICES=$GPU_ID

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "ChiDFM MOSES Training"
echo "=============================================="
echo "Using GPU: $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
if [ -n "$RESUME_CKPT" ]; then
    echo "Resume mode: continuing training from checkpoint"
    echo "Checkpoint: $RESUME_CKPT"
    # Check if checkpoint exists
    if [ ! -f "$RESUME_CKPT" ]; then
        echo "Error: Checkpoint does not exist: $RESUME_CKPT"
        exit 1
    fi
else
    echo "Training mode: training from scratch"
fi
echo ""
echo "Start time: $(date)"
echo ""

# ========================================
# Training Parameters
# ========================================
BATCH_SIZE=256
CHECK_VAL_EVERY=50
SAMPLE_EVERY_VAL=4
SAMPLES_TO_GENERATE=256
EXP_NAME="moses"

# WandB settings (online/offline/disabled)
WANDB_MODE="disabled"

echo "=============================================="
echo "Training config:"
echo "  - Experiment name: $EXP_NAME"
echo "  - Dataset: MOSES"
echo "  - Epochs: $N_EPOCHS"
echo "  - Batch size: $BATCH_SIZE"
echo "  - Validation frequency: every $CHECK_VAL_EVERY epochs"
echo "  - Sampling frequency: every $SAMPLE_EVERY_VAL validations"
echo "  - Validation samples: $SAMPLES_TO_GENERATE"
echo "  - WandB: $WANDB_MODE"
echo "  - Chiral branch: disabled (use_clg=False)"
echo "=============================================="
echo ""

# Create log directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/moses_train_${TIMESTAMP}.log"

echo "Log file: $LOG_FILE"
echo ""

# Run training in background
if [ -n "$RESUME_CKPT" ]; then
    # Resume training from checkpoint
    nohup python src/main.py \
        +experiment=moses \
        general.name=$EXP_NAME \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        general.sample_every_val=$SAMPLE_EVERY_VAL \
        general.samples_to_generate=$SAMPLES_TO_GENERATE \
        "general.resume='$RESUME_CKPT'" \
        > "$LOG_FILE" 2>&1 &
else
    # Train from scratch
    nohup python src/main.py \
        +experiment=moses \
        general.name=$EXP_NAME \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        general.sample_every_val=$SAMPLE_EVERY_VAL \
        general.samples_to_generate=$SAMPLES_TO_GENERATE \
        > "$LOG_FILE" 2>&1 &
fi

PID=$!
echo "Training process PID: $PID"
echo "Training started in background!"
echo ""
echo "View logs: tail -f $LOG_FILE"
echo "Stop training: kill $PID"
echo ""
echo "=============================================="

# Wait a few seconds to check if it started successfully
sleep 5
if ps -p $PID > /dev/null 2>&1; then
    echo "✅ Training process is running"
    echo ""
    echo "Latest log output:"
    echo "----------------------------------------------"
    tail -30 "$LOG_FILE" 2>/dev/null || echo "(Waiting for log output...)"
else
    echo "❌ Training process has exited, check logs:"
    tail -50 "$LOG_FILE"
fi
