#!/bin/bash
# QM9 Training Script (no CLG module, standard molecule generation)
# Usage: bash scripts/train_qm9.sh [GPU_ID] [RESUME_CKPT]
#
# Parameters:
#   GPU_ID      - GPU device ID to use (optional, default 0)
#   RESUME_CKPT - Checkpoint path to resume training from (optional, trains from scratch if omitted)
#
# Examples:
#   bash scripts/train_qm9.sh                    # GPU 0, train from scratch
#   bash scripts/train_qm9.sh 1                  # GPU 1, train from scratch
#   bash scripts/train_qm9.sh 0 /path/to/ckpt   # GPU 0, resume from checkpoint
#
# Common resume example:
#   bash scripts/train_qm9.sh 2 outputs/2026-01-13/16-27-51-qm9-qm9_no_h/checkpoints/qm9_no_h/epoch=799.ckpt

set -e

# ========================================
# Parameter Setup
# ========================================
GPU_ID="${1:-0}"          # Default: GPU 0
RESUME_CKPT="${2:-}"      # Checkpoint path to resume training (empty = train from scratch)

export CUDA_VISIBLE_DEVICES=$GPU_ID

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "QM9 Training Script (No CLG)"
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
N_EPOCHS=2000            # Number of epochs
BATCH_SIZE=1024          # Batch size (QM9 molecules are small, can use large batch)
SAMPLE_STEPS=500         # Sampling steps
CHECK_VAL_EVERY=200       # Validate every N epochs
SAMPLES_TO_GENERATE=100  # Number of samples to generate during validation

# WandB settings (online/offline/disabled)
WANDB_MODE="disabled"    # Change to "online" to enable cloud monitoring

echo "=============================================="
echo "Training config:"
echo "  - Dataset: QM9 (no hydrogen)"
echo "  - CLG module: disabled"
echo "  - Epochs: $N_EPOCHS"
echo "  - Batch size: $BATCH_SIZE"  
echo "  - Sampling steps: $SAMPLE_STEPS"
echo "  - Validation frequency: every $CHECK_VAL_EVERY epochs"
echo "  - Validation samples: $SAMPLES_TO_GENERATE"
echo "  - WandB: $WANDB_MODE"
echo "=============================================="
echo ""

# Create log directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/qm9_train_${TIMESTAMP}.log"

echo "Log file: $LOG_FILE"
echo ""

# Run training in background (using nohup to prevent interruption on disconnect)
if [ -n "$RESUME_CKPT" ]; then
    # Resume training from checkpoint
    nohup python src/main.py \
        +experiment=qm9_no_h \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        sample.sample_steps=$SAMPLE_STEPS \
        general.samples_to_generate=$SAMPLES_TO_GENERATE \
        general.num_sanity_val_steps=0 \
        "general.resume='$RESUME_CKPT'" \
        > "$LOG_FILE" 2>&1 &
else
    # Train from scratch
    nohup python src/main.py \
        +experiment=qm9_no_h \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        sample.sample_steps=$SAMPLE_STEPS \
        general.samples_to_generate=$SAMPLES_TO_GENERATE \
        general.num_sanity_val_steps=0 \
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
