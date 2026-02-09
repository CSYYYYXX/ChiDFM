#!/bin/bash
# ChiDFM MOSES Multi-GPU Distributed Training Script
# Uses 3 GPUs for DDP training
#
# Usage: bash scripts/train_moses_multi_gpu.sh [N_EPOCHS]
#
# Parameters:
#   N_EPOCHS - Number of training epochs (optional, default 300)

set -e

# ========================================
# Multi-GPU Setup
# ========================================
# Use all available GPUs (0,1,2)
export CUDA_VISIBLE_DEVICES=0,2,3
NUM_GPUS=3

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "ChiDFM MOSES Training (Multi-GPU DDP)"
echo "=============================================="
echo "Using GPUs: $CUDA_VISIBLE_DEVICES ($NUM_GPUS GPUs)"
echo ""
echo "Start time: $(date)"
echo ""

# ========================================
# Training Parameters
# ========================================
N_EPOCHS="${1:-300}"
BATCH_SIZE=256              # Batch size per GPU
# Effective batch size = 256 × 3 = 768
CHECK_VAL_EVERY=1
SAMPLE_EVERY_VAL=4
SAMPLES_TO_GENERATE=256
EXP_NAME="moses_ddp"

# WandB settings
WANDB_MODE="disabled"

echo "=============================================="
echo "Training config (Multi-GPU DDP):"
echo "  - Experiment name: $EXP_NAME"
echo "  - Dataset: MOSES (~1.58M molecules)"
echo "  - Number of GPUs: $NUM_GPUS"
echo "  - Batch size per GPU: $BATCH_SIZE"
echo "  - Effective batch size: $((BATCH_SIZE * NUM_GPUS))"
echo "  - Steps/epoch: $((1584663 / (BATCH_SIZE * NUM_GPUS)))"
echo "  - Epochs: $N_EPOCHS"
echo "  - Validation frequency: every $CHECK_VAL_EVERY epochs"
echo "  - WandB: $WANDB_MODE"
echo ""
echo "Estimated time: ~35 min/epoch (originally ~1.7 hours)"
echo "=============================================="
echo ""

# Create log directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/moses_ddp_train_${TIMESTAMP}.log"

echo "Log file: $LOG_FILE"
echo ""

# Multi-GPU training
nohup python src/main.py \
    +experiment=moses \
    general.name=$EXP_NAME \
    general.gpus=$NUM_GPUS \
    general.wandb=$WANDB_MODE \
    train.n_epochs=$N_EPOCHS \
    train.batch_size=$BATCH_SIZE \
    general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
    general.sample_every_val=$SAMPLE_EVERY_VAL \
    general.samples_to_generate=$SAMPLES_TO_GENERATE \
    > "$LOG_FILE" 2>&1 &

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
