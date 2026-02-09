#!/bin/bash
# ChiDFM CMCDS Multi-GPU Distributed Training Script
# Uses multiple GPUs for DDP training to accelerate chiral conditional generation model training
#
# Usage: 
#   bash scripts/train_cmcds_multi_gpu.sh [GPU_LIST] [N_EPOCHS] [RESUME_CKPT]
#
# Parameters:
#   GPU_LIST    - Comma-separated GPU device IDs (optional, default "0,1,2,3")
#   N_EPOCHS    - Number of training epochs (optional, default 3000)
#   RESUME_CKPT - Checkpoint path to resume training from (optional)
#
# Examples:
#   bash scripts/train_cmcds_multi_gpu.sh                          # 4 GPUs, 3000 epochs
#   bash scripts/train_cmcds_multi_gpu.sh "0,1" 2000               # 2 GPUs, 2000 epochs
#   bash scripts/train_cmcds_multi_gpu.sh "0,1,2" 3000 /path/ckpt  # 3 GPUs, resume from checkpoint

set -e

# ========================================
# Multi-GPU Setup
# ========================================
GPU_LIST="${1:-0,1,2,3}"
export CUDA_VISIBLE_DEVICES=$GPU_LIST

# Count number of GPUs
NUM_GPUS=$(echo $GPU_LIST | tr ',' '\n' | wc -l)

# ========================================
# Training Parameters
# ========================================
N_EPOCHS="${2:-3000}"
RESUME_CKPT="${3:-}"

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "ChiDFM CMCDS Training (Multi-GPU DDP)"
echo "=============================================="
echo "Using GPUs: $GPU_LIST ($NUM_GPUS GPUs)"
if [ -n "$RESUME_CKPT" ]; then
    echo "Resume mode: continuing training from checkpoint"
    echo "Checkpoint: $RESUME_CKPT"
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
# Training Config
# ========================================
BATCH_SIZE=64              # Batch size per GPU
# Effective batch size = 128 × NUM_GPUS
SAMPLE_STEPS=500           # Sampling steps
CHECK_VAL_EVERY=100         # Validate every N epochs
SAMPLES_TO_GENERATE=64     # Number of samples to generate during validation
EXP_NAME="cmcds_ddp"

# WandB settings
WANDB_MODE="disabled"

# Mixed precision training (for speedup)
PRECISION="16-mixed"

echo "=============================================="
echo "Training config (Multi-GPU DDP + FP16):"
echo "  - Experiment name: $EXP_NAME"
echo "  - Dataset: CMCDS (chiral conditional generation)"
echo "  - Number of GPUs: $NUM_GPUS"
echo "  - Batch size per GPU: $BATCH_SIZE"
echo "  - Effective batch size: $((BATCH_SIZE * NUM_GPUS))"
echo "  - Epochs: $N_EPOCHS"
echo "  - Sampling steps: $SAMPLE_STEPS"
echo "  - Validation frequency: every $CHECK_VAL_EVERY epochs"
echo "  - Precision: $PRECISION"
echo "  - WandB: $WANDB_MODE"
echo "=============================================="
echo ""

# Create log directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/cmcds_ddp_train_${TIMESTAMP}.log"

echo "Log file: $LOG_FILE"
echo ""

# Build training command
if [ -n "$RESUME_CKPT" ]; then
    # Resume training from checkpoint
    # -u: disable stdout buffering to ensure real-time log output
    nohup python -u src/main.py \
        +experiment=cmcds \
        general.name=$EXP_NAME \
        general.gpus=$NUM_GPUS \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        +train.precision=$PRECISION \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        sample.sample_steps=$SAMPLE_STEPS \
        general.samples_to_generate=$SAMPLES_TO_GENERATE \
        "general.resume='$RESUME_CKPT'" \
        > "$LOG_FILE" 2>&1 &
else
    # Train from scratch
    # -u: disable stdout buffering to ensure real-time log output
    nohup python -u src/main.py \
        +experiment=cmcds \
        general.name=$EXP_NAME \
        general.gpus=$NUM_GPUS \
        general.wandb=$WANDB_MODE \
        train.n_epochs=$N_EPOCHS \
        train.batch_size=$BATCH_SIZE \
        +train.precision=$PRECISION \
        general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
        sample.sample_steps=$SAMPLE_STEPS \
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
