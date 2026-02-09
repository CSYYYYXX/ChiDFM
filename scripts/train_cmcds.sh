#!/bin/bash
# ChiDFM CMCDS Training Script
# Usage: bash scripts/train_cmcds.sh [GPU_ID]
#
# Parameters:
#   GPU_ID - GPU device ID to use (optional, default 0)

set -e

# ========================================
# GPU Setup
# ========================================
GPU_ID="${1:-0}"  # Default: GPU 0
export CUDA_VISIBLE_DEVICES=$GPU_ID

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "ChiDFM CMCDS Training Script"
echo "=============================================="
echo "Using GPU: $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo ""
echo "Start time: $(date)"
echo ""

# Training parameters (modify as needed)
N_EPOCHS=100             # Number of epochs (for testing; set to 3000 for full training)
BATCH_SIZE=32            # Batch size
SAMPLE_STEPS=100         # Sampling steps (more steps = slower but better quality)
CHECK_VAL_EVERY=50       # Validate every N epochs
SAMPLES_TO_GENERATE=50   # Number of samples to generate during validation

echo "Training config:"
echo "  - Epochs: $N_EPOCHS"
echo "  - Batch size: $BATCH_SIZE"
echo "  - Sampling steps: $SAMPLE_STEPS"
echo "  - Validation frequency: every $CHECK_VAL_EVERY epochs"
echo ""

# Create log directory
mkdir -p logs

# Run training
# general.num_sanity_val_steps=0 disables initial sanity check (skips validation sampling)
# sample.sample_steps overrides sampling steps
python src/main.py \
    +experiment=cmcds \
    general.wandb=disabled \
    train.n_epochs=$N_EPOCHS \
    train.batch_size=$BATCH_SIZE \
    general.check_val_every_n_epochs=$CHECK_VAL_EVERY \
    sample.sample_steps=$SAMPLE_STEPS \
    general.samples_to_generate=$SAMPLES_TO_GENERATE \
    general.num_sanity_val_steps=0 \
    2>&1 | tee logs/cmcds_train_$(date +%Y%m%d_%H%M%S).log

echo ""
echo "=============================================="
echo "Training complete!"
echo "End time: $(date)"
echo "=============================================="
