#!/bin/bash
# ============================================
# MOSES dataset standard evaluation script
# ============================================
#
# Usage:
#   bash scripts/run_eval_moses.sh <checkpoint_path> [n_samples] [gpu_id]
#
# Parameters:
#   checkpoint_path: Model checkpoint path (required)
#   n_samples: Number of samples to generate (default: 10000)
#   gpu_id: GPU ID (default: 0)
#
# Examples:
#   # Basic usage
#   bash scripts/run_eval_moses.sh outputs/moses/checkpoints/epoch=499.ckpt
#
#   # Specify sample count
#   bash scripts/run_eval_moses.sh outputs/moses/checkpoints/epoch=499.ckpt 30000
#
#   # Specify GPU
#   bash scripts/run_eval_moses.sh outputs/moses/checkpoints/epoch=499.ckpt 10000 1
#
# Evaluation metrics:
#   - Valid ↑: Valid molecule ratio
#   - Unique ↑: Unique molecule ratio
#   - Novelty ↑: Novel molecule ratio
#   - Filters ↑: PAINS filter pass ratio
#   - FCD ↓: Fréchet ChemNet Distance
#   - SNN ↑: Symmetric Nearest Neighbor
#   - Scaf ↑: Scaffold novelty
#
# Run in background:
#   nohup bash scripts/run_eval_moses.sh /path/to/ckpt 10000 0 > /dev/null 2>&1 &

set -e

# ========================================
# Parameter parsing
# ========================================
CKPT_PATH=${1:?"Error: checkpoint path is required"}
N_SAMPLES=${2:-10000}
GPU_ID=${3:-0}
BATCH_SIZE=${4:-500}
SAMPLE_STEPS=${5:-500}

# ========================================
# Validate parameters
# ========================================
if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Checkpoint not found: $CKPT_PATH"
    exit 1
fi

# ========================================
# Log setup
# ========================================
mkdir -p logs/eval_moses
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# Extract short name from checkpoint path
CKPT_NAME=$(basename "$(dirname "$(dirname "$CKPT_PATH")")")
LOG_FILE="logs/eval_moses/${TIMESTAMP}_${CKPT_NAME}_n${N_SAMPLES}.log"

echo "Log file: $LOG_FILE"

# ========================================
# Run evaluation
# ========================================
{
    echo "=============================================="
    echo "MOSES Benchmark Evaluation"
    echo "=============================================="
    echo "Checkpoint: $CKPT_PATH"
    echo "Samples: $N_SAMPLES"
    echo "Batch size: $BATCH_SIZE"
    echo "Sample steps: $SAMPLE_STEPS"
    echo "GPU: $GPU_ID"
    echo "Log file: $LOG_FILE"
    echo ""
    echo "Start time: $(date)"
    echo "=============================================="
    echo ""

    # Set CUDA device
    export CUDA_VISIBLE_DEVICES=$GPU_ID

    # Run evaluation script
    python scripts/eval_moses.py \
        --ckpt_path "$CKPT_PATH" \
        --n_samples $N_SAMPLES \
        --batch_size $BATCH_SIZE \
        --sample_steps $SAMPLE_STEPS \
        --gpu 0

    echo ""
    echo "=============================================="
    echo "End time: $(date)"
    echo "=============================================="
} 2>&1 | tee "$LOG_FILE"

echo ""
echo "Log saved to: $LOG_FILE"
