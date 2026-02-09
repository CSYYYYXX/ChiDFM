#!/bin/bash
# ChiDFM CMCDS Sample Generation from Checkpoint Script
# Usage: bash scripts/sample_from_ckpt.sh <ckpt_path> [num_samples] [sample_steps] [GPU_ID]
#
# Parameters:
#   ckpt_path    - Model checkpoint path (required)
#   num_samples  - Number of samples to generate (optional, default 500)
#   sample_steps - Sampling steps (optional, default 500)
#   GPU_ID       - GPU ID to use (optional, default 0)
#
# Examples:
#   bash scripts/sample_from_ckpt.sh outputs/xxx/checkpoints/last.ckpt
#   bash scripts/sample_from_ckpt.sh outputs/xxx/checkpoints/last.ckpt 1000 500
#   bash scripts/sample_from_ckpt.sh outputs/xxx/checkpoints/last.ckpt 500 500 1  # Use GPU 1

set -e

# ========================================
# Parameter parsing
# ========================================
if [ -z "$1" ]; then
    echo "Error: Please provide a checkpoint path"
    echo ""
    echo "Usage: bash scripts/sample_from_ckpt.sh <ckpt_path> [num_samples] [sample_steps]"
    echo ""
    echo "Examples:"
    echo "  bash scripts/sample_from_ckpt.sh outputs/xxx/checkpoints/last.ckpt"
    echo "  bash scripts/sample_from_ckpt.sh outputs/xxx/checkpoints/last.ckpt 1000 500"
    echo ""
    echo "Available checkpoint locations:"
    find outputs -name "*.ckpt" -type f 2>/dev/null | head -20 || echo "  (No checkpoint files found)"
    exit 1
fi

CKPT_PATH="$1"
NUM_SAMPLES="${2:-10}"       # Default: generate 500 samples
SAMPLE_STEPS="${3:-1000}"      # Default: 1000 sampling steps
GPU_ID="${4:-0}"              # Default: use GPU 0

# Set GPU
export CUDA_VISIBLE_DEVICES=$GPU_ID

# Check if checkpoint file exists
if [ ! -f "$CKPT_PATH" ]; then
    echo "Error: Checkpoint file not found: $CKPT_PATH"
    exit 1
fi

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

echo "=============================================="
echo "ChiDFM CMCDS Sample Generation Script"
echo "Generate molecular samples from checkpoint"
echo "=============================================="
echo ""
echo "Start time: $(date)"
echo ""

# ========================================
# Sampling parameter configuration
# ========================================
SAMPLES_TO_SAVE=100           # Number of samples to save for visualization
CHAINS_TO_SAVE=10             # Number of generation chains to save

# WandB settings
WANDB_MODE="disabled"

echo "=============================================="
echo "Sampling configuration:"
echo "  - GPU: $GPU_ID (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
echo "  - Checkpoint: $CKPT_PATH"
echo "  - Number of samples: $NUM_SAMPLES"
echo "  - Sampling steps: $SAMPLE_STEPS"
echo "  - Samples to save: $SAMPLES_TO_SAVE"
echo "  - Chains to save: $CHAINS_TO_SAVE"
echo "=============================================="
echo ""

# Create log directory
mkdir -p logs

# Get timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="logs/sample_${TIMESTAMP}.log"

echo "Log file: $LOG_FILE"
echo ""

# Run sampling (using test_only mode)
# Note: Hydra path parameters need single quotes wrapping, with double quotes inside
# Must match training model config (use_feedback, stereo_embed_dim, etc.)
python src/main.py \
    +experiment=cmcds \
    general.wandb="$WANDB_MODE" \
    "general.test_only='$CKPT_PATH'" \
    sample.sample_steps="$SAMPLE_STEPS" \
    general.final_model_samples_to_generate="$NUM_SAMPLES" \
    general.final_model_samples_to_save="$SAMPLES_TO_SAVE" \
    general.final_model_chains_to_save="$CHAINS_TO_SAVE" \
    general.num_sanity_val_steps=0 \
    model.use_feedback=True \
    model.stereo_embed_dim=32 \
    model.clg.feedback_scale=0.1 \
    2>&1 | tee "$LOG_FILE"

echo ""
echo "=============================================="
echo "Sampling complete!"
echo ""
echo "Results location:"
echo "  - Log: $LOG_FILE"
echo "  - Output directory: outputs/ (find latest by timestamp)"
echo ""
echo "Generated files:"
echo "  - final_smiles_all.csv    # All generated SMILES"
echo "  - final_smiles_valid.csv  # Valid SMILES"
echo "  - chains/                 # Generation process visualization"
echo "=============================================="
