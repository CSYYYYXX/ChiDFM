#!/bin/bash
# ========================================
# Ablation experiment training script
# 
# Usage:
#   bash scripts/train_ablation_models.sh [ablation_type] [gpu_id]
#
# Parameters:
#   ablation_type: no_odd | no_tanh | no_gamma | standard_mlp | all
#   gpu_id: GPU ID (default 0)
#
# Examples:
#   bash scripts/train_ablation_models.sh no_odd 0      # Train no_odd on GPU 0
#   bash scripts/train_ablation_models.sh all           # Train all ablation models
#   bash scripts/train_ablation_models.sh parallel      # Parallel training (5 GPUs)
# ========================================

set -e

# Default parameters
ABLATION_TYPE=${1:-"all"}
GPU_ID=${2:-0}

# Activate conda environment
conda activate chidfm

# Project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Log directory
LOG_DIR="$PROJECT_ROOT/logs/ablation_training"
mkdir -p "$LOG_DIR"

# Timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ========================================
# Training function
# ========================================
train_ablation() {
    local ablation=$1
    local gpu=$2
    local log_file="$LOG_DIR/${ablation}_${TIMESTAMP}.log"
    
    echo "=========================================="
    echo "Starting ablation model training: $ablation"
    echo "GPU: $gpu"
    echo "Log: $log_file"
    echo "=========================================="
    
    CUDA_VISIBLE_DEVICES=$gpu python src/main.py \
        +experiment=cmcds_ablation_${ablation} \
        general.gpus=1 \
        general.wandb=disabled \
        2>&1 | tee "$log_file"
    
    echo "Training complete: $ablation"
}

# ========================================
# Parallel training function (5 GPUs)
# ========================================
train_parallel() {
    echo "=========================================="
    echo "Parallel training all ablation models (5 GPUs)"
    echo "=========================================="
    
    # Launch 4 ablation trainings in background
    CUDA_VISIBLE_DEVICES=0 python src/main.py +experiment=cmcds_ablation_no_odd general.gpus=1 general.wandb=disabled \
        2>&1 | tee "$LOG_DIR/no_odd_${TIMESTAMP}.log" &
    PID_NO_ODD=$!
    
    CUDA_VISIBLE_DEVICES=1 python src/main.py +experiment=cmcds_ablation_no_tanh general.gpus=1 general.wandb=disabled \
        2>&1 | tee "$LOG_DIR/no_tanh_${TIMESTAMP}.log" &
    PID_NO_TANH=$!
    
    CUDA_VISIBLE_DEVICES=2 python src/main.py +experiment=cmcds_ablation_no_gamma general.gpus=1 general.wandb=disabled \
        2>&1 | tee "$LOG_DIR/no_gamma_${TIMESTAMP}.log" &
    PID_NO_GAMMA=$!
    
    CUDA_VISIBLE_DEVICES=3 python src/main.py +experiment=cmcds_ablation_standard_mlp general.gpus=1 general.wandb=disabled \
        2>&1 | tee "$LOG_DIR/standard_mlp_${TIMESTAMP}.log" &
    PID_STANDARD_MLP=$!
    
    echo "Launched 4 training tasks:"
    echo "  - no_odd (GPU 0): PID $PID_NO_ODD"
    echo "  - no_tanh (GPU 1): PID $PID_NO_TANH"
    echo "  - no_gamma (GPU 2): PID $PID_NO_GAMMA"
    echo "  - standard_mlp (GPU 3): PID $PID_STANDARD_MLP"
    echo ""
    echo "GPU 4 reserved for other tasks or monitoring"
    echo ""
    echo "Waiting for all trainings to complete..."
    
    # Wait for all tasks to complete
    wait $PID_NO_ODD
    echo "✓ no_odd training complete"
    
    wait $PID_NO_TANH
    echo "✓ no_tanh training complete"
    
    wait $PID_NO_GAMMA
    echo "✓ no_gamma training complete"
    
    wait $PID_STANDARD_MLP
    echo "✓ standard_mlp training complete"
    
    echo ""
    echo "=========================================="
    echo "All ablation model training complete!"
    echo "=========================================="
}

# ========================================
# Main logic
# ========================================
case "$ABLATION_TYPE" in
    "no_odd")
        train_ablation "no_odd" "$GPU_ID"
        ;;
    "no_tanh")
        train_ablation "no_tanh" "$GPU_ID"
        ;;
    "no_gamma")
        train_ablation "no_gamma" "$GPU_ID"
        ;;
    "standard_mlp")
        train_ablation "standard_mlp" "$GPU_ID"
        ;;
    "all")
        echo "Training all ablation models sequentially..."
        train_ablation "no_odd" "$GPU_ID"
        train_ablation "no_tanh" "$GPU_ID"
        train_ablation "no_gamma" "$GPU_ID"
        train_ablation "standard_mlp" "$GPU_ID"
        echo "All ablation model training complete!"
        ;;
    "parallel")
        train_parallel
        ;;
    *)
        echo "Unknown ablation type: $ABLATION_TYPE"
        echo "Available options: no_odd | no_tanh | no_gamma | standard_mlp | all | parallel"
        exit 1
        ;;
esac
