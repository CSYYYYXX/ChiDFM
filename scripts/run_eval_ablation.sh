#!/bin/bash
# ========================================
# Ablation experiment chirality control evaluation - multi-GPU parallel
#
# Usage:
#   bash scripts/run_eval_ablation.sh [n_pairs] [n_gen_per_cond] [batch_size] [sample_steps]
#
# Default: 10 pairs, 100 molecules per condition, batch_size=100, 500 steps
# ========================================

set -e

# Parameters
N_PAIRS=${1:-100}
N_GEN=${2:-100}
BATCH_SIZE=${3:-100}
SAMPLE_STEPS=${4:-500}

# Activate environment
conda activate chidfm

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Output directory
OUTPUT_DIR="eval_results/ablation_chirality"
LOG_DIR="logs/eval_ablation"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ========================================
# Checkpoint paths (modify according to actual setup)
# ========================================

# Ablation models (use max epoch)
ABLATION_BASE="outputs/2026-02-06/04-52-34-cmcds"
CKPT_NO_ODD="${ABLATION_BASE}-cmcds_ablation_no_odd/checkpoints/cmcds_ablation_no_odd/epoch=999.ckpt"
CKPT_NO_TANH="${ABLATION_BASE}-cmcds_ablation_no_tanh/checkpoints/cmcds_ablation_no_tanh/epoch=999.ckpt"
CKPT_NO_GAMMA="${ABLATION_BASE}-cmcds_ablation_no_gamma/checkpoints/cmcds_ablation_no_gamma/epoch=999.ckpt"
CKPT_STD_MLP="${ABLATION_BASE}-cmcds_ablation_standard_mlp/checkpoints/cmcds_ablation_standard_mlp/epoch=999.ckpt"

echo "=========================================="
echo "Ablation experiment chirality control evaluation (4 ablation models)"
echo "=========================================="
echo "  Number of enantiomer pairs: $N_PAIRS"
echo "  Generations per condition: $N_GEN"
echo "  batch size: $BATCH_SIZE"
echo "  Sampling steps:   $SAMPLE_STEPS"
echo "  Output directory:   $OUTPUT_DIR"
echo ""
echo "  Models:"
echo "  [GPU 0] no_odd:       $CKPT_NO_ODD"
echo "  [GPU 1] no_tanh:      $CKPT_NO_TANH"
echo "  [GPU 2] no_gamma:     $CKPT_NO_GAMMA"
echo "  [GPU 3] standard_mlp: $CKPT_STD_MLP"
echo "=========================================="
echo ""

# Check if checkpoints exist
for ckpt in "$CKPT_NO_ODD" "$CKPT_NO_TANH" "$CKPT_NO_GAMMA" "$CKPT_STD_MLP"; do
    if [ ! -f "$ckpt" ]; then
        echo "Warning: not found $ckpt"
    fi
done

# ========================================
# Launch 4 evaluation tasks in parallel
# ========================================
echo "Launching 4 evaluation tasks..."

CUDA_VISIBLE_DEVICES=0 python scripts/eval_ablation_chirality.py \
    --ckpt_path "$CKPT_NO_ODD" --model_name no_odd \
    --n_pairs $N_PAIRS --n_gen_per_cond $N_GEN --batch_size $BATCH_SIZE --sample_steps $SAMPLE_STEPS \
    --gpu 0 --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_DIR/no_odd_${TIMESTAMP}.log" &
PID_NO_ODD=$!

CUDA_VISIBLE_DEVICES=1 python scripts/eval_ablation_chirality.py \
    --ckpt_path "$CKPT_NO_TANH" --model_name no_tanh \
    --n_pairs $N_PAIRS --n_gen_per_cond $N_GEN --batch_size $BATCH_SIZE --sample_steps $SAMPLE_STEPS \
    --gpu 0 --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_DIR/no_tanh_${TIMESTAMP}.log" &
PID_NO_TANH=$!

CUDA_VISIBLE_DEVICES=2 python scripts/eval_ablation_chirality.py \
    --ckpt_path "$CKPT_NO_GAMMA" --model_name no_gamma \
    --n_pairs $N_PAIRS --n_gen_per_cond $N_GEN --batch_size $BATCH_SIZE --sample_steps $SAMPLE_STEPS \
    --gpu 0 --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_DIR/no_gamma_${TIMESTAMP}.log" &
PID_NO_GAMMA=$!

CUDA_VISIBLE_DEVICES=3 python scripts/eval_ablation_chirality.py \
    --ckpt_path "$CKPT_STD_MLP" --model_name standard_mlp \
    --n_pairs $N_PAIRS --n_gen_per_cond $N_GEN --batch_size $BATCH_SIZE --sample_steps $SAMPLE_STEPS \
    --gpu 0 --output_dir "$OUTPUT_DIR" \
    2>&1 | tee "$LOG_DIR/standard_mlp_${TIMESTAMP}.log" &
PID_STD_MLP=$!

echo ""
echo "Launched 4 evaluation tasks:"
echo "  [GPU 0] no_odd:       PID $PID_NO_ODD"
echo "  [GPU 1] no_tanh:      PID $PID_NO_TANH"
echo "  [GPU 2] no_gamma:     PID $PID_NO_GAMMA"
echo "  [GPU 3] standard_mlp: PID $PID_STD_MLP"
echo ""
echo "Waiting for all evaluations to complete..."

# Wait for all tasks to complete
wait $PID_NO_ODD && echo "✓ no_odd evaluation complete" || echo "✗ no_odd evaluation failed"
wait $PID_NO_TANH && echo "✓ no_tanh evaluation complete" || echo "✗ no_tanh evaluation failed"
wait $PID_NO_GAMMA && echo "✓ no_gamma evaluation complete" || echo "✗ no_gamma evaluation failed"
wait $PID_STD_MLP && echo "✓ standard_mlp evaluation complete" || echo "✗ standard_mlp evaluation failed"

echo ""
echo "=========================================="
echo "All evaluations complete!"
echo "=========================================="

# Summarize all results
echo ""
echo "=========================================="
echo "Summary results"
echo "=========================================="
echo ""
printf "%-16s %10s %10s %10s %10s %8s %8s %8s\n" "Model" "R@c_R acc" "R@c_R std" "S@c_S acc" "S@c_S std" "Pref" "Flip" "Valid"
printf "%-16s %10s %10s %10s %10s %8s %8s %8s\n" "----------------" "----------" "----------" "----------" "----------" "--------" "--------" "--------"

for model_name in no_odd no_tanh no_gamma standard_mlp; do
    summary_file="$OUTPUT_DIR/${model_name}_summary.txt"
    if [ -f "$summary_file" ]; then
        r_acc=$(grep "R@c_R_acc" "$summary_file" | awk '{print $2}')
        r_std=$(grep "R@c_R_std" "$summary_file" | awk '{print $2}')
        s_acc=$(grep "S@c_S_acc" "$summary_file" | awk '{print $2}')
        s_std=$(grep "S@c_S_std" "$summary_file" | awk '{print $2}')
        pref=$(grep "Pref" "$summary_file" | awk '{print $2}')
        flip=$(grep "Flip" "$summary_file" | awk '{print $2}')
        valid=$(grep "Valid" "$summary_file" | awk '{print $2}')
        printf "%-16s %10s %10s %10s %10s %8s %8s %8s\n" "$model_name" "$r_acc" "$r_std" "$s_acc" "$s_std" "$pref" "$flip" "$valid"
    else
        printf "%-16s %10s\n" "$model_name" "(incomplete)"
    fi
done

echo ""
echo "Detailed results in: $OUTPUT_DIR/"
echo "Logs in: $LOG_DIR/"
