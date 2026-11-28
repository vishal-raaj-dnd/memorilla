#!/usr/bin/env bash
# Run Ablation 1 (Baseline vs. Slot-Orthogonality) on a single 24GB AWS GPU (g6.2xlarge / g5.2xlarge).
# Usage:
#   MODE=pilot bash scripts/run_ablation1_aws.sh   # 1-epoch pilot (baseline + ablation)
#   MODE=full  bash scripts/run_ablation1_aws.sh   # Resume/run full 5 epochs (baseline + ablation)
#   MODE=eval  bash scripts/run_ablation1_aws.sh   # Evaluate saved checkpoints on pmv2
# Optional env vars:
#   USE_4BIT=true|false   (default: false; set true if unquantized bfloat16 OOMs on 24GB)
#   SEED=23               (default: 23)
#   INIT_CKPT=checkpoints/stage3
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-$REPO_DIR/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Error: Python binary not found at $PYTHON_BIN" >&2
  exit 1
fi

MODE="${MODE:-pilot}"
USE_4BIT="${USE_4BIT:-false}"
SEED="${SEED:-23}"
INIT_CKPT="${INIT_CKPT:-checkpoints/stage3}"

if [[ ! -d "$INIT_CKPT" && ! -f "$INIT_CKPT" ]]; then
  echo "Error: Initial checkpoint not found at '$INIT_CKPT'." >&2
  echo "Download stage3 first with huggingface-cli / python." >&2
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false

COMMON_ARGS=(
  --config configs/ablation1_pmv2.yaml
  --init_memory "$INIT_CKPT"
  --devices 1
  --strategy auto
  --dtype bfloat16
  --attn_implementation sdpa
  --seed "$SEED"
)

if [[ "$USE_4BIT" == "true" ]]; then
  COMMON_ARGS+=(--load_in_4bit true --batch_size 2 --gradient_accumulation_steps 8)
else
  COMMON_ARGS+=(--load_in_4bit false --batch_size 1 --gradient_accumulation_steps 16)
fi

run_train() {
  local name="$1"
  local ortho_weight="$2"
  local out_dir="$3"
  shift 3
  local extra_args=("$@")

  echo "=========================================="
  echo "Starting $name (slot_ortho_weight=$ortho_weight) -> $out_dir"
  echo "=========================================="
  "$PYTHON_BIN" train.py \
    "${COMMON_ARGS[@]}" \
    --slot_ortho_weight "$ortho_weight" \
    --output_dir "$out_dir" \
    "${extra_args[@]}"
}

case "$MODE" in
  pilot)
    run_train "Baseline Pilot" "0.0" "runs/baseline_pmv2" --max_epochs 1 --val_check_interval 0.25
    run_train "Ablation 1 Pilot" "0.05" "runs/ablation1_pmv2" --max_epochs 1 --val_check_interval 0.25
    ;;
  full)
    run_train "Baseline Full (5 epochs)" "0.0" "runs/baseline_pmv2" --max_epochs 5 --val_check_interval 0.5
    run_train "Ablation 1 Full (5 epochs)" "0.05" "runs/ablation1_pmv2" --max_epochs 5 --val_check_interval 0.5
    ;;
  eval)
    EPOCH_TAG="${EPOCH_TAG:-epoch-00}"
    echo "Evaluating $EPOCH_TAG on pmv2..."
    "$PYTHON_BIN" evaluate.py --benchmark pmv2 --checkpoint "runs/baseline_pmv2/$EPOCH_TAG" --output_dir "results/baseline_pmv2_$EPOCH_TAG" --gpu_memory_utilization 0.85
    "$PYTHON_BIN" evaluate.py --benchmark pmv2 --checkpoint "runs/ablation1_pmv2/$EPOCH_TAG" --output_dir "results/ablation1_pmv2_$EPOCH_TAG" --gpu_memory_utilization 0.85
    ;;
  *)
    echo "Unknown MODE='$MODE'. Use MODE=pilot, MODE=full, or MODE=eval." >&2
    exit 1
    ;;
esac
