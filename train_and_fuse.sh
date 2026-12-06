#!/usr/bin/env bash
# LoRA fine-tune Qwen2.5-0.5B-Instruct-4bit (or BASE_MODEL) on data/{train,valid}.jsonl, then
# fuse the adapter into a standalone model at models/nepali-translit-0.5b (or FUSED_PATH).
#
# Every knob can be overridden from the environment, e.g.:
#   ITERS=3000 LORA_RANK=32 ./train_and_fuse.sh
#   SKIP_TRAIN=1 ./train_and_fuse.sh      # only re-fuse an existing adapter
#   RESUME_ADAPTER=adapters/nepali-translit/0000300_adapters.safetensors ITERS=1200 ./train_and_fuse.sh
#                                         # continue an interrupted run from a checkpoint
#                                         # (the optimizer restarts, so it warms up again over 100 updates)
#   GRAD_CHECKPOINT=1 ./train_and_fuse.sh # lowest memory (8 GB Macs), ~30% slower
set -euo pipefail
cd "$(dirname "$0")"

if [[ -f .venv/bin/activate ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

BASE_MODEL="${BASE_MODEL:-mlx-community/Qwen2.5-0.5B-Instruct-4bit}"
DATA_DIR="${DATA_DIR:-data}"
ADAPTER_PATH="${ADAPTER_PATH:-adapters/nepali-translit}"
FUSED_PATH="${FUSED_PATH:-models/nepali-translit-0.5b}"

# Hyperparameters for a short seq2seq mapping task.
# ITERS counts optimizer updates. Effective batch = BATCH_SIZE x GRAD_ACCUM = 16, so
# 24k rows = 1500 updates per epoch and 2200 updates is ~1.5 epochs (~1.75 h on an M4).
# v4 used 32k rows and ITERS=3000.
# Micro-batches of 8 keep peak GPU memory well under what a 16 GB Mac can spare
# (batch 16 hit a Metal out-of-memory error on an M4/16 GB).
ITERS="${ITERS:-2200}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-0}"
RESUME_ADAPTER="${RESUME_ADAPTER:-}"
NUM_LAYERS="${NUM_LAYERS:-24}"          # Qwen2.5-0.5B has 24 blocks: adapt all of them (char-level task).
LEARNING_RATE="${LEARNING_RATE:-1e-4}"  # 2e-4 diverged to NaN on the 24k Aksharantar mix
# A resumed run starts with a fresh AdamW state, so it warms up again (shorter, since the
# adapter is already trained). Lower LEARNING_RATE (e.g. 5e-5) if a resume drifts upward.
if [[ -n "${RESUME_ADAPTER:-}" ]]; then
  WARMUP="${WARMUP:-100}"
else
  WARMUP="${WARMUP:-200}"
fi
LORA_RANK="${LORA_RANK:-16}"
LORA_SCALE="${LORA_SCALE:-20.0}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-384}"   # longest generated rows are ~250 tokens
STEPS_PER_EVAL="${STEPS_PER_EVAL:-200}"
SAVE_EVERY="${SAVE_EVERY:-300}"
SEED="${SEED:-0}"

for f in "$DATA_DIR/train.jsonl" "$DATA_DIR/valid.jsonl"; do
  if [[ ! -s "$f" ]]; then
    echo "error: $f is missing. Run: python generate_dataset.py" >&2
    exit 1
  fi
done

# mlx_lm counts iterations (and eval/save intervals) in micro-batches.
MICRO_ITERS=$(( ITERS * GRAD_ACCUM ))
MICRO_EVAL=$(( STEPS_PER_EVAL * GRAD_ACCUM ))
MICRO_SAVE=$(( SAVE_EVERY * GRAD_ACCUM ))
GC_BOOL=false
[[ "$GRAD_CHECKPOINT" == "1" ]] && GC_BOOL=true

if [[ -n "$RESUME_ADAPTER" && ! -f "$RESUME_ADAPTER" ]]; then
  echo "error: RESUME_ADAPTER=$RESUME_ADAPTER does not exist" >&2
  exit 1
fi
if [[ -n "$RESUME_ADAPTER" ]]; then
  # Training overwrites the adapter folder; keep the checkpoint we resume from safe.
  mkdir -p "$ADAPTER_PATH"
  if [[ "$(cd "$(dirname "$RESUME_ADAPTER")" && pwd)/$(basename "$RESUME_ADAPTER")" != "$(pwd)/$ADAPTER_PATH/resume_from.safetensors" ]]; then
    cp "$RESUME_ADAPTER" "$ADAPTER_PATH/resume_from.safetensors"
  fi
  RESUME_ADAPTER="$ADAPTER_PATH/resume_from.safetensors"
fi

mkdir -p "$ADAPTER_PATH" "$(dirname "$FUSED_PATH")"
CONFIG_FILE="$ADAPTER_PATH/train_config.yaml"

# The YAML carries settings that have no CLI flag (LoRA rank/scale/dropout, LR schedule).
# CLI flags below override matching YAML keys.
cat > "$CONFIG_FILE" <<EOF
model: "$BASE_MODEL"
train: true
fine_tune_type: lora
optimizer: adamw
optimizer_config:
  adamw:
    weight_decay: 0.01
data: "$DATA_DIR"
seed: $SEED
num_layers: $NUM_LAYERS
batch_size: $BATCH_SIZE
grad_accumulation_steps: $GRAD_ACCUM
iters: $MICRO_ITERS
val_batches: 25
learning_rate: $LEARNING_RATE
steps_per_report: 20
steps_per_eval: $MICRO_EVAL
save_every: $MICRO_SAVE
adapter_path: "$ADAPTER_PATH"
max_seq_length: $MAX_SEQ_LENGTH
mask_prompt: true
grad_checkpoint: $GC_BOOL
lora_parameters:
  keys: ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
  rank: $LORA_RANK
  scale: $LORA_SCALE
  dropout: $LORA_DROPOUT
lr_schedule:
  name: cosine_decay
  warmup: $WARMUP
  warmup_init: 1e-6
  arguments: [$LEARNING_RATE, $ITERS, 1e-6]
EOF

if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  echo "==> LoRA fine-tuning $BASE_MODEL"
  echo "    updates=$ITERS (micro-batches=$MICRO_ITERS) batch=${BATCH_SIZE}x${GRAD_ACCUM} layers=$NUM_LAYERS lr=$LEARNING_RATE rank=$LORA_RANK"
  [[ -n "$RESUME_ADAPTER" ]] && echo "    resuming from $RESUME_ADAPTER"
  extra=()
  [[ -n "$RESUME_ADAPTER" ]] && extra+=(--resume-adapter-file "$RESUME_ADAPTER")
  [[ "$GRAD_CHECKPOINT" == "1" ]] && extra+=(--grad-checkpoint)
  start=$(date +%s)
  python -m mlx_lm lora \
    --config "$CONFIG_FILE" \
    --model "$BASE_MODEL" \
    --train \
    --data "$DATA_DIR" \
    --iters "$MICRO_ITERS" \
    --batch-size "$BATCH_SIZE" \
    --grad-accumulation-steps "$GRAD_ACCUM" \
    --num-layers "$NUM_LAYERS" \
    --learning-rate "$LEARNING_RATE" \
    --adapter-path "$ADAPTER_PATH" \
    --max-seq-length "$MAX_SEQ_LENGTH" \
    --mask-prompt \
    ${extra[@]+"${extra[@]}"}
  echo "==> Training finished in $(( $(date +%s) - start ))s"
fi

if [[ ! -f "$ADAPTER_PATH/adapters.safetensors" ]]; then
  echo "error: no adapter weights at $ADAPTER_PATH/adapters.safetensors" >&2
  exit 1
fi

echo "==> Checking adapter weights for NaN/Inf"
python - "$ADAPTER_PATH/adapters.safetensors" <<'PY'
import sys
import mlx.core as mx
w = mx.load(sys.argv[1])
bad = [k for k, v in w.items() if bool(mx.any(mx.isnan(v) | mx.isinf(v)))]
if bad:
    sys.exit(f"error: adapter has NaN/Inf in {len(bad)} tensors (training diverged). "
             "Resume from an earlier checkpoint with a lower LEARNING_RATE.")
print(f"    {len(w)} tensors OK")
PY

echo "==> Fusing adapter into $FUSED_PATH (stays 4-bit quantised)"
rm -rf "$FUSED_PATH"
python -m mlx_lm fuse \
  --model "$BASE_MODEL" \
  --adapter-path "$ADAPTER_PATH" \
  --save-path "$FUSED_PATH"

# Make the training system prompt the chat template's default, so callers that send only a
# user message (e.g. Hugging Face's generic MLX snippet) get the prompt the model was trained on.
if [[ -f "$FUSED_PATH/chat_template.jinja" ]]; then
  python - "$FUSED_PATH/chat_template.jinja" <<'PY'
import sys
from pathlib import Path
from common import SYSTEM_PROMPT
p = Path(sys.argv[1])
s = p.read_text(encoding="utf-8")
p.write_text(s.replace("You are Qwen, created by Alibaba Cloud. You are a helpful assistant.", SYSTEM_PROMPT),
             encoding="utf-8")
PY
fi

# Ship the speculative-decoding draft lexicon with the model so the folder is self-contained.
if [[ -f "$DATA_DIR/draft_lexicon.json" ]]; then
  cp "$DATA_DIR/draft_lexicon.json" "$FUSED_PATH/draft_lexicon.json"
fi

echo "==> Fused model size: $(du -sh "$FUSED_PATH" | cut -f1)"

echo "==> Smoke test"
python server.py --model "$FUSED_PATH" --text "oe bhai k gardai? bhat khais ta?"

cat <<EOF

Done. Next:
  python server.py --benchmark     # latency + accuracy on 10 tricky sentences
  python server.py                 # start the daemon on 127.0.0.1:8765
EOF
