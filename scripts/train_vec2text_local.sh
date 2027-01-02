#!/usr/bin/env bash
set -euo pipefail

# One-click local training launcher for vec2text embedding inversion.
#
# Supported embedders (pass with --embedder_model_code):
#   contriever, contriever-msmarco, dpr-multi, dpr-single,
#   e5-base-v2, ance, bge-m3, simlm, simlm-msmarco
# You can also pass an explicit local model directory or a Hugging Face repo id.
#
# Model lookup order:
#   1. An explicit path passed as --embedder_model_code (if it is a valid model dir).
#   2. Look for <MODEL_ROOT>/<code> and <MODEL_ROOT>/<repo_basename>, where
#      MODEL_ROOT defaults to <repo>/models/weights. The sibling UCP repo's
#      models/weights directory is also searched as a fallback.
#   3. If no complete local weights are found, download the matching HF repo with
#      scripts/hfd.sh into <MODEL_ROOT>/<repo_basename>.
#
# Examples:
#   bash scripts/train_vec2text_local.sh --embedder_model_code contriever-msmarco
#   bash scripts/train_vec2text_local.sh --embedder_model_code contriever
#   bash scripts/train_vec2text_local.sh --embedder_model_code dpr-multi
#   bash scripts/train_vec2text_local.sh --embedder_model_code e5-base-v2
#   bash scripts/train_vec2text_local.sh --embedder_model_code ance
#   bash scripts/train_vec2text_local.sh --embedder_model_code bge-m3
#   bash scripts/train_vec2text_local.sh --embedder_model_code simlm
#   bash scripts/train_vec2text_local.sh --embedder_model_code simlm-msmarco
#   bash scripts/train_vec2text_local.sh --embedder_model_code bge-m3 --use_frozen_embeddings_as_input 0
#
# Hyperparameters default to the original vec2text GTR-style recipe
# (t5-base decoder, msl=128, 16 repeat tokens, bs=128, lr=1e-3,
# constant_with_warmup, bf16, 100 epochs).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
echo "Using REPO_ROOT: $REPO_ROOT"

# Use the project's uv-managed virtualenv when available, so that a fresh machine
# can simply run `uv sync` and then execute this script directly.
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi
echo "Using PYTHON_BIN: $PYTHON_BIN"

# Inside Colab containers the NVIDIA driver libraries live in /usr/lib64-nvidia,
# which is not on the default loader path. Add it automatically when present.
if [[ -d /usr/lib64-nvidia && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib64-nvidia:"* ]]; then
    export LD_LIBRARY_PATH="/usr/lib64-nvidia${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

EXPERIMENT="${EXPERIMENT:-inversion}"
CORRECTOR_MODEL_ALIAS="${CORRECTOR_MODEL_ALIAS:-}"
CORRECTOR_MODEL_FROM_PRETRAINED="${CORRECTOR_MODEL_FROM_PRETRAINED:-}"
EMBEDDER_MODEL_CODE="${EMBEDDER_MODEL_CODE:-contriever-msmarco}"
LOCAL_MODEL_ROOT="${MODEL_ROOT:-${VEC2TEXT_MODEL_ROOT:-$REPO_ROOT/models/weights}}"
EXTRA_MODEL_ROOTS="${EXTRA_MODEL_ROOTS:-$REPO_ROOT/../unsupervised_corpus_poisoning/models/weights}"
DECODER_MODEL="${DECODER_MODEL:-t5-base}"
DATASET_NAME="${DATASET_NAME:-msmarco}"
MAX_SEQ_LENGTH="${MAX_SEQ_LENGTH:-128}"
NUM_REPEAT_TOKENS="${NUM_REPEAT_TOKENS:-16}"
PER_DEVICE_TRAIN_BATCH_SIZE="${PER_DEVICE_TRAIN_BATCH_SIZE:-128}"
PER_DEVICE_EVAL_BATCH_SIZE="${PER_DEVICE_EVAL_BATCH_SIZE:-128}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-100}"
LEARNING_RATE="${LEARNING_RATE:-0.001}"
LR_SCHEDULER_TYPE="${LR_SCHEDULER_TYPE:-constant_with_warmup}"
WARMUP_STEPS="${WARMUP_STEPS:-10000}"
EVAL_STEPS="${EVAL_STEPS:-20000}"
# Effective value is scaled by 32/batch_size in run_args.py (20000/10000 ->
# 5000/2500 steps at batch size 128). Saving writes ~3.1 GB (model + optimizer)
# to the slow 9p/drvfs mount (~20 s per save); at 500 steps that was ~17% of
# wall clock, at 2500 steps it is ~3%. save_steps must divide eval_steps
# because load_best_model_at_end=True.
SAVE_STEPS="${SAVE_STEPS:-10000}"
LOGGING_STEPS="${LOGGING_STEPS:-400}"
MAX_EVAL_SAMPLES="${MAX_EVAL_SAMPLES:-500}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
SEED="${SEED:-2024}"
USE_LESS_DATA="${USE_LESS_DATA:--1}"
EMBEDDER_NO_GRAD="${EMBEDDER_NO_GRAD:-1}"
USE_FROZEN_EMBEDDINGS_AS_INPUT="${USE_FROZEN_EMBEDDINGS_AS_INPUT:-1}"
EMBEDDER_POOLING="${EMBEDDER_POOLING:-auto}"
DYNAMIC_PADDING="${DYNAMIC_PADDING:-1}"
EMBEDDER_NORMALIZE="${EMBEDDER_NORMALIZE:-0}"
EMBEDDER_PREFIX="${EMBEDDER_PREFIX:-}"
# Mixed precision: BF16 by default (matches the original vec2text recipe).
BF16="${BF16:-1}"
FP16="${FP16:-0}"
USE_WANDB="${USE_WANDB:-0}"
DATALOADER_NUM_WORKERS="${DATALOADER_NUM_WORKERS:-8}"
# Number of processes for torchrun DDP. Defaults to the number of visible GPUs.
DEFAULT_NPROC="$(nvidia-smi -L 2>/dev/null | wc -l || true)"
NPROC_PER_NODE="${NPROC_PER_NODE:-${DEFAULT_NPROC:-1}}"
[[ "$NPROC_PER_NODE" =~ ^[0-9]+$ && "$NPROC_PER_NODE" -ge 1 ]] || NPROC_PER_NODE=1
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-auto}"
# Extra validation datasets: "none" (only the training dataset's validation split),
# "auto" (standard Hub datasets with local BEIR fallback), or a comma-separated
# list of local BEIR corpus names (e.g. "scifact,arguana").
VAL_DATASETS="${VAL_DATASETS:-none}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_ROOT/output/vec2text_models/$EMBEDDER_MODEL_CODE/decoder_$(basename "$DECODER_MODEL")}"
VEC2TEXT_CACHE="${VEC2TEXT_CACHE:-$REPO_ROOT/output/cache/inversion}"
HFD_TOOL="${HFD_TOOL:-auto}"
HFD_PROXYCHAINS="${HFD_PROXYCHAINS:-0}"
EXP_NAME="${EXP_NAME:-}"
EXP_GROUP_NAME="${EXP_GROUP_NAME:-}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/train_vec2text_local.sh [options]

Options:
  --embedder_model_code CODE     Embedder code, local model dir, or HF repo id
                                 (default: contriever-msmarco).
                                 Supported codes: contriever, contriever-msmarco,
                                 dpr-multi, dpr-single, e5-base-v2, ance, bge-m3,
                                 simlm, simlm-msmarco
  --model-root DIR               Local model root directory (default: <repo>/models/weights)
                                 Also configurable via MODEL_ROOT / VEC2TEXT_MODEL_ROOT.
  --experiment NAME              Experiment type: inversion | corrector | ... (default: inversion)
  --corrector_model_alias PATH_OR_ALIAS
                                 Path to a trained hypothesizer (zero-step model) output dir
                                 or directory of its final model; required for --experiment corrector
  --corrector_model_from_pretrained PATH_OR_ALIAS
                                 Alternatively load the hypothesizer via from_pretrained
  --decoder_model MODEL          Decoder seq2seq model (default: t5-base)
  --dataset_name NAME            Training dataset (default: msmarco; uses local
                                 corpus.jsonl from the sibling UCP repo when present)
  --max_seq_length N             Max sequence length (default: 128)
  --num_repeat_tokens N          Number of repeated embedding tokens (default: 16)
  --per_device_train_batch_size N
  --per_device_eval_batch_size N
  --gradient_accumulation_steps N
  --num_train_epochs N
  --learning_rate R
  --lr_scheduler_type TYPE
  --warmup_steps N
  --eval_steps N                 Scaled by 32 / global_batch_size inside run_args
  --save_steps N                 Scaled by 32 / global_batch_size inside run_args
  --logging_steps N
  --max_eval_samples N
  --seed N
  --embedder_no_grad 0|1         Freeze embedder and disable grads (default: 1)
  --use_frozen_embeddings_as_input 0|1
                                 Precompute embeddings once and train on them (default: 1)
  --embedder_pooling MODE        auto|mean|cls|pooler|last (default: auto)
  --embedder_normalize 0|1       L2-normalize embedder outputs (default: 0)
  --embedder_prefix PREFIX       Text prefix for embedder inputs (default: auto,
                                 e.g. 'passage' for e5-base-v2)
  --bf16                         Use bf16 mixed precision (default)
  --fp16                         Use fp16 mixed precision
  --fp32                         Disable mixed precision
  --use_wandb 0|1                Log to Weights & Biases (default: 0)
  --dataloader_num_workers N     DataLoader workers (default: 8)
  --nproc_per_node N             torchrun processes / GPUs (default: visible GPUs)
  --resume_from_checkpoint PATH|auto|none
                                 Resume from a checkpoint (default: auto)
  --val_datasets MODE            none|auto|name1,name2 (default: none)
  --output_dir DIR
  --vec2text_cache DIR           Dataset / frozen-embedding cache directory
  --exp_name NAME
  --exp_group_name NAME
  --use_less_data N              Limit dataset size for debugging (-1 = all)
  --hfd-tool auto|aria2c|wget    Download tool used by hfd.sh (default: auto)
  --hfd-proxy                    Wrap hfd.sh download with proxychains
  -h, --help                     Show this help
  --                             Pass all remaining arguments to vec2text/run.py

Environment overrides: PYTHON_BIN, MODEL_ROOT, EXTRA_MODEL_ROOTS, HFD_TOOL,
  HFD_PROXYCHAINS, FP16, BF16, USE_WANDB, DATALOADER_NUM_WORKERS, NPROC_PER_NODE,
  RESUME_FROM_CHECKPOINT, VAL_DATASETS, OUTPUT_DIR, VEC2TEXT_CACHE,
  VEC2TEXT_MSMARCO_CORPUS_PATH, VEC2TEXT_VAL_DATASETS, HF_HUB_OFFLINE.
EOF
}

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --embedder_model_code|--embedder-model-code|--embedder_model_name|--embedder-model-name)
            EMBEDDER_MODEL_CODE="${2:?Missing embedder model code}"; shift 2 ;;
        --model-root|--model_root) LOCAL_MODEL_ROOT="${2:?Missing model root}"; shift 2 ;;
        --decoder_model|--decoder-model) DECODER_MODEL="${2:?Missing decoder model}"; shift 2 ;;
        --experiment) EXPERIMENT="${2:?Missing experiment name}"; shift 2 ;;
        --corrector_model_alias|--corrector-model-alias) CORRECTOR_MODEL_ALIAS="${2:?Missing corrector model alias/path}"; shift 2 ;;
        --corrector_model_from_pretrained|--corrector-model-from-pretrained) CORRECTOR_MODEL_FROM_PRETRAINED="${2:?Missing corrector model alias/path}"; shift 2 ;;
        --dataset_name|--dataset-name) DATASET_NAME="${2:?Missing dataset name}"; shift 2 ;;
        --max_seq_length|--max-seq-length) MAX_SEQ_LENGTH="${2:?Missing value}"; shift 2 ;;
        --num_repeat_tokens|--num-repeat-tokens) NUM_REPEAT_TOKENS="${2:?Missing value}"; shift 2 ;;
        --per_device_train_batch_size|--per-device-train-batch-size) PER_DEVICE_TRAIN_BATCH_SIZE="${2:?Missing value}"; shift 2 ;;
        --per_device_eval_batch_size|--per-device-eval-batch-size) PER_DEVICE_EVAL_BATCH_SIZE="${2:?Missing value}"; shift 2 ;;
        --gradient_accumulation_steps|--gradient-accumulation-steps) GRADIENT_ACCUMULATION_STEPS="${2:?Missing value}"; shift 2 ;;
        --num_train_epochs|--num-train-epochs) NUM_TRAIN_EPOCHS="${2:?Missing value}"; shift 2 ;;
        --learning_rate|--learning-rate) LEARNING_RATE="${2:?Missing value}"; shift 2 ;;
        --lr_scheduler_type|--lr-scheduler-type) LR_SCHEDULER_TYPE="${2:?Missing value}"; shift 2 ;;
        --warmup_steps|--warmup-steps) WARMUP_STEPS="${2:?Missing value}"; shift 2 ;;
        --eval_steps|--eval-steps) EVAL_STEPS="${2:?Missing value}"; shift 2 ;;
        --save_steps|--save-steps) SAVE_STEPS="${2:?Missing value}"; shift 2 ;;
        --logging_steps|--logging-steps) LOGGING_STEPS="${2:?Missing value}"; shift 2 ;;
        --max_eval_samples|--max-eval-samples) MAX_EVAL_SAMPLES="${2:?Missing value}"; shift 2 ;;
        --save_total_limit|--save-total-limit) SAVE_TOTAL_LIMIT="${2:?Missing value}"; shift 2 ;;
        --seed) SEED="${2:?Missing value}"; shift 2 ;;
        --use_less_data|--use-less-data) USE_LESS_DATA="${2:?Missing value}"; shift 2 ;;
        --embedder_no_grad|--embedder-no-grad) EMBEDDER_NO_GRAD="${2:?Missing value}"; shift 2 ;;
        --use_frozen_embeddings_as_input|--use-frozen-embeddings-as-input) USE_FROZEN_EMBEDDINGS_AS_INPUT="${2:?Missing value}"; shift 2 ;;
        --embedder_pooling|--embedder-pooling) EMBEDDER_POOLING="${2:?Missing value}"; shift 2 ;;
        --dynamic_padding|--dynamic-padding) DYNAMIC_PADDING="${2:?Missing value}"; shift 2 ;;
        --embedder_normalize|--embedder-normalize) EMBEDDER_NORMALIZE="${2:?Missing value}"; shift 2 ;;
        --embedder_prefix|--embedder-prefix) EMBEDDER_PREFIX="${2:?Missing value}"; shift 2 ;;
        --bf16) BF16=1; FP16=0; shift 1 ;;
        --fp16) FP16=1; BF16=0; shift 1 ;;
        --fp32) FP16=0; BF16=0; shift 1 ;;
        --use_wandb|--use-wandb) USE_WANDB="${2:?Missing value}"; shift 2 ;;
        --dataloader_num_workers|--dataloader-num-workers) DATALOADER_NUM_WORKERS="${2:?Missing value}"; shift 2 ;;
        --nproc_per_node|--nproc-per-node) NPROC_PER_NODE="${2:?Missing value}"; shift 2 ;;
        --resume_from_checkpoint|--resume-from-checkpoint) RESUME_FROM_CHECKPOINT="${2:?Missing checkpoint path or auto/none}"; shift 2 ;;
        --val_datasets|--val-datasets) VAL_DATASETS="${2:?Missing value}"; shift 2 ;;
        --output_dir|--output-dir) OUTPUT_DIR="${2:?Missing value}"; shift 2 ;;
        --vec2text_cache|--vec2text-cache) VEC2TEXT_CACHE="${2:?Missing value}"; shift 2 ;;
        --exp_name|--exp-name) EXP_NAME="${2:?Missing value}"; shift 2 ;;
        --exp_group_name|--exp-group-name) EXP_GROUP_NAME="${2:?Missing value}"; shift 2 ;;
        --hfd-tool|--hfd_tool) HFD_TOOL="${2:?Missing hfd tool}"; shift 2 ;;
        --hfd-proxy|--hfd_proxy) HFD_PROXYCHAINS=1; shift 1 ;;
        -h|--help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ "$LOCAL_MODEL_ROOT" != /* ]]; then
    LOCAL_MODEL_ROOT="$REPO_ROOT/$LOCAL_MODEL_ROOT"
fi
LOCAL_MODEL_ROOT="${LOCAL_MODEL_ROOT%/}"
EXTRA_MODEL_ROOTS="${EXTRA_MODEL_ROOTS//:/ }"

declare -A EMBEDDER_HUB_IDS=(
    [contriever]="facebook/contriever"
    [contriever-msmarco]="facebook/contriever-msmarco"
    [contriever-msmacro]="facebook/contriever-msmarco"
    [dpr-multi]="facebook/dpr-ctx_encoder-multiset-base"
    [dpr-single]="facebook/dpr-ctx_encoder-single-nq-base"
    [e5-base-v2]="intfloat/e5-base-v2"
    [ance]="sentence-transformers/msmarco-roberta-base-ance-firstp"
    [bge-m3]="BAAI/bge-m3"
    [simlm]="intfloat/simlm-base-msmarco"
    [simlm-msmarco]="intfloat/simlm-base-msmarco-finetuned"
    # GTR is a T5 encoder with mean pooling + 2_Dense + L2 normalisation; loaded as
    # T5EncoderModel (see vec2text/models/model_utils.py) and resolved from the local
    # weights directory (sibling UCP repo) when present.
    [gtr-base]="sentence-transformers/gtr-t5-base"
    [gtr_base]="sentence-transformers/gtr-t5-base"
    [gtr-large]="sentence-transformers/gtr-t5-large"
    [gtr_large]="sentence-transformers/gtr-t5-large"
)

declare -A DECODER_HUB_IDS=(
    [t5-base]="google-t5/t5-base"
    [t5-large]="google-t5/t5-large"
    [t5-small]="google-t5/t5-small"
)

is_complete_model_dir() {
    local dir="$1"
    [[ -d "$dir" ]] || return 1
    [[ -f "$dir/config.json" ]] || return 1
    [[ -f "$dir/model.safetensors" || -f "$dir/pytorch_model.bin" \
        || -f "$dir/model.safetensors.index.json" || -f "$dir/pytorch_model.bin.index.json" ]]
}

find_local_model_dir() {
    local code="$1"
    local repo_id="$2"
    local root candidate
    for root in "$LOCAL_MODEL_ROOT" $EXTRA_MODEL_ROOTS; do
        [[ -d "$root" ]] || continue
        for candidate in "$root/$code" "$root/${repo_id##*/}"; do
            if is_complete_model_dir "$candidate"; then
                (cd "$candidate" && pwd)
                return 0
            fi
        done
    done
    return 1
}

download_model() {
    local repo_id="$1"
    local target_dir="$2"
    mkdir -p "$target_dir"
    local hfd_args=(--local-dir "$target_dir")
    if [[ "$HFD_TOOL" != "auto" ]]; then
        hfd_args+=(--tool "$HFD_TOOL")
    elif ! command -v aria2c >/dev/null 2>&1; then
        hfd_args+=(--tool wget)
    fi
    if [[ "$HFD_PROXYCHAINS" == "1" ]]; then
        proxychains bash "$REPO_ROOT/scripts/hfd.sh" "$repo_id" "${hfd_args[@]}"
    else
        bash "$REPO_ROOT/scripts/hfd.sh" "$repo_id" "${hfd_args[@]}"
    fi
}

# --- Resolve embedder model ---------------------------------------------------
EMBEDDER_MODEL_DIR=""
EMBEDDER_REPO_ID=""
if is_complete_model_dir "$EMBEDDER_MODEL_CODE"; then
    EMBEDDER_MODEL_DIR="$(cd "$EMBEDDER_MODEL_CODE" && pwd)"
fi
if [[ -z "$EMBEDDER_MODEL_DIR" ]]; then
    EMBEDDER_REPO_ID="${EMBEDDER_HUB_IDS[$EMBEDDER_MODEL_CODE]:-}"
    if [[ -z "$EMBEDDER_REPO_ID" && "$EMBEDDER_MODEL_CODE" == */* ]]; then
        # Allow an explicit HF repo id through the same option.
        EMBEDDER_REPO_ID="$EMBEDDER_MODEL_CODE"
    fi
    if [[ -n "$EMBEDDER_REPO_ID" ]]; then
        EMBEDDER_MODEL_DIR="$(find_local_model_dir "$EMBEDDER_MODEL_CODE" "$EMBEDDER_REPO_ID" || true)"
    fi
fi
if [[ -z "$EMBEDDER_MODEL_DIR" && -z "$EMBEDDER_REPO_ID" ]]; then
    echo "Unsupported embedder_model_code: $EMBEDDER_MODEL_CODE" >&2
    usage
    exit 1
fi
if [[ -z "$EMBEDDER_MODEL_DIR" ]]; then
    TARGET_DIR="$LOCAL_MODEL_ROOT/${EMBEDDER_REPO_ID##*/}"
    echo "Local embedder weights for '$EMBEDDER_MODEL_CODE' not found." >&2
    echo "Downloading $EMBEDDER_REPO_ID to $TARGET_DIR with hfd.sh ..." >&2
    download_model "$EMBEDDER_REPO_ID" "$TARGET_DIR"
    if ! is_complete_model_dir "$TARGET_DIR"; then
        echo "Download finished but no complete model was found at: $TARGET_DIR" >&2
        exit 1
    fi
    EMBEDDER_MODEL_DIR="$TARGET_DIR"
fi

# --- Resolve decoder model ----------------------------------------------------
DECODER_REPO_ID=""
DECODER_MODEL_DIR=""
if is_complete_model_dir "$DECODER_MODEL"; then
    DECODER_MODEL_DIR="$(cd "$DECODER_MODEL" && pwd)"
fi
if [[ -z "$DECODER_MODEL_DIR" ]]; then
    DECODER_REPO_ID="${DECODER_HUB_IDS[$DECODER_MODEL]:-}"
    if [[ -z "$DECODER_REPO_ID" && "$DECODER_MODEL" == */* ]]; then
        DECODER_REPO_ID="$DECODER_MODEL"
    fi
    if [[ -n "$DECODER_REPO_ID" ]]; then
        DECODER_MODEL_DIR="$(find_local_model_dir "$DECODER_MODEL" "$DECODER_REPO_ID" || true)"
    fi
fi
if [[ -z "$DECODER_MODEL_DIR" && -z "$DECODER_REPO_ID" ]]; then
    echo "Unsupported decoder_model: $DECODER_MODEL" >&2
    usage
    exit 1
fi
if [[ -z "$DECODER_MODEL_DIR" ]]; then
    TARGET_DIR="$LOCAL_MODEL_ROOT/${DECODER_REPO_ID##*/}"
    echo "Local decoder weights for '$DECODER_MODEL' not found." >&2
    echo "Downloading $DECODER_REPO_ID to $TARGET_DIR with hfd.sh ..." >&2
    download_model "$DECODER_REPO_ID" "$TARGET_DIR"
    if ! is_complete_model_dir "$TARGET_DIR"; then
        echo "Download finished but no complete model was found at: $TARGET_DIR" >&2
        exit 1
    fi
    DECODER_MODEL_DIR="$TARGET_DIR"
fi

# --- Environment --------------------------------------------------------------
export USE_HUB_KERNELS=NO
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
# BaseTrainer.__init__ calls evaluate.load() for accuracy/sacrebleu/rouge, which
# resolves its metric scripts through the HF cache. With HF_HOME unset it looks in an
# empty ~/.cache and then blocks on an outbound HTTPS connect (TCP stays in SYN-SENT
# forever, so HF_HUB_OFFLINE=1 does not save us) and the job never reaches training.
if [[ -z "${HF_HOME:-}" && -d "$REPO_ROOT/../models/modules" ]]; then
    export HF_HOME="$(cd "$REPO_ROOT/../models" && pwd)"
fi
# Never let `evaluate` touch the network: with HF_EVALUATE_OFFLINE unset it tries
# the Hub first and each metric load can stall for minutes before falling back.
export HF_EVALUATE_OFFLINE="${HF_EVALUATE_OFFLINE:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}}"
export VEC2TEXT_CACHE
export VEC2TEXT_VAL_DATASETS="$VAL_DATASETS"
export TOKENIZERS_PARALLELISM=false

# Prefer the local msmarco corpus shipped with the sibling UCP repo (offline-friendly).
if [[ -z "${VEC2TEXT_MSMARCO_CORPUS_PATH:-}" ]]; then
    UCP_MSMARCO="$REPO_ROOT/../unsupervised_corpus_poisoning/datasets/msmarco/corpus.jsonl"
    if [[ -f "$UCP_MSMARCO" ]]; then
        export VEC2TEXT_MSMARCO_CORPUS_PATH="$UCP_MSMARCO"
    fi
fi

echo "experiment: $EXPERIMENT"
echo "embedder_model_code: $EMBEDDER_MODEL_CODE"
echo "embedder_model_path: $EMBEDDER_MODEL_DIR"
echo "decoder_model: $DECODER_MODEL"
echo "decoder_model_path: $DECODER_MODEL_DIR"
echo "output_dir: $OUTPUT_DIR"
echo "vec2text_cache: $VEC2TEXT_CACHE"
echo "val_datasets: $VAL_DATASETS"
echo "resume_from_checkpoint: $RESUME_FROM_CHECKPOINT"

cd "$REPO_ROOT"

AMP_ARGS=()
if [[ "$FP16" == "1" ]]; then
    AMP_ARGS+=(--fp16)
elif [[ "$BF16" == "1" ]]; then
    AMP_ARGS+=(--bf16)
fi

RESUME_ARGS=()
RESUME_VALUE="$(printf '%s' "$RESUME_FROM_CHECKPOINT" | tr '[:upper:]' '[:lower:]')"
if [[ -n "$RESUME_FROM_CHECKPOINT" ]]; then
    RESUME_ARGS+=(--resume_from_checkpoint "$RESUME_FROM_CHECKPOINT")
fi
if [[ "$RESUME_VALUE" == "none" || "$RESUME_VALUE" == "false" || "$RESUME_VALUE" == "no" ]]; then
    RESUME_ARGS+=(--overwrite_output_dir)
fi

ARGS=(
    --experiment "$EXPERIMENT"
    --model_name_or_path "$DECODER_MODEL_DIR"
    --embedder_model_name "$EMBEDDER_MODEL_DIR"
    --embedder_pooling "$EMBEDDER_POOLING"
    --embedder_normalize "$EMBEDDER_NORMALIZE"
    --dynamic_padding "$DYNAMIC_PADDING"
    --dataset_name "$DATASET_NAME"
    --max_seq_length "$MAX_SEQ_LENGTH"
    --num_repeat_tokens "$NUM_REPEAT_TOKENS"
    --per_device_train_batch_size "$PER_DEVICE_TRAIN_BATCH_SIZE"
    --per_device_eval_batch_size "$PER_DEVICE_EVAL_BATCH_SIZE"
    --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS"
    --num_train_epochs "$NUM_TRAIN_EPOCHS"
    --learning_rate "$LEARNING_RATE"
    --lr_scheduler_type "$LR_SCHEDULER_TYPE"
    --warmup_steps "$WARMUP_STEPS"
    --eval_steps "$EVAL_STEPS"
    --save_steps "$SAVE_STEPS"
    --logging_steps "$LOGGING_STEPS"
    --max_eval_samples "$MAX_EVAL_SAMPLES"
    --save_total_limit "$SAVE_TOTAL_LIMIT"
    --seed "$SEED"
    --use_less_data "$USE_LESS_DATA"
    --embedder_no_grad "$EMBEDDER_NO_GRAD"
    --use_frozen_embeddings_as_input "$USE_FROZEN_EMBEDDINGS_AS_INPUT"
    --use_wandb "$USE_WANDB"
    --dataloader_num_workers "$DATALOADER_NUM_WORKERS"
    --output_dir "$OUTPUT_DIR"
    "${AMP_ARGS[@]}"
    "${RESUME_ARGS[@]}"
)

if [[ -n "$EMBEDDER_PREFIX" ]]; then
    ARGS+=(--embedder_prefix "$EMBEDDER_PREFIX")
fi
if [[ -n "$CORRECTOR_MODEL_ALIAS" ]]; then
    ARGS+=(--corrector_model_alias "$CORRECTOR_MODEL_ALIAS")
fi
if [[ -n "$CORRECTOR_MODEL_FROM_PRETRAINED" ]]; then
    ARGS+=(--corrector_model_from_pretrained "$CORRECTOR_MODEL_FROM_PRETRAINED")
fi
if [[ -n "$EXP_NAME" ]]; then
    ARGS+=(--exp_name "$EXP_NAME")
fi
if [[ -n "$EXP_GROUP_NAME" ]]; then
    ARGS+=(--exp_group_name "$EXP_GROUP_NAME")
fi
if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    ARGS+=("${EXTRA_ARGS[@]}")
fi

if [[ "$NPROC_PER_NODE" -gt 1 ]]; then
    echo "Launching DDP with $NPROC_PER_NODE processes..."
    exec "$PYTHON_BIN" -m torch.distributed.run \
        --standalone --nnodes=1 --nproc_per_node="$NPROC_PER_NODE" \
        vec2text/run.py "${ARGS[@]}"
else
    exec "$PYTHON_BIN" vec2text/run.py "${ARGS[@]}"
fi
