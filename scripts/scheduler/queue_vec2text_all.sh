#!/usr/bin/env bash
# Unified vec2text training queue: runs the pending hypothesizers and, once a
# hypothesizer finishes (final weights + train_results.json written), starts the
# matching corrector stage for that embedder.
#
# Why a new script: after the WSL migration the old output/logs directories are
# read-only (NTFS ACL: Users = ReadAndExecute, chmod/icacls denied), so every job
# writes to fresh *_v2 directories that are created with writable permissions.
# Resumable embedders (ance / bge-m3 / dpr-single) pick up their latest checkpoint
# from the old `hypothesizer/` directory via RESUME_FROM_CHECKPOINT.
#
# Capacity model (2 x RTX 4090, 49 GiB each):
#   hypothesizer (t5-base, bs=128, bf16, frozen embeddings) ~22 GiB
#   corrector    (t5-base, bs=32,  bf16)                    ~16 GiB
# so a GPU takes 2 hypothesizers (44 GiB) or 1 hypothesizer + 1 corrector (38 GiB)
# or 2 correctors (32 GiB); the budget below keeps ~3 GiB headroom.
#
# Usage: bash scripts/scheduler/queue_vec2text_all.sh [embedder ...]
# Default order: ance contriever contriever-msmarco bge-m3 dpr-multi simlm simlm-msmarco dpr-single
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="${LOG_DIR:-$REPO_ROOT/output/logs/manual_v2}"
mkdir -p "$LOG_DIR"

POLL_SECONDS="${POLL_SECONDS:-60}"
GPU_BUDGET_MB="${GPU_BUDGET_MB:-46000}"
HYP_VRAM_MB="${HYP_VRAM_MB:-22000}"
CORR_VRAM_MB="${CORR_VRAM_MB:-16000}"
CORR_BATCH_SIZE="${CORR_BATCH_SIZE:-32}"

# Offline, writable-cache environment for every child job.
export HF_HOME="${HF_HOME:-/mnt/d/wfy/models}"
export HF_HUB_OFFLINE=1
export HF_EVALUATE_OFFLINE=1
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$REPO_ROOT/output/hf_datasets_cache}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-offline}"

if [[ $# -gt 0 ]]; then
    ORDER=("$@")
else
    ORDER=(ance contriever contriever-msmarco bge-m3 dpr-multi simlm simlm-msmarco dpr-single)
fi

MODELS_ROOT="$REPO_ROOT/output/vec2text_models"
HYP_DIR_NAME="hypothesizer_v2"
CORR_DIR_NAME="corrector_v2"

log() { echo "[$(date '+%F %T')] $*"; }

old_hyp_dir() { echo "$MODELS_ROOT/$1/t5-base_msmarco/hypothesizer"; }
hyp_dir()     { echo "$MODELS_ROOT/$1/t5-base_msmarco/$HYP_DIR_NAME"; }
corr_dir()    { echo "$MODELS_ROOT/$1/t5-base_msmarco/$CORR_DIR_NAME"; }

# Print "<gpu> <stage> <embedder code>" for every live vec2text training run.
# DataLoader workers inherit cmdline + env, so the output is de-duplicated.
scan_running() {
    local pid env out gpu stage code
    for pid in $(pgrep -f 'vec2text/run.py' 2>/dev/null); do
        env=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null) || continue
        out=$(printf '%s\n' "$env" | sed -n 's/^OUTPUT_DIR=//p' | head -1)
        gpu=$(printf '%s\n' "$env" | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)
        [[ -n "$out" && -n "$gpu" ]] || continue
        case "$out" in
            */"$CORR_DIR_NAME"*) stage=corrector ;;
            *) stage=hypothesizer ;;
        esac
        code=$(printf '%s\n' "$out" | sed -n 's#.*/vec2text_models/\([^/]*\)/.*#\1#p' | head -1)
        [[ -n "$code" ]] && echo "$gpu $stage $code"
    done | sort -u
}

vram_on_gpu() {
    local want="$1"
    scan_running | awk -v g="$want" -v h="$HYP_VRAM_MB" -v c="$CORR_VRAM_MB" \
        '$1 == g { total += ($2 == "corrector" ? c : h) } END { print total + 0 }'
}

latest_old_checkpoint() {
    local dir
    dir="$(old_hyp_dir "$1")"
    ls -d "$dir"/checkpoint-* 2>/dev/null | sort -V | tail -1
}

hyp_finished() {
    local d
    d="$(hyp_dir "$1")"
    [[ -f "$d/train_results.json" ]] && return 0
    [[ -f "$d/model.safetensors" || -f "$d/pytorch_model.bin" ]] && [[ -f "$d/trainer_state.json" ]] && return 0
    return 1
}

launch_hyp() {
    local code="$1" gpu="$2" out resume ckpt
    out="$(hyp_dir "$code")"
    ckpt="$(latest_old_checkpoint "$code")"
    resume="auto"
    [[ -n "$ckpt" ]] && resume="$ckpt"
    log "GPU $gpu free -> launching HYPOTHESIZER $code (resume=$resume, out=$out)"
    env CUDA_VISIBLE_DEVICES="$gpu" \
        NPROC_PER_NODE=1 \
        VEC2TEXT_NUM_PROC=6 \
        PYTHONUNBUFFERED=1 \
        OUTPUT_DIR="$out" \
        EXP_NAME="hyp_$code" \
        EXP_GROUP_NAME=manual_parallel \
        RESUME_FROM_CHECKPOINT="$resume" \
        bash scripts/train_vec2text_local.sh \
            --embedder_model_code "$code" \
            --experiment inversion \
            > "$LOG_DIR/hyp_$code.log" 2>&1 &
    touch "$LOG_DIR/.hyp_started_$code"
    log "launched hypothesizer $code (wrapper pid $!)"
}

launch_corr() {
    local code="$1" gpu="$2" hyp out
    hyp="$(hyp_dir "$code")"
    out="$(corr_dir "$code")"
    log "GPU $gpu free -> launching CORRECTOR $code (corrector_model_alias=$hyp, out=$out)"
    env CUDA_VISIBLE_DEVICES="$gpu" \
        NPROC_PER_NODE=1 \
        VEC2TEXT_NUM_PROC=6 \
        PYTHONUNBUFFERED=1 \
        PER_DEVICE_TRAIN_BATCH_SIZE="$CORR_BATCH_SIZE" \
        PER_DEVICE_EVAL_BATCH_SIZE="$CORR_BATCH_SIZE" \
        OUTPUT_DIR="$out" \
        EXP_NAME="corr_$code" \
        EXP_GROUP_NAME=manual_parallel \
        RESUME_FROM_CHECKPOINT=auto \
        bash scripts/train_vec2text_local.sh \
            --embedder_model_code "$code" \
            --experiment corrector \
            --corrector_model_alias "$hyp" \
            > "$LOG_DIR/corr_$code.log" 2>&1 &
    touch "$LOG_DIR/.corr_started_$code"
    log "launched corrector $code (wrapper pid $!)"
}

log "queue order: ${ORDER[*]}"
log "budget per GPU: ${GPU_BUDGET_MB} MiB (hyp=${HYP_VRAM_MB}, corr=${CORR_VRAM_MB}), poll ${POLL_SECONDS}s"
log "log dir: $LOG_DIR ; datasets cache: $HF_DATASETS_CACHE"

while true; do
    declare -A used=()
    for gpu in 0 1; do used[$gpu]=$(vram_on_gpu "$gpu"); done

    # Correctors first (they are the next stage of a finished hypothesizer),
    # then the pending hypothesizers in the requested order.
    cands=()
    for code in "${ORDER[@]}"; do
        if hyp_finished "$code" && [[ ! -f "$LOG_DIR/.corr_started_$code" ]]; then
            cands+=("corrector:$code")
        fi
    done
    for code in "${ORDER[@]}"; do
        if [[ ! -f "$LOG_DIR/.hyp_started_$code" ]]; then
            cands+=("hypothesizer:$code")
        fi
    done

    for c in "${cands[@]:-}"; do
        [[ -n "$c" ]] || continue
        stage="${c%%:*}"
        code="${c##*:}"
        need="$HYP_VRAM_MB"
        [[ "$stage" == "corrector" ]] && need="$CORR_VRAM_MB"
        for gpu in 0 1; do
            if (( used[$gpu] + need <= GPU_BUDGET_MB )); then
                if [[ "$stage" == "corrector" ]]; then
                    launch_corr "$code" "$gpu"
                else
                    launch_hyp "$code" "$gpu"
                fi
                used[$gpu]=$(( used[$gpu] + need ))
                break
            fi
        done
    done

    log "gpu0=${used[0]}MiB gpu1=${used[1]}MiB running: $(scan_running | tr '\n' ';')"
    sleep "$POLL_SECONDS"
done
