#!/usr/bin/env bash
# Unified vec2text training queue (2 x RTX 4090, 49 GiB each):
#   1. trains the pending *hypothesizer* (experiment=inversion) models in the
#      given order, resuming from the latest checkpoint already in the output
#      directory (`RESUME_FROM_CHECKPOINT=auto` inside train_vec2text_local.sh);
#   2. as soon as one hypothesizer finishes (train_results.json written), starts
#      the matching *corrector* stage (experiment=corrector) on top of it, using
#      the hypothesizer output directory as `--corrector_model_alias` (the
#      alias loader picks its newest checkpoint-* automatically).
#
# VRAM model (measured on this box):
#   hypothesizer (t5-base, bs=128, bf16, frozen embeddings)  ~24 GiB peak
#   corrector    (t5-base, bs=32,  bf16)                     ~16 GiB peak
# A card therefore hosts 1 hypothesizer + 1 corrector, or 2 correctors.
# Override the estimates with HYP_VRAM_MB / CORR_VRAM_MB / GPU_BUDGET_MB.
#
# Usage: bash scripts/scheduler/queue_vec2text_training.sh [embedder ...]
# Default order: ance contriever contriever-msmarco bge-m3 dpr-multi simlm
#                simlm-msmarco dpr-single
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="${LOG_DIR:-$REPO_ROOT/output/logs/manual}"
STATE_DIR="$LOG_DIR/.queue_state"
mkdir -p "$LOG_DIR" "$STATE_DIR"

POLL_SECONDS="${POLL_SECONDS:-60}"
GPU_BUDGET_MB="${GPU_BUDGET_MB:-45000}"   # usable VRAM per card (49140 - baseline/headroom)
HYP_VRAM_MB="${HYP_VRAM_MB:-24000}"
CORR_VRAM_MB="${CORR_VRAM_MB:-16000}"
CORR_BATCH_SIZE="${CORR_BATCH_SIZE:-32}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"

# Offline, cached environment for every child job.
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

log() { echo "[$(date '+%F %T')] $*"; }
hyp_dir()  { echo "$MODELS_ROOT/$1/t5-base_msmarco/hypothesizer"; }
corr_dir() { echo "$MODELS_ROOT/$1/t5-base_msmarco/corrector"; }

# Print "<gpu> <stage> <embedder code>" for each live training run.
# DataLoader workers inherit both cmdline and environment, so the per-PID lines
# are de-duplicated by `sort -u`.
scan_running() {
    local pid env out gpu stage code
    for pid in $(pgrep -f 'vec2text/run.py' 2>/dev/null); do
        env=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null) || continue
        out=$(printf '%s\n' "$env" | sed -n 's/^OUTPUT_DIR=//p' | head -1)
        gpu=$(printf '%s\n' "$env" | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)
        [[ -n "$out" && -n "$gpu" ]] || continue
        case "$out" in
            */corrector) stage=corrector ;;
            */hypothesizer) stage=hypothesizer ;;
            *) continue ;;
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

hyp_finished()  { [[ -f "$(hyp_dir "$1")/train_results.json" ]]; }
corr_finished() { [[ -f "$(corr_dir "$1")/train_results.json" ]]; }

attempts() {
    local f="$STATE_DIR/attempts_$1_$2.txt"
    if [[ -f "$f" ]]; then cat "$f"; else echo 0; fi
}
bump_attempts() {
    local f="$STATE_DIR/attempts_$1_$2.txt"
    local n=$(( $(attempts "$1" "$2") + 1 ))
    echo "$n" > "$f"
    echo "$n"
}

launch_hyp() {
    local code="$1" gpu="$2"
    local out n
    out="$(hyp_dir "$code")"
    n=$(bump_attempts hypothesizer "$code")
    mkdir -p "$out"
    log "GPU $gpu free -> launching HYPOTHESIZER $code (attempt $n/$MAX_ATTEMPTS, out=$out)"
    env CUDA_VISIBLE_DEVICES="$gpu" \
        NPROC_PER_NODE=1 \
        VEC2TEXT_NUM_PROC=6 \
        PYTHONUNBUFFERED=1 \
        OUTPUT_DIR="$out" \
        EXP_NAME="hyp_$code" \
        EXP_GROUP_NAME=manual_parallel \
        bash scripts/train_vec2text_local.sh \
            --embedder_model_code "$code" \
            --experiment inversion \
            > "$LOG_DIR/hyp_$code.log" 2>&1 &
    log "launched hypothesizer $code (wrapper pid $!, log $LOG_DIR/hyp_$code.log)"
}

launch_corr() {
    local code="$1" gpu="$2"
    local hyp out n
    hyp="$(hyp_dir "$code")"
    out="$(corr_dir "$code")"
    n=$(bump_attempts corrector "$code")
    mkdir -p "$out"
    log "GPU $gpu free -> launching CORRECTOR $code (attempt $n/$MAX_ATTEMPTS, alias=$hyp, out=$out)"
    env CUDA_VISIBLE_DEVICES="$gpu" \
        NPROC_PER_NODE=1 \
        VEC2TEXT_NUM_PROC=6 \
        PYTHONUNBUFFERED=1 \
        PER_DEVICE_TRAIN_BATCH_SIZE="$CORR_BATCH_SIZE" \
        PER_DEVICE_EVAL_BATCH_SIZE="$CORR_BATCH_SIZE" \
        OUTPUT_DIR="$out" \
        EXP_NAME="corr_$code" \
        EXP_GROUP_NAME=manual_parallel \
        bash scripts/train_vec2text_local.sh \
            --embedder_model_code "$code" \
            --experiment corrector \
            --corrector_model_alias "$hyp" \
            > "$LOG_DIR/corr_$code.log" 2>&1 &
    log "launched corrector $code (wrapper pid $!, log $LOG_DIR/corr_$code.log)"
}

# Single instance per repo.
exec 9>"$STATE_DIR/queue.lock"
if ! flock -n 9; then
    log "another queue instance already holds $STATE_DIR/queue.lock; exiting"
    exit 0
fi

log "queue order: ${ORDER[*]}"
log "budget/GPU=${GPU_BUDGET_MB} MiB (hyp=${HYP_VRAM_MB}, corr=${CORR_VRAM_MB}), poll=${POLL_SECONDS}s, log dir=$LOG_DIR"

while true; do
    declare -A used=()
    for gpu in 0 1; do used[$gpu]=$(vram_on_gpu "$gpu"); done
    running=$(scan_running)

    is_running() { printf '%s\n' "$running" | grep -qx "$1"; }

    pending=0
    # Corrector candidates first: they are the next stage of a finished hypothesizer.
    candidates=()
    for code in "${ORDER[@]}"; do
        if hyp_finished "$code" && ! corr_finished "$code"; then
            if is_running "0 corrector $code" || is_running "1 corrector $code"; then
                pending=$((pending + 1))
            elif (( $(attempts corrector "$code") < MAX_ATTEMPTS )); then
                candidates+=("corrector:$code:$CORR_VRAM_MB")
            fi
        fi
        if ! hyp_finished "$code"; then
            if is_running "0 hypothesizer $code" || is_running "1 hypothesizer $code"; then
                pending=$((pending + 1))
            elif (( $(attempts hypothesizer "$code") < MAX_ATTEMPTS )); then
                candidates+=("hypothesizer:$code:$HYP_VRAM_MB")
            fi
        fi
    done

    for c in "${candidates[@]:-}"; do
        [[ -n "$c" ]] || continue
        stage="${c%%:*}"
        rest="${c#*:}"
        code="${rest%%:*}"
        need="${rest##*:}"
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

    # Count how many stages of the requested order are complete.
    done_n=0; total_n=$(( ${#ORDER[@]} * 2 ))
    for code in "${ORDER[@]}"; do
        if hyp_finished "$code"; then done_n=$((done_n + 1)); fi
        if corr_finished "$code"; then done_n=$((done_n + 1)); fi
    done

    log "gpu0=${used[0]}MiB gpu1=${used[1]}MiB stages=$done_n/$total_n running: $(printf '%s' "$running" | tr '\n' ';')"

    if (( done_n == total_n )); then
        log "all hypothesizer + corrector stages finished"
        exit 0
    fi
    sleep "$POLL_SECONDS"
done
