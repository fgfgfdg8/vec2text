#!/usr/bin/env bash
# Queue for the remaining vec2text hypothesizers (default: dpr-multi, dpr-single).
#
# A hypothesizer run (t5-base decoder, bs=128, msl=128, 16 repeat tokens, bf16,
# frozen embeddings) peaks at ~21 GiB of VRAM, so one 49 GiB GPU can host at most
# two concurrent runs without OOM. This queue tracks the runs already occupying a
# slot and starts the pending embedders as soon as one of them exits, which keeps
# the hyperparameters at their defaults (no batch-size shrinking).
#
# Usage: bash scripts/scheduler/queue_vec2text_hypothesizers.sh dpr-multi dpr-single
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/output/logs/manual"
mkdir -p "$LOG_DIR"

MAX_PER_GPU="${MAX_PER_GPU:-2}"
POLL_SECONDS="${POLL_SECONDS:-120}"

# embedder:gpu for the runs that already occupy a slot.
RUNNING=(
    "contriever:0"          # original scheduler pipeline (PID tracked by pgrep)
    "contriever-msmarco:1"
    "ance:1"
    "bge-m3:0"
)

QUEUE=("$@")

log() { echo "[$(date '+%F %T')] $*"; }

is_running() {
    pgrep -f "vec2text_models/$1/t5-base_msmarco/hypothesizer" >/dev/null 2>&1
}

launch_job() {
    local code="$1" gpu="$2"
    log "GPU $gpu has a free slot -> launching $code (hypothesizer)"
    env CUDA_VISIBLE_DEVICES="$gpu" \
        NPROC_PER_NODE=1 \
        VEC2TEXT_NUM_PROC=6 \
        PYTHONUNBUFFERED=1 \
        OUTPUT_DIR="$REPO_ROOT/output/vec2text_models/$code/t5-base_msmarco/hypothesizer" \
        EXP_NAME="hyp_$code" \
        EXP_GROUP_NAME=manual_parallel \
        bash scripts/train_vec2text_local.sh \
            --embedder_model_code "$code" \
            --experiment inversion \
            > "$LOG_DIR/hyp_$code.log" 2>&1 &
    log "launched $code, wrapper pid $!"
}

log "queue: ${QUEUE[*]:-<empty>} (max $MAX_PER_GPU runs per GPU, poll ${POLL_SECONDS}s)"

while [[ ${#QUEUE[@]} -gt 0 ]]; do
    for gpu in 0 1; do
        [[ ${#QUEUE[@]} -gt 0 ]] || break
        used=0
        for entry in "${RUNNING[@]}"; do
            if [[ "${entry##*:}" == "$gpu" ]] && is_running "${entry%:*}"; then
                used=$((used + 1))
            fi
        done
        log "GPU $gpu slots used: $used/$MAX_PER_GPU"
        if [[ $used -lt $MAX_PER_GPU ]]; then
            code="${QUEUE[0]}"
            QUEUE=("${QUEUE[@]:1}")
            RUNNING+=("$code:$gpu")
            launch_job "$code" "$gpu"
        fi
    done
    [[ ${#QUEUE[@]} -gt 0 ]] || break
    sleep "$POLL_SECONDS"
 done

log "queue drained; waiting for launched runs to finish"
wait
log "all queued runs finished"
