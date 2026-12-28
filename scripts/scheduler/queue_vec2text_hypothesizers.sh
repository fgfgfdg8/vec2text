#!/usr/bin/env bash
# Queue for the remaining vec2text hypothesizers.
# Default order: dpr-multi dpr-single simlm simlm-msmarco.
#
# A hypothesizer run (t5-base decoder, bs=128, msl=128, 16 repeat tokens, bf16,
# frozen embeddings) peaks at ~21 GiB of VRAM, so one 49 GiB GPU can host at most
# two concurrent runs without OOM. This queue detects from /proc the runs that
# already occupy a slot and starts the pending embedders as soon as one of them
# exits, which keeps the hyperparameters at their defaults (no batch-size shrinking).
#
# Usage: bash scripts/scheduler/queue_vec2text_hypothesizers.sh [embedder ...]
set -uo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

LOG_DIR="$REPO_ROOT/output/logs/manual"
mkdir -p "$LOG_DIR"

MAX_PER_GPU="${MAX_PER_GPU:-2}"
POLL_SECONDS="${POLL_SECONDS:-120}"

# Evaluation (vec2text/trainers/base.py -> evaluate.load) reads its metric scripts
# from the shared HF cache; without HF_HOME they resolve to an empty default cache
# and every eval step fails, so inherit it or fall back to the workspace cache.
if [[ -z "${HF_HOME:-}" && -d /mnt/d/wfy/models ]]; then
    export HF_HOME=/mnt/d/wfy/models
fi

if [[ $# -gt 0 ]]; then
    QUEUE=("$@")
else
    QUEUE=(dpr-multi dpr-single simlm simlm-msmarco)
fi

log() { echo "[$(date '+%F %T')] $*"; }

# Print "<embedder code> <gpu>" for every vec2text training process that is alive.
scan_running() {
    local pid code gpu
    for pid in $(pgrep -f 'vec2text/run.py' 2>/dev/null); do
        code=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
            | sed -n 's#^OUTPUT_DIR=.*/vec2text_models/\([^/]*\)/.*#\1#p' | head -1)
        gpu=$(tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
            | sed -n 's/^CUDA_VISIBLE_DEVICES=//p' | head -1)
        if [[ -n "$code" && -n "$gpu" ]]; then
            echo "$code $gpu"
        fi
    done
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

# Slots already taken per GPU, derived from the live training processes each poll.
# A single job forks DataLoader workers that inherit the same cmdline and env, so a
# GPU is counted by its distinct embedder codes instead of by raw process count.
slots_on_gpu() {
    local want="$1"
    scan_running | awk -v g="$want" '$2 == g { seen[$1] = 1 } END { print length(seen) + 0 }'
}

while [[ ${#QUEUE[@]} -gt 0 ]]; do
    for gpu in 0 1; do
        [[ ${#QUEUE[@]} -gt 0 ]] || break
        used=$(slots_on_gpu "$gpu")
        log "GPU $gpu slots used: $used/$MAX_PER_GPU"
        if [[ $used -lt $MAX_PER_GPU ]]; then
            code="${QUEUE[0]}"
            QUEUE=("${QUEUE[@]:1}")
            launch_job "$code" "$gpu"
        fi
    done
    [[ ${#QUEUE[@]} -gt 0 ]] || break
    sleep "$POLL_SECONDS"
done

log "queue drained; waiting for launched runs to finish"
wait
log "all queued runs finished"
