#!/usr/bin/env bash
set -euo pipefail

# Start the scheduled vec2text pipeline (hypothesizer -> corrector) in a
# detached tmux session. By default the pipeline waits until tmux session "0"
# (the currently running training) is idle and the GPUs are free, then trains
# the contriever hypothesizer on GPU0 and the corrector on GPU1 using the
# default recipe. See output/training_reports/ for live timing reports.
#
# Usage:
#   bash scripts/launch_vec2text_pipeline.sh [pipeline-options...]
#
# Examples:
#   bash scripts/launch_vec2text_pipeline.sh
#   bash scripts/launch_vec2text_pipeline.sh --embedder-model-code contriever --wait-tmux-session 0

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SESSION="${VEC2TEXT_PIPELINE_TMUX_SESSION:-vec2text_pipeline}"
PYTHON_BIN="${PYTHON_BIN:-$REPO_ROOT/.venv/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="python3"
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
    exit 1
fi

mkdir -p "$REPO_ROOT/output/logs/pipeline"
if [[ $# -gt 0 ]]; then
    ARGS_STR="$(printf '%q ' "$@")"
else
    ARGS_STR=""
fi
INNER="cd $(printf '%q' "$REPO_ROOT") && exec $(printf '%q' "$PYTHON_BIN") -u scripts/vec2text_training_pipeline.py $ARGS_STR"
tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" "$INNER"
echo "Started tmux session '$SESSION' (attach: tmux attach -t $SESSION)."
echo "Scheduler log: $REPO_ROOT/output/logs/pipeline/scheduler.log"
