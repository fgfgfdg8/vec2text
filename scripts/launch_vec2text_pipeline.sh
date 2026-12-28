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

# Pin the target with '=' so tmux does not resolve it as a window of the current
# session (e.g. "0" would mean window 0 of the session we are running in).
if tmux has-session -t "=$SESSION:" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists. Attach with: tmux attach -t $SESSION" >&2
    exit 1
fi

mkdir -p "$REPO_ROOT/output/logs/pipeline"
INNER="cd $(printf '%q' "$REPO_ROOT") && exec $(printf '%q' "$PYTHON_BIN") -u scripts/scheduler/vec2text_training_pipeline.py"
if [[ $# -gt 0 ]]; then
    # NOTE: `printf '%q ' "$@"` with zero arguments still emits "'' ", which would
    # be passed to argparse as an empty positional argument and abort the scheduler.
    printf -v QUOTED_ARGS '%q ' "$@"
    INNER+=" $QUOTED_ARGS"
fi
tmux new-session -d -s "$SESSION" -c "$REPO_ROOT" "$INNER"

# Fail loudly instead of silently dropping the session when the scheduler aborts.
if ! tmux has-session -t "=$SESSION:" 2>/dev/null; then
    echo "Scheduler exited immediately. Check: $REPO_ROOT/output/logs/pipeline/scheduler.log" >&2
    exit 1
fi

echo "Started tmux session '$SESSION' (attach: tmux attach -t $SESSION)."
echo "Scheduler log: $REPO_ROOT/output/logs/pipeline/scheduler.log"
