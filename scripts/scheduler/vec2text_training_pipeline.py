#!/usr/bin/env python3
"""Scheduled two-stage vec2text training pipeline (hypothesizer -> corrector).

What it does
------------
1. Waits until the current tmux training session (``--wait-tmux-session``, default
   ``0``) has stopped (no non-shell foreground command), no
   ``reconstruction_model_train_trainer.py`` process is running, and the GPUs are
   free.  Use ``--skip-trigger-wait`` to start immediately.
2. Stage 1: trains the vec2text *hypothesizer* (zero-step inversion model) on the
   given embedder (default: contriever) with the default GTR-style recipe on
   GPU0 (``--hypothesizer-gpu 0``).
3. Stage 2: once the hypothesizer has finished, trains the *corrector* on GPU1
   (``--corrector-gpu 1``).  The corrector needs the trained hypothesizer to
   generate hypotheses, so stage 2 always starts after stage 1 completes.
4. Measures the wall-clock time of each stage (data preparation, hypothesis
   precomputation, training step rate, ETA for the full run) and writes a JSON +
   Markdown report that is updated while training runs.
5. Detects CUDA out-of-memory failures, halves the per-device batch size and
   retries (from the cached dataset) until training fits.
6. Keeps the trainings running after the measurement (the scheduler stays
   attached and keeps updating the report until the pipeline ends).

Example (full default run for contriever):
    python scripts/scheduler/vec2text_training_pipeline.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# This file lives in <repo>/scripts/scheduler/, so the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent

SHELL_NAMES = {"bash", "sh", "zsh", "fish", "dash", "-bash", "-zsh", "-sh", "tmux"}

OOM_PATTERNS = [
    "torch.OutOfMemoryError",
    "CUDA out of memory",
    "CUDA error: out of memory",
    "cudaErrorMemoryAllocation",
    "OutOfMemoryError: CUDA out of memory",
    "No memory is available on the device",
]

LOSS_LINE_RE = re.compile(r"'loss':.*'epoch':\s*['\"]?([0-9.eE+-]+)['\"]?")
EPOCH_ONLY_RE = re.compile(r"'epoch':\s*['\"]?([0-9.eE+-]+)['\"]?")
BAR_RE = re.compile(
    r"(?P<desc>[^:]*):\s+\d+%\|[^|]*\|\s*(?P<done>\d+)/(?P<total>\d+)\s*"
    r"\[(?P<elapsed>[^\]<]*)(?:<(?P<remaining>[^,\]]*))?(?:,\s*(?P<rate>[0-9.]+)\s*(?P<unit>[^\]\s]+))?\]"
)
HYP_PRECOMPUTE_BAR_RE = re.compile(
    r"Precomputing hypotheses for data:.*?\|\s*(\d+)/(\d+)\s*\[[^\]]*\]"
)
# datasets' Dataset.map progress bar, e.g.
#   Map:  21%|██        | 1818752/8753404 [26:03<2:12:16, 873.74 examples/s]
MAP_BAR_RE = re.compile(r"Map:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)\s*\[")
FILTERED_RE = re.compile(r"filtered (\d+) datapoints to (\d+)")
TRAIN_DATASET_PATH_RE = re.compile(
    r"(?:saving train_dataset to path|loading train dataset from path):\s*(.+)$"
)
HYP_CACHE_PATH_RE = re.compile(r"Loading hypotheses from path\s+(.+)$")


def iso_now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def fmt_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds):
        return "n/a"
    seconds = max(0, int(round(seconds)))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    parts = []
    if days:
        parts.append(f"{days}d")
    if days or hours:
        parts.append(f"{hours}h")
    if days or hours or minutes:
        parts.append(f"{minutes}m")
    if not days and not hours:
        parts.append(f"{secs}s")
    return " ".join(parts)


class Logger:
    def __init__(self, path: Optional[Path] = None):
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str) -> None:
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.path is not None:
            try:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Trigger waiting
# ---------------------------------------------------------------------------
def tmux_session_busy(session: str) -> bool:
    """Return True if the named tmux session has a non-shell foreground process.

    The target is pinned with ``=`` because the scheduler itself runs inside a tmux
    session: a bare numeric target like ``0`` would otherwise be resolved as *window 0*
    of the current session (i.e. the scheduler's own pane), so the wait would never end.
    Panes belonging to the scheduler process are ignored as well.
    """
    target = session if session.startswith("=") else f"={session}:"
    try:
        r = subprocess.run(
            ["tmux", "has-session", "-t", target],
            capture_output=True,
            text=True,
        )
    except FileNotFoundError:
        return False
    if r.returncode != 0:
        return False
    r2 = subprocess.run(
        [
            "tmux",
            "list-panes",
            "-t",
            target,
            "-F",
            "#{pane_current_command}\t#{pane_pid}",
        ],
        capture_output=True,
        text=True,
    )
    if r2.returncode != 0:
        return False
    my_pid = os.getpid()
    busy = []
    for line in r2.stdout.splitlines():
        cmd, _, pid = line.partition("\t")
        cmd = cmd.strip()
        pid = pid.strip()
        if not cmd:
            continue
        if pid.isdigit() and int(pid) == my_pid:
            continue
        if cmd not in SHELL_NAMES:
            busy.append(cmd)
    return bool(busy)


def find_matching_processes(pattern: str, exclude_tokens: Tuple[str, ...]) -> List[Tuple[int, str]]:
    found: List[Tuple[int, str]] = []
    my_pid = os.getpid()
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == my_pid:
            continue
        try:
            raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        if not raw:
            continue
        cmdline = raw.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
        if pattern in cmdline and not any(tok in cmdline for tok in exclude_tokens):
            found.append((pid, cmdline))
    return found


def gpu_mem_used_mb() -> Optional[List[int]]:
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except Exception:
        return None
    if r.returncode != 0:
        return None
    vals = []
    for line in r.stdout.splitlines():
        line = line.strip()
        if line.isdigit():
            vals.append(int(line))
    return vals or None


def wait_for_trigger(args: argparse.Namespace, logger: Logger) -> None:
    if args.skip_trigger_wait:
        logger.log("Trigger wait skipped (--skip-trigger-wait).")
        return

    exclude = ("vec2text_training_pipeline.py",)
    last_status = None
    logger.log(
        f"Waiting for tmux session '{args.wait_tmux_session}' to stop, "
        f"no '{args.wait_process_pattern}' process, and free GPUs "
        f"(<= {args.gpu_free_threshold_mb} MB used)."
    )
    while True:
        tmux_busy = tmux_session_busy(args.wait_tmux_session)
        procs = find_matching_processes(args.wait_process_pattern, exclude)
        gpu_used = gpu_mem_used_mb()
        if gpu_used is None:
            gpus_free = True
        else:
            gpus_free = all(u <= args.gpu_free_threshold_mb for u in gpu_used)
        status = (
            f"tmux[{args.wait_tmux_session}]_busy={tmux_busy}",
            f"matching_processes={len(procs)}",
            f"gpu_used_mb={gpu_used}",
        )
        if status != last_status:
            logger.log("Trigger status: " + ", ".join(status))
            last_status = status
        if not tmux_busy and not procs and gpus_free:
            logger.log("Trigger condition satisfied. Starting the vec2text pipeline.")
            return
        time.sleep(args.poll_interval)


# ---------------------------------------------------------------------------
# Stage monitor
# ---------------------------------------------------------------------------
class StageMonitor:
    def __init__(self, stage: Dict[str, Any], t_start: float, num_epochs: float):
        self.stage = stage
        self.t_start = t_start
        self.num_epochs = float(num_epochs)
        self.epoch_samples: List[Tuple[float, float]] = []
        self.precompute_by_total: Dict[int, List[Tuple[float, int]]] = {}
        self.map_by_total: Dict[int, List[Tuple[float, int]]] = {}
        self.train_num_examples: Optional[int] = None
        self.markers: Dict[str, float] = {}
        self._trainer_state_cache_key: Optional[Tuple[str, float]] = None
        self._trainer_state: Optional[Dict[str, Any]] = None

    # -- log line feeding ---------------------------------------------------
    def feed(self, line: str, now: float) -> None:
        line = line.rstrip("\r\n")
        if not line:
            return
        stripped = line.strip()

        if "'loss':" in line and "'epoch':" in line and "'train_runtime'" not in line:
            m = LOSS_LINE_RE.search(line)
            if m:
                try:
                    epoch = float(m.group(1))
                except ValueError:
                    epoch = None
                if epoch is not None:
                    self.epoch_samples.append((now, epoch))
                    self.markers.setdefault("first_training_log", now)

        if "Precomputing hypotheses for data" in line:
            self.markers.setdefault("hypothesis_precompute_start", now)
            m = HYP_PRECOMPUTE_BAR_RE.search(line)
            if m:
                done, total = int(m.group(1)), int(m.group(2))
                samples = self.precompute_by_total.setdefault(total, [])
                samples.append((now, done))
                if len(samples) > 50:
                    del samples[:-50]

        # dataset.map progress bar used while precomputing frozen embeddings,
        # e.g. "Map:  21%|##   | 1818752/8753404 [26:03<2:12:16, 873.74 examples/s]"
        m = MAP_BAR_RE.search(line)
        if m:
            self.markers.setdefault("embedding_precompute_progress", now)
            done, total = int(m.group(1)), int(m.group(2))
            samples = self.map_by_total.setdefault(total, [])
            samples.append((now, done))
            if len(samples) > 50:
                del samples[:-50]

        m = FILTERED_RE.search(line)
        if m:
            self.train_num_examples = int(m.group(2))
            self.markers.setdefault("hypotheses_filtered", now)

        m = TRAIN_DATASET_PATH_RE.search(line)
        if m:
            path = m.group(1).strip()
            self.markers.setdefault("train_dataset_ready", now)
            n = self._read_train_dataset_examples(path)
            if n is not None:
                self.train_num_examples = n

        m = HYP_CACHE_PATH_RE.search(line)
        if m:
            path = m.group(1).strip()
            self.markers.setdefault("hypothesis_cache_load", now)
            n = self._read_saved_dataset_examples(path)
            if n is not None:
                self.train_num_examples = n

        if "Running tokenizer on dataset" in line:
            self.markers.setdefault("tokenize_start", now)
        if "[Precomputing embeddings with batch size" in line:
            self.markers.setdefault("embedding_precompute_start", now)

    @staticmethod
    def _read_saved_dataset_examples(path: str) -> Optional[int]:
        """Read num_examples from a dataset / DatasetDict saved with save_to_disk."""
        p = Path(path)
        # DatasetDict saved dir: datasets/<split>/dataset_info.json
        candidates = []
        info = p / "dataset_info.json"
        if info.is_file():
            candidates.append(info)
        train_info = p / "train" / "dataset_info.json"
        if train_info.is_file():
            candidates.append(train_info)
        for cand in candidates:
            try:
                d = json.loads(cand.read_text())
            except Exception:
                continue
            splits = d.get("splits") or {}
            if "train" in splits and isinstance(splits["train"], dict):
                if "num_examples" in splits["train"]:
                    return int(splits["train"]["num_examples"])
        return None

    def _read_train_dataset_examples(self, path: str) -> Optional[int]:
        n = self._read_saved_dataset_examples(path)
        if n is not None:
            return n
        # Single Dataset saved dir (e.g. map output)
        info = Path(path) / "dataset_info.json"
        if info.is_file():
            try:
                d = json.loads(info.read_text())
            except Exception:
                return None
            splits = d.get("splits") or {}
            for split_name, split_val in splits.items():
                if isinstance(split_val, dict) and "num_examples" in split_val:
                    return int(split_val["num_examples"])
        return None

    def _load_trainer_state(self, output_dir: Path) -> Optional[Dict[str, Any]]:
        candidates: List[Path] = []
        out_state = output_dir / "trainer_state.json"
        if out_state.is_file():
            candidates.append(out_state)
        candidates.extend(sorted(output_dir.glob("checkpoint-*/trainer_state.json")))
        if not candidates:
            return None
        # mtime-based cache to avoid re-parsing constantly
        key = (str(candidates[-1]), candidates[-1].stat().st_mtime)
        if self._trainer_state_cache_key == key and self._trainer_state is not None:
            return self._trainer_state
        best = None
        for cand in candidates:
            try:
                data = json.loads(cand.read_text())
            except Exception:
                continue
            if best is None or data.get("global_step", -1) >= best.get("global_step", -1):
                best = data
        self._trainer_state_cache_key = key
        self._trainer_state = best
        return best

    # -- periodic metrics update -------------------------------------------
    def update(self, now: float) -> None:
        st = self.stage
        output_dir = Path(st["output_dir"])
        bs = int(st.get("batch_size") or st.get("default_batch_size") or 1)
        tstate = self._load_trainer_state(output_dir)

        max_steps: Optional[int] = None
        steps_per_epoch: Optional[int] = None
        num_epochs = self.num_epochs
        current_step: Optional[int] = None

        if tstate:
            try:
                max_steps = int(tstate["max_steps"])
                steps_per_epoch = max(1, int(round(max_steps / max(1e-9, float(tstate.get("num_train_epochs", num_epochs))))))
                num_epochs = float(tstate.get("num_train_epochs", num_epochs))
                if "global_step" in tstate:
                    current_step = int(tstate["global_step"])
            except Exception:
                max_steps = None
        if steps_per_epoch is None and self.train_num_examples:
            steps_per_epoch = max(1, math.ceil(self.train_num_examples / max(1, bs)))
        if max_steps is None and steps_per_epoch is not None:
            max_steps = int(math.ceil(num_epochs * steps_per_epoch))

        # Convert logged epochs into steps
        step_samples: List[Tuple[float, int]] = []
        if steps_per_epoch:
            for t, e in self.epoch_samples:
                step_samples.append((t, int(round(e * steps_per_epoch))))
        if step_samples:
            # prefer the freshest logged step
            if current_step is None or step_samples[-1][1] >= current_step:
                current_step = step_samples[-1][1]

        rate = None
        recent_rate = None
        est_train_start = None
        eta_seconds = None
        estimated_training_total = None
        data_prep_seconds = None
        estimated_stage_total = None

        if len(step_samples) >= 2 and steps_per_epoch:
            (t0, s0), (t1, s1) = step_samples[0], step_samples[-1]
            if s1 > s0 and t1 > t0:
                rate = (s1 - s0) / (t1 - t0)
                # recent rate from the last up-to-10 samples
                recent = [p for p in step_samples[-10:] if p[1] > s0]
                if len(recent) >= 2:
                    (rt0, rs0), (rt1, rs1) = recent[0], recent[-1]
                    if rs1 > rs0 and rt1 > rt0:
                        recent_rate = (rs1 - rs0) / (rt1 - rt0)
            if rate:
                est_train_start = t0 - s0 / rate
                data_prep = max(0.0, est_train_start - self.t_start)
                data_prep_seconds = data_prep
                if max_steps is not None and current_step is not None:
                    remaining = max(0, max_steps - current_step)
                    eta_seconds = remaining / rate
                    estimated_training_total = (now - est_train_start) + eta_seconds
                    estimated_stage_total = data_prep + estimated_training_total

        # precompute (corrector hypothesis generation) progress: track the largest
        # map (the training split); small eval maps are ignored here.
        precompute: Dict[str, Any] = st.get("precompute") or {}
        if self.precompute_by_total:
            main_total = max(self.precompute_by_total.keys())
            samples = self.precompute_by_total[main_total]
            pc_t0, pc_d0 = samples[0]
            pc_t1, pc_d1 = samples[-1]
            precompute["total_examples"] = main_total
            precompute["done_examples"] = pc_d1
            precompute["percent"] = round(100.0 * pc_d1 / main_total, 4) if main_total else None
            if pc_d1 > pc_d0 and pc_t1 > pc_t0:
                pc_rate = (pc_d1 - pc_d0) / (pc_t1 - pc_t0)
                precompute["examples_per_second"] = pc_rate
                if pc_d1 >= main_total:
                    precompute["eta_seconds"] = 0.0
                    precompute["eta_human"] = "0s"
                else:
                    precompute["eta_seconds"] = (main_total - pc_d1) / pc_rate if pc_rate > 0 else None
                    precompute["eta_human"] = fmt_duration(precompute.get("eta_seconds"))
            precompute["updated_at"] = iso_now()
        if (
            est_train_start is not None
            and self.markers.get("hypothesis_precompute_start") is not None
        ):
            precompute["seconds"] = max(
                0.0, est_train_start - self.markers["hypothesis_precompute_start"]
            )
            precompute["seconds_human"] = fmt_duration(precompute["seconds"])
        if precompute:
            st["precompute"] = precompute

        # frozen-embedding precompute (datasets Dataset.map) progress. This is the
        # dominant startup cost of the hypothesizer, so surface it while it runs.
        emb_pc: Dict[str, Any] = st.get("embedding_precompute") or {}
        if self.map_by_total:
            main_total = max(self.map_by_total.keys())
            samples = self.map_by_total[main_total]
            et0, ed0 = samples[0]
            et1, ed1 = samples[-1]
            emb_pc["total_examples"] = main_total
            emb_pc["done_examples"] = ed1
            emb_pc["percent"] = round(100.0 * ed1 / main_total, 4) if main_total else None
            if ed1 > ed0 and et1 > et0:
                erate = (ed1 - ed0) / (et1 - et0)
                emb_pc["examples_per_second"] = erate
                if ed1 >= main_total:
                    emb_pc["eta_seconds"] = 0.0
                    emb_pc["eta_human"] = "0s"
                else:
                    emb_pc["eta_seconds"] = (main_total - ed1) / erate if erate > 0 else None
                    emb_pc["eta_human"] = fmt_duration(emb_pc.get("eta_seconds"))
            emb_pc["updated_at"] = iso_now()
        if emb_pc:
            st["embedding_precompute"] = emb_pc

        st["max_steps"] = max_steps
        st["steps_per_epoch"] = steps_per_epoch
        st["train_num_examples"] = self.train_num_examples
        st["current_step"] = current_step
        st["progress_percent"] = (
            round(100.0 * current_step / max_steps, 4)
            if (max_steps and current_step is not None)
            else None
        )
        st["steps_per_second"] = rate
        st["recent_steps_per_second"] = recent_rate
        st["data_prep_seconds"] = data_prep_seconds
        st["data_prep_human"] = fmt_duration(data_prep_seconds)
        st["eta_seconds"] = eta_seconds
        st["eta_human"] = fmt_duration(eta_seconds)
        st["estimated_training_total_seconds"] = estimated_training_total
        st["estimated_training_total_human"] = fmt_duration(estimated_training_total)
        st["estimated_stage_total_seconds"] = estimated_stage_total
        st["estimated_stage_total_human"] = fmt_duration(estimated_stage_total)
        st["elapsed_seconds"] = now - self.t_start
        st["elapsed_human"] = fmt_duration(now - self.t_start)
        st["last_logged_epoch"] = self.epoch_samples[-1][1] if self.epoch_samples else None
        st["marker_offsets_seconds"] = {
            k: round(v - self.t_start, 1) for k, v in sorted(self.markers.items(), key=lambda kv: kv[1])
        }
        st["updated_at"] = iso_now()


# ---------------------------------------------------------------------------
# Report writing
# ---------------------------------------------------------------------------
def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def compute_benchmark_estimates(args: argparse.Namespace, state: Dict[str, Any]) -> None:
    """Use benchmark throughputs + dataset size to estimate corrector stage time."""
    bench = state.get("corrector_benchmark")
    if not isinstance(bench, dict):
        return
    rate_pre = bench.get("hypothesis_precompute_examples_per_second")
    sec_step = bench.get("corrector_training_seconds_per_step")
    if not rate_pre or not sec_step:
        return
    n = None
    hyp = (state.get("stages") or {}).get("hypothesizer") or {}
    n = hyp.get("train_num_examples")
    if not n and args.dataset_name == "msmarco":
        # default msmarco train split size (0.99 of the 8,841,823-passage corpus)
        n = 8753404
    if not n:
        return
    bs = int(bench.get("corrector_batch_size") or args.corrector_batch_size)
    steps_per_epoch = max(1, math.ceil(n / max(1, bs)))
    total_steps = int(math.ceil(args.num_epochs * steps_per_epoch))
    pre_seconds = n / rate_pre
    train_seconds = total_steps * sec_step
    total_seconds = pre_seconds + train_seconds
    bench["estimate_dynamic"] = {
        "num_train_examples": n,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "estimated_precompute_seconds": pre_seconds,
        "estimated_precompute_human": fmt_duration(pre_seconds),
        "estimated_training_seconds": train_seconds,
        "estimated_training_human": fmt_duration(train_seconds),
        "estimated_total_seconds": total_seconds,
        "estimated_total_human": fmt_duration(total_seconds),
    }


def run_corrector_benchmark(args: argparse.Namespace, state: Dict[str, Any], logger: Logger) -> None:
    """Run a short benchmark on the corrector GPU to estimate the corrector stage."""
    bench_json = Path(args.logs_dir) / "corrector_benchmark.json"
    bench_log = Path(args.logs_dir) / "corrector_benchmark.log"
    cmd = [
        sys.executable,
        str(Path(args.repo_root) / "scripts" / "scheduler" / "benchmark_vec2text_corrector.py"),
        "--embedder-model-code",
        args.embedder_model_code,
        "--decoder-model",
        args.decoder_model,
        "--model-root",
        str(Path(args.repo_root) / "models" / "weights"),
        "--extra-model-roots",
        str(Path(args.repo_root).parent / "unsupervised_corpus_poisoning" / "models" / "weights"),
        "--max-seq-length",
        str(args.max_seq_length),
        "--num-repeat-tokens",
        str(args.num_repeat_tokens),
        "--corrector-batch-size",
        str(args.corrector_batch_size),
        "--generate-batch-size",
        str(args.corrector_batch_size * 2),
        "--num-epochs",
        str(args.num_epochs),
        "--output",
        str(bench_json),
    ]
    if args.dataset_name == "msmarco":
        cmd += ["--num-train-examples", "8753404"]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.corrector_gpu)
    env["PYTHONUNBUFFERED"] = "1"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    env["TOKENIZERS_PARALLELISM"] = "false"
    if args.hf_home:
        env["HF_HOME"] = args.hf_home
    if bench_json.exists():
        try:
            bench_json.unlink()
        except OSError:
            pass
    logger.log(
        f"[benchmark] running corrector speed benchmark on GPU {args.corrector_gpu!r} "
        f"(log: {bench_log})"
    )
    try:
        with open(bench_log, "w", encoding="utf-8", errors="replace") as lf:
            lf.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            lf.flush()
            rc = subprocess.run(
                cmd,
                cwd=str(args.repo_root),
                env=env,
                stdout=lf,
                stderr=subprocess.STDOUT,
                timeout=args.benchmark_timeout,
            ).returncode
        if rc != 0:
            logger.log(f"[benchmark] benchmark failed with exit code {rc}; continuing without it.")
            return
        data = json.loads(bench_json.read_text(encoding="utf-8"))
        state["corrector_benchmark"] = data
        compute_benchmark_estimates(args, state)
        logger.log(
            "[benchmark] corrector train step: "
            f"{data.get('corrector_training_seconds_per_step'):.4f} s/step "
            f"({data.get('corrector_training_steps_per_second'):.2f} steps/s); "
            f"hypothesis precompute rate: "
            f"{data.get('hypothesis_precompute_examples_per_second'):.1f} examples/s"
        )
        est = data.get("estimate") or data.get("estimate_dynamic")
        if est:
            logger.log(
                "[benchmark] estimated corrector stage: "
                f"precompute {fmt_duration(est.get('estimated_precompute_seconds'))} + "
                f"training {fmt_duration(est.get('estimated_training_seconds'))} = "
                f"{fmt_duration(est.get('estimated_total_seconds'))}"
            )
    except subprocess.TimeoutExpired:
        logger.log("[benchmark] benchmark timed out; continuing without it.")
    except Exception as e:
        logger.log(f"[benchmark] benchmark error: {type(e).__name__}: {e}; continuing without it.")


def write_reports(state: Dict[str, Any], args: argparse.Namespace, logger: Logger, force: bool = False) -> None:
    now = time.time()
    if not force and now - state.get("_last_report_write", 0) < max(1.0, args.report_interval * 0.5):
        return
    state["_last_report_write"] = now
    state["updated_at"] = iso_now()
    compute_benchmark_estimates(args, state)
    report_json = Path(args.reports_dir) / f"vec2text_{args.embedder_model_code}_{args.dataset_name}_pipeline.json"
    report_md = Path(args.reports_dir) / f"vec2text_{args.embedder_model_code}_{args.dataset_name}_pipeline.md"

    public_state = {k: v for k, v in state.items() if not k.startswith("_")}
    _atomic_write(report_json, json.dumps(public_state, indent=2, default=str) + "\n")

    lines = []
    lines.append(f"# vec2text training pipeline report ({args.embedder_model_code} / {args.dataset_name})")
    lines.append("")
    lines.append(f"- Updated: {state['updated_at']}")
    lines.append(f"- Stage order: hypothesizer (GPU {args.hypothesizer_gpu}) -> corrector (GPU {args.corrector_gpu})")
    lines.append(f"- Recipe: decoder={args.decoder_model}, max_seq_length={args.max_seq_length}, "
                 f"num_repeat_tokens={args.num_repeat_tokens}, num_train_epochs={args.num_epochs}, "
                 f"learning_rate={args.learning_rate}, lr_scheduler={args.lr_scheduler_type}, "
                 f"warmup_steps={args.warmup_steps}, logging_steps={args.logging_steps}, "
                 f"eval_steps={args.eval_steps}, save_steps={args.save_steps}, "
                 f"max_eval_samples={args.max_eval_samples}, val_datasets={args.val_datasets}")
    lines.append(f"- Batch sizes: hypothesizer={args.hypothesizer_batch_size} (eval {args.hypothesizer_eval_batch_size}), "
                 f"corrector={args.corrector_batch_size} (eval {args.corrector_eval_batch_size})")
    lines.append(f"- Dataset cache: {args.cache_dir}")
    lines.append(f"- NOTE: the corrector stage depends on the trained hypothesizer (hypotheses are "
                 f"generated by the zero-step model), so stage 2 starts automatically when stage 1 finishes.")
    lines.append("")
    for name in ("hypothesizer", "corrector"):
        st = state["stages"].get(name)
        if not st:
            continue
        lines.append(f"## {name}")
        lines.append("")
        lines.append(f"- Status: **{st.get('status')}**" + (f" ({st.get('status_detail')})" if st.get("status_detail") else ""))
        lines.append(f"- Output dir: `{st.get('output_dir')}`")
        lines.append(f"- Log file: `{st.get('log_file')}`")
        lines.append(f"- GPU: {st.get('gpu')}")
        lines.append(f"- Batch size: {st.get('batch_size')} (default {st.get('default_batch_size')}), "
                     f"attempt {st.get('attempt', 0)}")
        retries = st.get("oom_retries") or []
        if retries:
            lines.append("- OOM retries: " + "; ".join(
                f"attempt {r['attempt']} bs={r['batch_size']} after {fmt_duration(r['seconds'])}"
                for r in retries
            ))
        lines.append(f"- Started: {st.get('started_at')}")
        if st.get("finished_at"):
            lines.append(f"- Finished: {st.get('finished_at')}")
        if st.get("actual_total_seconds") is not None:
            lines.append(f"- Actual wall time: {fmt_duration(st.get('actual_total_seconds'))} "
                         f"({st.get('actual_total_seconds'):.1f}s)")
        if st.get("marker_offsets_seconds"):
            markers = ", ".join(f"{k}=+{fmt_duration(v)}" for k, v in st["marker_offsets_seconds"].items())
            lines.append(f"- Phase markers (from process start): {markers}")
        emb = st.get("embedding_precompute")
        if emb:
            lines.append(f"- Frozen-embedding precompute: "
                         f"{emb.get('done_examples', '?')}/{emb.get('total_examples', '?')} examples"
                         + (f" ({emb.get('percent'):.2f}%)" if emb.get("percent") is not None else "")
                         + (f", {emb.get('examples_per_second'):.2f} examples/s" if emb.get("examples_per_second") else "")
                         + (f", ETA {emb.get('eta_human')}" if emb.get("eta_human") else ""))
        pc = st.get("precompute")
        if pc:
            lines.append(f"- Hypothesis precompute: "
                         f"{pc.get('done_examples', '?')}/{pc.get('total_examples', '?')} examples"
                         + (f" ({pc.get('percent'):.2f}%)" if pc.get("percent") is not None else "")
                         + (f", {pc.get('examples_per_second'):.2f} examples/s" if pc.get("examples_per_second") else "")
                         + (f", ETA {pc.get('eta_human')}" if pc.get("eta_human") else "")
                         + (f", took {fmt_duration(pc.get('seconds'))}" if pc.get("seconds") is not None else ""))
        if st.get("train_num_examples") is not None:
            lines.append(f"- Train examples: {st.get('train_num_examples')}")
        if st.get("steps_per_epoch") is not None:
            lines.append(f"- Steps per epoch: {st.get('steps_per_epoch')} (max_steps={st.get('max_steps')})")
        if st.get("current_step") is not None:
            pct = st.get("progress_percent")
            lines.append(f"- Progress: step {st['current_step']} / {st.get('max_steps')} "
                         + (f"({pct:.3f}%)" if pct is not None else ""))
        if st.get("steps_per_second"):
            lines.append(f"- Speed: {st['steps_per_second']:.4f} steps/s"
                         + (f" (recent {st['recent_steps_per_second']:.4f} steps/s)"
                            if st.get("recent_steps_per_second") else ""))
        if st.get("data_prep_seconds") is not None:
            lines.append(f"- Data preparation time: {st.get('data_prep_human')} "
                         f"({st.get('data_prep_seconds'):.1f}s)")
        if st.get("estimated_training_total_seconds") is not None:
            lines.append(f"- Estimated training-loop total: {st.get('estimated_training_total_human')} "
                         f"({st.get('estimated_training_total_seconds'):.1f}s)")
        if st.get("estimated_stage_total_seconds") is not None:
            lines.append(f"- Estimated full stage total (prep + training): {st.get('estimated_stage_total_human')} "
                         f"({st.get('estimated_stage_total_seconds'):.1f}s)")
        if st.get("eta_seconds") is not None and st.get("status") == "running":
            lines.append(f"- ETA from now: {st.get('eta_human')} ({st.get('eta_seconds'):.1f}s)")
        if st.get("error"):
            lines.append(f"- Error: {st.get('error')}")
        lines.append("")
    bench = state.get("corrector_benchmark")
    if isinstance(bench, dict) and bench.get("corrector_training_seconds_per_step"):
        lines.append("## Corrector stage early estimate (GPU benchmark)")
        lines.append("")
        lines.append(
            f"- Measured on {bench.get('device_name')} ({bench.get('amp') or 'fp32'}), "
            f"corrector batch size {bench.get('corrector_batch_size')}, "
            f"hypothesis precompute batch size {bench.get('generate_batch_size')}"
        )
        lines.append(
            f"- Corrector training step: {bench.get('corrector_training_seconds_per_step'):.4f} s/step "
            f"({bench.get('corrector_training_steps_per_second'):.3f} steps/s)"
        )
        lines.append(
            f"- Hypothesis generation: {bench.get('hypothesis_generation_examples_per_second'):.2f} examples/s; "
            f"hypothesis re-embedding: {bench.get('hypothesis_embedding_examples_per_second'):.2f} examples/s; "
            f"combined: {bench.get('hypothesis_precompute_examples_per_second'):.2f} examples/s"
        )
        if bench.get("peak_gpu_memory_gb") is not None:
            lines.append(f"- Peak benchmark GPU memory: {bench.get('peak_gpu_memory_gb'):.2f} GB")
        est = bench.get("estimate_dynamic") or bench.get("estimate")
        if est:
            lines.append(
                f"- Estimated corrector stage for {est.get('total_steps')} optimizer steps "
                f"({est.get('num_train_examples')} train examples): "
                f"precompute {est.get('estimated_precompute_human') or fmt_duration(est.get('estimated_precompute_seconds'))} + "
                f"training {est.get('estimated_training_human') or fmt_duration(est.get('estimated_training_seconds'))} = "
                f"**{est.get('estimated_total_human') or fmt_duration(est.get('estimated_total_seconds'))}**"
            )
            lines.append(
                "- (The benchmark excludes eval overhead; the actual corrector stage starts after the "
                "hypothesizer completes and will report measured numbers above.)"
            )
        lines.append("")
    _atomic_write(report_md, "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
# Command construction / process helpers
# ---------------------------------------------------------------------------
def build_env(stage: Dict[str, Any], args: argparse.Namespace) -> Dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(stage["gpu"])
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["HF_HUB_OFFLINE"] = env.get("HF_HUB_OFFLINE", "1")
    env["WANDB_MODE"] = env.get("WANDB_MODE", "offline")
    env["VEC2TEXT_NUM_PROC"] = str(args.num_proc)
    env["VEC2TEXT_CACHE"] = str(args.cache_dir)
    env["VEC2TEXT_VAL_DATASETS"] = args.val_datasets
    env["PYTORCH_ALLOC_CONF"] = env.get(
        "PYTORCH_ALLOC_CONF", "expandable_segments:True"
    )
    if args.hf_home:
        env["HF_HOME"] = args.hf_home
    return env


def build_stage_cmd(stage: Dict[str, Any], bs: int, args: argparse.Namespace) -> List[str]:
    train_script = Path(args.repo_root) / "scripts" / "train_vec2text_local.sh"
    cmd: List[str] = [
        "bash",
        str(train_script),
        "--embedder_model_code",
        args.embedder_model_code,
        "--decoder_model",
        args.decoder_model,
        "--dataset_name",
        args.dataset_name,
        "--experiment",
        stage["experiment"],
        "--max_seq_length",
        str(args.max_seq_length),
        "--num_repeat_tokens",
        str(args.num_repeat_tokens),
        "--per_device_train_batch_size",
        str(bs),
        "--per_device_eval_batch_size",
        str(stage["eval_batch_size"]),
        "--num_train_epochs",
        str(args.num_epochs),
        "--learning_rate",
        str(args.learning_rate),
        "--lr_scheduler_type",
        args.lr_scheduler_type,
        "--warmup_steps",
        str(args.warmup_steps),
        "--eval_steps",
        str(args.eval_steps),
        "--save_steps",
        str(args.save_steps),
        "--logging_steps",
        str(args.logging_steps),
        "--max_eval_samples",
        str(args.max_eval_samples),
        "--seed",
        str(args.seed),
        "--use_frozen_embeddings_as_input",
        "1",
        "--embedder_no_grad",
        "1",
        "--use_wandb",
        str(args.use_wandb),
        "--val_datasets",
        args.val_datasets,
        "--nproc_per_node",
        "1",
        "--dataloader_num_workers",
        str(args.dataloader_num_workers),
        "--vec2text_cache",
        str(args.cache_dir),
        "--output_dir",
        str(stage["output_dir"]),
        "--resume_from_checkpoint",
        args.resume_from_checkpoint,
    ]
    if stage["experiment"] == "corrector":
        cmd += ["--corrector_model_alias", str(stage["corrector_model_alias"])]
    if args.base_extra_args:
        cmd += shlex.split(args.base_extra_args)
    stage_extra = stage.get("extra_args") or ""
    if stage_extra:
        cmd += shlex.split(stage_extra)
    return cmd


def is_oom_line(line: str) -> bool:
    return any(p in line for p in OOM_PATTERNS)


def kill_process_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except ProcessLookupError:
        pass
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def wait_gpu_free(gpu: str, timeout: float = 300.0) -> None:
    if gpu is None or str(gpu).strip() == "":
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        used = gpu_mem_used_mb()
        if used is None:
            return
        try:
            idx = int(str(gpu))
        except ValueError:
            idx = None
        if idx is None or idx >= len(used):
            return
        if used[idx] <= 2000:
            return
        time.sleep(5)
    return


def log_stage_status(stage: Dict[str, Any], logger: Logger) -> None:
    name = stage["name"]
    status = stage.get("status")
    if status == "running":
        emb_pc = stage.get("embedding_precompute") or {}
        if (
            emb_pc
            and emb_pc.get("total_examples")
            and emb_pc.get("done_examples") is not None
            and not stage.get("current_step")
        ):
            logger.log(
                f"[{name}] precomputing frozen embeddings: "
                f"{emb_pc['done_examples']}/{emb_pc['total_examples']} "
                f"({emb_pc.get('percent', 0):.2f}%)"
                + (f" {emb_pc['examples_per_second']:.2f} examples/s" if emb_pc.get("examples_per_second") else "")
                + (f" eta {emb_pc.get('eta_human')}" if emb_pc.get("eta_human") else "")
            )
            return
        pc = stage.get("precompute") or {}
        if pc and pc.get("total_examples") and pc.get("done_examples") is not None and not stage.get("current_step"):
            logger.log(
                f"[{name}] precomputing hypotheses: {pc['done_examples']}/{pc['total_examples']} "
                f"({pc.get('percent', 0):.2f}%)"
                + (f" {pc['examples_per_second']:.2f} examples/s" if pc.get("examples_per_second") else "")
                + (f" eta {pc.get('eta_human')}" if pc.get("eta_human") else "")
            )
            return
        if stage.get("current_step") is not None:
            logger.log(
                f"[{name}] step {stage['current_step']}/{stage.get('max_steps')}"
                + (f" ({stage['progress_percent']:.3f}%)" if stage.get("progress_percent") is not None else "")
                + (f" | {stage['steps_per_second']:.4f} steps/s" if stage.get("steps_per_second") else "")
                + (f" | elapsed {stage.get('elapsed_human')}" if stage.get("elapsed_human") else "")
                + (f" | eta {stage.get('eta_human')}" if stage.get("eta_human") else "")
                + (f" | est total {stage.get('estimated_stage_total_human')}" if stage.get("estimated_stage_total_human") else "")
            )
            return
    logger.log(f"[{name}] status={status}" + (f" {stage.get('status_detail')}" if stage.get("status_detail") else ""))


def prepare_final_model_dir(hyp_out: Path, final_dir: Path, logger: Logger) -> bool:
    if final_dir.exists():
        shutil.rmtree(final_dir, ignore_errors=True)
    final_dir.mkdir(parents=True, exist_ok=True)
    source_files = [
        "config.json",
        "model.safetensors",
        "data_args.bin",
        "model_args.bin",
        "training_args.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "spiece.model",
        "generation_config.json",
    ]
    linked = []
    for fname in source_files:
        src = hyp_out / fname
        if src.exists():
            os.symlink(os.path.abspath(src), final_dir / fname)
            linked.append(fname)
    # Also link any remaining top-level files (excluding training state / checkpoints)
    for src in sorted(hyp_out.iterdir()):
        if not src.is_file():
            continue
        if src.name in linked or src.name.startswith("checkpoint-"):
            continue
        if src.suffix in {".json", ".bin", ".safetensors", ".model", ".txt"} and not (
            final_dir / src.name
        ).exists():
            os.symlink(os.path.abspath(src), final_dir / src.name)
            linked.append(src.name)
    required = {"model.safetensors", "data_args.bin", "model_args.bin", "training_args.bin"}
    missing = required - set(linked)
    logger.log(
        f"Created final-model view {final_dir} with files: {sorted(linked)}"
    )
    if missing:
        logger.log(f"WARNING: final-model view is missing {sorted(missing)}")
        return False
    return True


def run_stage(
    stage: Dict[str, Any],
    state: Dict[str, Any],
    args: argparse.Namespace,
    logger: Logger,
) -> bool:
    name = stage["name"]
    bs = int(stage["default_batch_size"])
    attempt = 0
    max_attempts = args.max_attempts
    while True:
        attempt += 1
        stage["attempt"] = attempt
        stage["batch_size"] = bs
        stage["status"] = "running"
        stage["status_detail"] = None
        stage["oom_retries"] = stage.get("oom_retries") or []
        out_dir = Path(stage["output_dir"])
        if attempt > 1 and out_dir.exists():
            logger.log(f"[{name}] removing output dir from failed attempt: {out_dir}")
            shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = build_stage_cmd(stage, bs, args)
        stage["command"] = cmd
        log_path = (
            Path(args.logs_dir)
            / f"{stage['short']}_attempt{attempt}_{time.strftime('%Y%m%d_%H%M%S')}.log"
        )
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stage["log_file"] = str(log_path)
        stage["started_at"] = iso_now()
        stage["finished_at"] = None
        stage["actual_total_seconds"] = None
        stage["error"] = None
        t_start = time.monotonic()
        stage["started_epoch"] = time.time()
        for key in (
            "max_steps",
            "steps_per_epoch",
            "train_num_examples",
            "current_step",
            "progress_percent",
            "steps_per_second",
            "recent_steps_per_second",
            "data_prep_seconds",
            "data_prep_human",
            "eta_seconds",
            "eta_human",
            "estimated_training_total_seconds",
            "estimated_training_total_human",
            "estimated_stage_total_seconds",
            "estimated_stage_total_human",
            "elapsed_seconds",
            "elapsed_human",
            "last_logged_epoch",
            "marker_offsets_seconds",
            "precompute",
            "embedding_precompute",
            "updated_at",
            "final_metrics",
        ):
            stage.pop(key, None)

        mon = StageMonitor(stage, t_start, args.num_epochs)
        env = build_env(stage, args)
        write_reports(state, args, logger, force=True)
        logger.log(
            f"[{name}] attempt {attempt}: batch_size={bs}, eval_batch_size={stage['eval_batch_size']}, "
            f"gpu={stage['gpu']!r}, output_dir={out_dir}"
        )
        logger.log(
            f"[{name}] command: " + " ".join(shlex.quote(c) for c in cmd)
        )

        oom = False
        oom_time: Optional[float] = None
        rc: Optional[int] = None
        with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
            proc = subprocess.Popen(
                cmd,
                cwd=str(args.repo_root),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                start_new_session=True,
            )

            def _reader(stream, q):
                try:
                    for line in iter(stream.readline, ""):
                        q.put(line)
                except Exception:
                    pass
                finally:
                    q.put(None)

            line_queue: "queue.Queue[Optional[str]]" = queue.Queue()
            reader = threading.Thread(target=_reader, args=(proc.stdout, line_queue), daemon=True)
            reader.start()

            last_report = 0.0
            last_status_log = 0.0
            eof = False
            while True:
                try:
                    line = line_queue.get(timeout=0.5 if not eof else 0.05)
                except queue.Empty:
                    line = ""
                now = time.monotonic()

                if line is None:
                    eof = True
                elif line:
                    elapsed = now - t_start
                    lf.write(f"[{elapsed:10.1f}s] {line}")
                    if not line.endswith("\n"):
                        lf.write("\n")
                    lf.flush()
                    if is_oom_line(line):
                        if not oom:
                            oom_time = now
                        oom = True
                        logger.log(
                            f"[{name}] CUDA OOM detected (batch_size={bs}): {line.strip()[:240]}"
                        )
                    mon.feed(line, now)

                if oom and proc.poll() is None and oom_time is not None and now - oom_time > 10:
                    logger.log(f"[{name}] killing process group after OOM")
                    kill_process_group(proc)

                if eof and proc.poll() is not None:
                    break

                if now - last_report >= args.report_interval:
                    mon.update(now)
                    write_reports(state, args, logger)
                    last_report = now

                if now - last_status_log >= args.status_log_interval:
                    mon.update(now)
                    log_stage_status(stage, logger)
                    last_status_log = now

            reader.join(timeout=10)
            # drain anything left in the queue
            try:
                while True:
                    line = line_queue.get_nowait()
                    if line is None:
                        continue
                    now = time.monotonic()
                    elapsed = now - t_start
                    lf.write(f"[{elapsed:10.1f}s] {line}")
                    if not line.endswith("\n"):
                        lf.write("\n")
                    lf.flush()
                    if is_oom_line(line):
                        oom = True
                    mon.feed(line, now)
            except queue.Empty:
                pass
            rc = proc.wait()

        elapsed = time.monotonic() - t_start
        stage["actual_total_seconds"] = elapsed
        mon.update(time.monotonic())
        write_reports(state, args, logger, force=True)

        if oom:
            logger.log(
                f"[{name}] attempt {attempt} failed with CUDA OOM (batch_size={bs}, rc={rc}, "
                f"wall={fmt_duration(elapsed)})"
            )
            stage["oom_retries"].append(
                {
                    "attempt": attempt,
                    "batch_size": bs,
                    "seconds": elapsed,
                    "returncode": rc,
                    "time": iso_now(),
                }
            )
            if proc.poll() is None:
                kill_process_group(proc)
                try:
                    proc.wait(timeout=30)
                except Exception:
                    pass
            wait_gpu_free(stage["gpu"])
            new_bs = bs // 2
            if new_bs < 1 or attempt >= max_attempts:
                stage["status"] = "failed"
                stage["finished_at"] = iso_now()
                stage["error"] = (
                    f"CUDA OOM persists after {attempt} attempts (last batch_size={bs}); "
                    f"not retrying further."
                )
                write_reports(state, args, logger, force=True)
                logger.log(f"[{name}] giving up: {stage['error']}")
                return False
            logger.log(
                f"[{name}] retrying with lower batch_size: {bs} -> {new_bs}"
            )
            bs = new_bs
            continue

        if rc == 0:
            stage["status"] = "completed"
            stage["status_detail"] = None
            stage["finished_at"] = iso_now()
            # Parse final train metrics from output files when available
            metrics = {}
            for candidate in ("train_results.json", "all_results.json", "trainer_state.json"):
                p = out_dir / candidate
                if p.is_file():
                    try:
                        d = json.loads(p.read_text())
                        if candidate == "trainer_state.json":
                            d = {k: d.get(k) for k in ("global_step", "max_steps", "epoch")}
                        metrics.update(d)
                    except Exception:
                        pass
            for k, v in metrics.items():
                if isinstance(v, (int, float, str)):
                    stage.setdefault("final_metrics", {})[k] = v
            write_reports(state, args, logger, force=True)
            logger.log(f"[{name}] completed in {fmt_duration(elapsed)} ({elapsed:.1f}s)")
            return True

        stage["status"] = "failed"
        stage["finished_at"] = iso_now()
        stage["returncode"] = rc
        stage["error"] = f"process exited with code {rc}"
        write_reports(state, args, logger, force=True)
        logger.log(f"[{name}] FAILED with exit code {rc} after {fmt_duration(elapsed)}")
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", default=str(REPO_ROOT))
    p.add_argument("--embedder-model-code", default="contriever")
    p.add_argument("--decoder-model", default="t5-base")
    p.add_argument("--dataset-name", default="msmarco")
    p.add_argument("--num-epochs", type=float, default=100)
    p.add_argument("--max-seq-length", type=int, default=128)
    p.add_argument("--num-repeat-tokens", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=0.001)
    p.add_argument("--lr-scheduler-type", default="constant_with_warmup")
    p.add_argument("--warmup-steps", type=int, default=10000)
    p.add_argument("--eval-steps", type=int, default=20000)
    p.add_argument(
        "--save-steps",
        type=int,
        default=10000,
        help="Checkpoint interval before the 32/batch_size scaling; must divide eval-steps",
    )
    p.add_argument("--logging-steps", type=int, default=400)
    p.add_argument("--max-eval-samples", type=int, default=500)
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--val-datasets", default="none")
    p.add_argument("--use-wandb", type=int, default=0)
    p.add_argument("--dataloader-num-workers", type=int, default=8)
    p.add_argument("--num-proc", type=int, default=16, help="VEC2TEXT_NUM_PROC for dataset tokenization")

    p.add_argument("--hypothesizer-gpu", default="0")
    p.add_argument("--corrector-gpu", default="1")
    p.add_argument("--hypothesizer-batch-size", type=int, default=128)
    p.add_argument("--hypothesizer-eval-batch-size", type=int, default=128)
    p.add_argument("--corrector-batch-size", type=int, default=32)
    p.add_argument("--corrector-eval-batch-size", type=int, default=32)
    p.add_argument("--max-attempts", type=int, default=8, help="max attempts after CUDA OOM")

    p.add_argument("--wait-tmux-session", default="0")
    p.add_argument("--wait-process-pattern", default="reconstruction_model_train_trainer.py")
    p.add_argument("--poll-interval", type=float, default=30.0)
    p.add_argument("--gpu-free-threshold-mb", type=int, default=2000)
    p.add_argument("--skip-trigger-wait", action="store_true")
    p.add_argument("--skip-corrector-benchmark", action="store_true")
    p.add_argument("--benchmark-timeout", type=float, default=1800.0)
    p.add_argument("--report-interval", type=float, default=30.0)
    p.add_argument("--status-log-interval", type=float, default=600.0)

    p.add_argument("--cache-dir", default=None)
    p.add_argument("--run-root", default=None)
    p.add_argument("--logs-dir", default=None)
    p.add_argument("--reports-dir", default=None)
    p.add_argument("--hf-home", default=os.environ.get("HF_HOME"))
    p.add_argument("--resume-from-checkpoint", default="auto")
    p.add_argument("--base-extra-args", default="", help="extra args appended to both stages")
    p.add_argument("--hypothesizer-extra-args", default="")
    p.add_argument("--corrector-extra-args", default="")
    p.add_argument("--force-restart", action="store_true", help="delete existing stage outputs before starting")
    args = p.parse_args()

    repo = Path(args.repo_root).resolve()
    args.repo_root = str(repo)
    decoder_name = Path(args.decoder_model).name
    if args.run_root is None:
        args.run_root = str(
            repo / "output" / "vec2text_models" / args.embedder_model_code / f"{decoder_name}_{args.dataset_name}"
        )
    if args.cache_dir is None:
        args.cache_dir = str(repo / "output" / "cache" / "inversion")
    if args.logs_dir is None:
        args.logs_dir = str(repo / "output" / "logs" / "pipeline")
    if args.reports_dir is None:
        args.reports_dir = str(repo / "output" / "training_reports")
    return args


def main() -> int:
    args = parse_args()
    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    (logs_dir / "scheduler.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    logger = Logger(logs_dir / "scheduler.log")

    run_root = Path(args.run_root)
    hyp_out = run_root / "hypothesizer"
    cor_out = run_root / "corrector"
    final_model_dir = run_root / "hypothesizer_final"

    state: Dict[str, Any] = {
        "started_at": iso_now(),
        "pid": os.getpid(),
        "host": platform.node(),
        "embedder_model_code": args.embedder_model_code,
        "decoder_model": args.decoder_model,
        "dataset_name": args.dataset_name,
        "recipe": {
            "num_epochs": args.num_epochs,
            "max_seq_length": args.max_seq_length,
            "num_repeat_tokens": args.num_repeat_tokens,
            "learning_rate": args.learning_rate,
            "lr_scheduler_type": args.lr_scheduler_type,
            "warmup_steps": args.warmup_steps,
            "logging_steps": args.logging_steps,
            "eval_steps": args.eval_steps,
            "save_steps": args.save_steps,
            "max_eval_samples": args.max_eval_samples,
            "val_datasets": args.val_datasets,
            "batch_size": {
                "hypothesizer": args.hypothesizer_batch_size,
                "hypothesizer_eval": args.hypothesizer_eval_batch_size,
                "corrector": args.corrector_batch_size,
                "corrector_eval": args.corrector_eval_batch_size,
            },
            "use_frozen_embeddings_as_input": True,
            "bf16": True,
        },
        "paths": {
            "run_root": str(run_root),
            "hypothesizer_output": str(hyp_out),
            "hypothesizer_final_view": str(final_model_dir),
            "corrector_output": str(cor_out),
            "cache_dir": args.cache_dir,
            "logs_dir": args.logs_dir,
            "reports_dir": args.reports_dir,
        },
        "stages": {
            "hypothesizer": {
                "name": "hypothesizer",
                "short": "hypothesizer",
                "experiment": "inversion",
                "gpu": args.hypothesizer_gpu,
                "default_batch_size": args.hypothesizer_batch_size,
                "eval_batch_size": args.hypothesizer_eval_batch_size,
                "batch_size": args.hypothesizer_batch_size,
                "output_dir": str(hyp_out),
                "status": "pending",
                "attempt": 0,
                "extra_args": args.hypothesizer_extra_args,
            },
            "corrector": {
                "name": "corrector",
                "short": "corrector",
                "experiment": "corrector",
                "gpu": args.corrector_gpu,
                "default_batch_size": args.corrector_batch_size,
                "eval_batch_size": args.corrector_eval_batch_size,
                "batch_size": args.corrector_batch_size,
                "output_dir": str(cor_out),
                "corrector_model_alias": str(final_model_dir),
                "status": "pending",
                "attempt": 0,
                "extra_args": args.corrector_extra_args,
            },
        },
    }
    # The corrector cannot start before the hypothesizer exists.
    state["stages"]["corrector"]["status"] = "waiting_for_hypothesizer"
    state["stages"]["corrector"]["status_detail"] = (
        "corrector hypotheses are generated by the trained hypothesizer"
    )

    if args.force_restart:
        for path in (hyp_out, cor_out, final_model_dir):
            if path.exists():
                logger.log(f"--force-restart: removing {path}")
                shutil.rmtree(path, ignore_errors=True)

    write_reports(state, args, logger, force=True)
    logger.log(
        f"Pipeline state: {state['paths']['run_root']}; reports: "
        f"{Path(args.reports_dir) / ('vec2text_' + args.embedder_model_code + '_' + args.dataset_name + '_pipeline.md')}"
    )

    try:
        wait_for_trigger(args, logger)
    except KeyboardInterrupt:
        logger.log("Interrupted while waiting for trigger.")
        return 130

    if not args.skip_corrector_benchmark:
        run_corrector_benchmark(args, state, logger)
        write_reports(state, args, logger, force=True)

    # Stage 1: hypothesizer
    ok = run_stage(state["stages"]["hypothesizer"], state, args, logger)
    if not ok:
        state["stages"]["corrector"]["status"] = "skipped"
        state["stages"]["corrector"]["status_detail"] = "hypothesizer failed"
        write_reports(state, args, logger, force=True)
        return 1

    # Build the clean final-model view (no checkpoint-* subdirs) for the corrector
    ok_final = prepare_final_model_dir(hyp_out, final_model_dir, logger)
    if not ok_final:
        state["stages"]["corrector"]["status"] = "failed"
        state["stages"]["corrector"]["status_detail"] = "could not build final hypothesizer view"
        write_reports(state, args, logger, force=True)
        return 1

    # Stage 2: corrector
    ok = run_stage(state["stages"]["corrector"], state, args, logger)
    if not ok:
        return 1

    logger.log("Pipeline completed successfully.")
    write_reports(state, args, logger, force=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
