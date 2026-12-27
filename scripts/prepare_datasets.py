#!/usr/bin/env python3
"""Prepare the datasets used by vec2text training / evaluation.

This mirrors the dataset preparation script of the sibling
``unsupervised_corpus_poisoning`` repo:

* BEIR datasets (msmarco, scifact, arguana, ...) are downloaded as zips from the
  BEIR server into ``VEC2TEXT_BEIR_DATASETS_DIR`` (default: the sibling UCP
  ``datasets/`` folder, or ``<repo>/datasets``) and cached as single-column
  ``text`` datasets under ``VEC2TEXT_CACHE/beir_datasets``.
* The MSMARCO passage corpus is used as the default training set. When a local
  ``datasets/msmarco/corpus.jsonl`` exists it is used directly (offline-friendly);
  otherwise it is downloaded from the BEIR server.
* The standard validation datasets (ag_news, arxiv, wikibio, ...) are optional
  and only fetched when ``--include-hub-val`` is passed.

Usage:
    python scripts/prepare_datasets.py
    python scripts/prepare_datasets.py --datasets msmarco scifact arguana
    python scripts/prepare_datasets.py --datasets all --max-docs 100000
    # Reuse already-downloaded BEIR datasets (e.g. from the sibling UCP repo) via symlinks:
    python scripts/prepare_datasets.py --symlink-from ../unsupervised_corpus_poisoning/datasets
    python scripts/prepare_datasets.py --list
"""

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from vec2text.data_helpers import (  # noqa: E402
    BEIR_DATASET_NAMES,
    _default_local_beir_dir,
    _local_corpus_path,
    load_beir_dataset_local,
    prepare_beir_datasets,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download and cache the datasets used by vec2text."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["msmarco"],
        help=(
            "BEIR dataset names to prepare (default: msmarco). "
            "Use 'all' for every dataset in BEIR_DATASET_NAMES."
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help=(
            "Directory where BEIR zips / extracted folders live "
            "(default: $VEC2TEXT_BEIR_DATASETS_DIR or the sibling UCP datasets/)."
        ),
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Only keep the first N documents of each corpus (default: all).",
    )
    parser.add_argument(
        "--symlink-from",
        default=None,
        metavar="DIR",
        help=(
            "Directory containing already-downloaded BEIR datasets (e.g. the sibling "
            "unsupervised_corpus_poisoning/datasets). Every dataset folder found there "
            "is linked as <repo>/datasets/<name> -> DIR/<name> instead of downloading."
        ),
    )
    parser.add_argument(
        "--include-hub-val",
        action="store_true",
        help=(
            "Also try to download the standard Hugging Face validation datasets "
            "(ag_news, arxiv, wikibio, ...). Skipped automatically when offline."
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List the known BEIR dataset names and exit.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list:
        print("\n".join(BEIR_DATASET_NAMES))
        return

    names = list(args.datasets)
    if "all" in names:
        names = list(BEIR_DATASET_NAMES)

    repo_datasets_dir = os.path.join(REPO_ROOT, "datasets")
    if args.symlink_from:
        src_root = os.path.abspath(args.symlink_from)
        if not os.path.isdir(src_root):
            raise SystemExit(f"--symlink-from directory does not exist: {src_root}")
        os.makedirs(repo_datasets_dir, exist_ok=True)
        linked = []
        for entry in sorted(os.listdir(src_root)):
            src_dir = os.path.join(src_root, entry)
            if not os.path.isfile(os.path.join(src_dir, "corpus.jsonl")):
                continue
            dst = os.path.join(repo_datasets_dir, entry)
            if os.path.islink(dst) or os.path.isfile(dst):
                os.remove(dst)
            if os.path.islink(dst) or os.path.isfile(dst) or os.path.exists(dst):
                print(f"[prepare_datasets] keeping existing {dst}", flush=True)
                continue
            os.symlink(src_dir, dst)
            linked.append(entry)
            print(f"[prepare_datasets] symlink {dst} -> {src_dir}", flush=True)
        print(
            f"[prepare_datasets] linked {len(linked)} dataset(s): {linked}",
            flush=True,
        )

    data_dir = args.data_dir or _default_local_beir_dir()
    print(f"[prepare_datasets] BEIR data dir: {data_dir}", flush=True)
    print(f"[prepare_datasets] datasets: {names}", flush=True)

    summary = prepare_beir_datasets(
        names=names, data_dir=data_dir, max_docs=args.max_docs
    )

    if "msmarco" in names:
        msmarco_path = os.environ.get("VEC2TEXT_MSMARCO_CORPUS_PATH") or _local_corpus_path(
            "msmarco"
        )
        if msmarco_path and os.path.isfile(msmarco_path):
            size_gb = os.path.getsize(msmarco_path) / 1e9
            print(
                f"[prepare_datasets] msmarco training corpus: {msmarco_path} "
                f"({size_gb:.2f} GB)",
                flush=True,
            )
        else:
            print(
                "[prepare_datasets] WARNING: local msmarco corpus.jsonl was not found; "
                "training will fall back to downloading from the Hugging Face Hub.",
                flush=True,
            )

    if args.include_hub_val:
        from vec2text.data_helpers import load_standard_val_datasets

        print("[prepare_datasets] loading standard validation datasets ...", flush=True)
        val = load_standard_val_datasets()
        for name, dataset in val.items():
            print(f"[prepare_datasets] val '{name}': {len(dataset)} documents", flush=True)

    print("[prepare_datasets] summary:", flush=True)
    for name, count in summary.items():
        print(f"  {name}: {count} documents", flush=True)
    print("[prepare_datasets] done.", flush=True)


if __name__ == "__main__":
    main()
