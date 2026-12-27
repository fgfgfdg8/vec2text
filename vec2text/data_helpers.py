import csv
import json
import logging
import os
import random
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import datasets
import torch

from vec2text.run_args import BEIR_DATASET_NAMES, DataArguments
from vec2text.utils import dataset_map_multi_worker, get_num_proc

logger = logging.getLogger(__name__)

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BEIR_DOWNLOAD_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
)


def _human(nbytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(nbytes) < 1024.0:
            return f"{nbytes:3.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def _default_local_beir_dir() -> str:
    return os.environ.get(
        "VEC2TEXT_BEIR_DATASETS_DIR",
        os.path.abspath(
            os.path.join(
                _REPO_ROOT, "..", "unsupervised_corpus_poisoning", "datasets"
            )
        ),
    )


def _local_corpus_path(name: str) -> Optional[str]:
    """Locate a local BEIR-format corpus.jsonl for ``name``, if one exists."""
    env_var = f"VEC2TEXT_{name.upper().replace('-', '_')}_CORPUS_PATH"
    env_path = os.environ.get(env_var)
    if env_path and os.path.isfile(env_path):
        return env_path
    candidates = [
        os.path.join(_default_local_beir_dir(), name, "corpus.jsonl"),
        os.path.join(_REPO_ROOT, "datasets", name, "corpus.jsonl"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _load_local_jsonl_dataset(path: str) -> datasets.Dataset:
    return datasets.load_dataset("json", data_files=path, split="train")


def _download_url(url: str, save_path: str, chunk_size: int = 1024 * 1024) -> None:
    """Resumable download with newline-based progress (no tqdm carriage returns)."""
    import requests

    tmp_path = save_path + ".part"
    name = os.path.basename(save_path)
    headers = {}
    mode = "wb"
    done = 0
    if os.path.exists(tmp_path):
        done = os.path.getsize(tmp_path)
        if done > 0:
            headers["Range"] = f"bytes={done}-"
            mode = "ab"
            print(f"[download] {name}: resuming from {_human(done)}", flush=True)

    print(f"[download] {name}: connecting ...", flush=True)
    r = requests.get(url, stream=True, timeout=(30, 60), headers=headers)
    if r.status_code == 416:
        r.close()
        os.replace(tmp_path, save_path)
        print(f"[download] {name}: already complete ({_human(done)})", flush=True)
        return
    if r.status_code not in (200, 206):
        r.raise_for_status()
    if r.status_code == 200:
        done = 0
        mode = "wb"

    total = int(r.headers.get("Content-Length", 0))
    total = total + done if total else 0
    if total:
        print(f"[download] {name}: starting ({_human(done)}/{_human(total)})", flush=True)
    else:
        print(f"[download] {name}: starting (size unknown)", flush=True)

    start = time.time()
    last = start
    downloaded = done
    with open(tmp_path, mode) as fd:
        for chunk in r.iter_content(chunk_size=chunk_size):
            if not chunk:
                continue
            fd.write(chunk)
            downloaded += len(chunk)
            now = time.time()
            if now - last >= 1.0:
                last = now
                elapsed = max(now - start, 1e-9)
                speed = (downloaded - done) / elapsed
                if total:
                    pct = downloaded / total * 100.0
                    print(
                        f"[download] {name}: {_human(downloaded)}/{_human(total)} "
                        f"({pct:5.1f}%) {_human(speed)}/s",
                        flush=True,
                    )
                else:
                    print(
                        f"[download] {name}: {_human(downloaded)} {_human(speed)}/s",
                        flush=True,
                    )
    r.close()
    os.replace(tmp_path, save_path)
    print(f"[download] {name}: done ({_human(downloaded)})", flush=True)


def _unzip(zip_file: str, out_dir: str) -> None:
    name = os.path.basename(zip_file)
    with zipfile.ZipFile(zip_file, "r") as z:
        members = z.infolist()
        total = len(members)
        print(f"[unzip] {name}: extracting {total} files ...", flush=True)
        start = time.time()
        last = start
        for i, member in enumerate(members, 1):
            z.extract(member, path=out_dir)
            now = time.time()
            if now - last >= 1.0 or i == total:
                last = now
                print(f"[unzip] {name}: {i}/{total} files ({now - start:.0f}s)", flush=True)
    print(f"[unzip] {name}: done", flush=True)


def _zip_is_valid(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except Exception:
        return False


def download_and_unzip_beir(name: str, out_dir: Optional[str] = None) -> str:
    """Download and extract a BEIR dataset zip into ``out_dir/<name>``."""
    out_dir = out_dir or _default_local_beir_dir()
    os.makedirs(out_dir, exist_ok=True)
    url = BEIR_DOWNLOAD_URL.format(name)
    zip_file = os.path.join(out_dir, f"{name}.zip")
    extracted_dir = os.path.join(out_dir, name)

    if os.path.isfile(zip_file) and _zip_is_valid(zip_file):
        print(f"[data] {name}: archive already present and valid", flush=True)
    else:
        for stale in (zip_file, zip_file + ".part"):
            if os.path.isfile(stale):
                print(f"[data] {name}: removing stale/invalid file {stale}", flush=True)
                os.remove(stale)
        print(f"[data] {name}: not found, downloading from {url}", flush=True)
        _download_url(url, zip_file)

    if not os.path.isdir(extracted_dir):
        print(f"[data] {name}: unzipping ...", flush=True)
        _unzip(zip_file, out_dir)
    else:
        print(f"[data] {name}: already extracted at {extracted_dir}", flush=True)
    return extracted_dir


def load_beir_corpus_texts(
    name: str, data_dir: Optional[str] = None, max_docs: Optional[int] = None
) -> List[str]:
    """Read the ``text`` field of every document in a BEIR ``corpus.jsonl``.

    Uses a local copy under ``VEC2TEXT_BEIR_DATASETS_DIR`` (or the sibling UCP
    ``datasets/`` folder) when present, otherwise downloads the BEIR zip.
    """
    data_dir = data_dir or _default_local_beir_dir()
    corpus_path = os.path.join(data_dir, name, "corpus.jsonl")
    if not os.path.isfile(corpus_path):
        download_and_unzip_beir(name, data_dir)
    if not os.path.isfile(corpus_path):
        raise FileNotFoundError(f"BEIR corpus not found: {corpus_path}")

    texts: List[str] = []
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            doc = json.loads(line)
            texts.append(doc.get("text", ""))
            if max_docs is not None and len(texts) >= max_docs:
                break
    return texts


def load_beir_dataset_local(
    name: str, data_dir: Optional[str] = None, max_docs: Optional[int] = None
) -> datasets.Dataset:
    """Load a BEIR corpus as a single-column ``text`` dataset (cached on disk)."""
    cache_root = os.environ.get(
        "VEC2TEXT_BEIR_CACHE",
        os.path.join(
            os.environ.get("VEC2TEXT_CACHE", os.path.expanduser("~/.cache/inversion")),
            "beir_datasets",
        ),
    )
    dataset_path = os.path.join(cache_root, name)
    if os.path.isdir(dataset_path):
        return datasets.load_from_disk(dataset_path)
    texts = load_beir_corpus_texts(name, data_dir=data_dir, max_docs=max_docs)
    dataset = datasets.Dataset.from_list([{"text": t} for t in texts])
    os.makedirs(cache_root, exist_ok=True)
    dataset.save_to_disk(dataset_path)
    return dataset


def prepare_beir_datasets(
    names: Optional[List[str]] = None,
    data_dir: Optional[str] = None,
    max_docs: Optional[int] = None,
) -> Dict[str, int]:
    """Download/extract BEIR datasets and cache them as ``text`` datasets.

    Returns a mapping ``{name: number_of_documents}``.
    """
    names = names or BEIR_DATASET_NAMES
    data_dir = data_dir or _default_local_beir_dir()
    os.makedirs(data_dir, exist_ok=True)
    summary: Dict[str, int] = {}
    for i, name in enumerate(names, 1):
        print(f"[{i}/{len(names)}] preparing BEIR dataset '{name}' ...", flush=True)
        if name == "msmarco":
            # The MSMARCO corpus is streamed directly from corpus.jsonl at training
            # time, so only make sure the BEIR copy exists (don't duplicate it as
            # an Arrow dataset).
            corpus_path = os.path.join(data_dir, name, "corpus.jsonl")
            if not os.path.isfile(corpus_path):
                download_and_unzip_beir(name, data_dir)
            count = 0
            with open(corpus_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        count += 1
                        if max_docs is not None and count >= max_docs:
                            break
            summary[name] = count
        else:
            dataset = load_beir_dataset_local(name, data_dir=data_dir, max_docs=max_docs)
            summary[name] = len(dataset)
        print(f"[{i}/{len(names)}] '{name}': {summary[name]} documents", flush=True)
    return summary


def retain_dataset_columns(
    d: datasets.Dataset, allowed_columns: List[str]
) -> datasets.Dataset:
    column_names_to_remove = [c for c in d.features if c not in allowed_columns]
    return d.remove_columns(column_names_to_remove)


def load_nq_dpr_corpus() -> datasets.Dataset:
    return datasets.load_dataset("jxm/nq_corpus_dpr")


def load_msmarco_corpus() -> datasets.Dataset:
    # has columns ["title", "text"]. only one split ("train")
    # Prefer a local msmarco corpus.jsonl (BEIR format) when present so that
    # training works offline; fall back to the Hugging Face Hub dataset.
    local_path = os.environ.get("VEC2TEXT_MSMARCO_CORPUS_PATH") or _local_corpus_path(
        "msmarco"
    )
    if local_path and os.path.isfile(local_path):
        logger.info("Loading local msmarco corpus from %s", local_path)
        return _load_local_jsonl_dataset(local_path)
    dataset_dict = datasets.load_dataset("Tevatron/msmarco-passage-corpus")
    return dataset_dict["train"]


def create_omi_ex(ex: Dict[str, str]) -> Dict[str, str]:
    ex["text"] = ex["user"]
    return ex


def create_ompi_ex(ex: Dict[str, str]) -> Dict[str, str]:
    ex["user"] = ex["user"].strip()
    ex["system"] = ex["system"].strip()
    ex["text"] = ex["system"] + "\n\n" + ex["user"]
    ex["prefix"] = ex["system"] + "\n\n"
    ex["suffix"] = ex["user"]
    return ex


def get_world_size() -> int:
    try:
        return torch.distributed.get_world_size()
    except (RuntimeError, ValueError):
        return 1


def load_one_million_paired_instructions() -> datasets.Dataset:
    # has only "train" split, and "system" (system prompt)
    # and "user" (user input) columns
    dataset_dict = datasets.load_dataset("wentingzhao/one-million-paired-instructions")
    dataset_dict = dataset_map_multi_worker(
        dataset_dict,
        map_fn=create_ompi_ex,
        num_proc=get_num_proc(),
    )

    return dataset_dict["train"]


def load_one_million_instructions() -> datasets.Dataset:
    # has only "train" split, and "system" (system prompt)
    # and "user" (user input) columns
    dataset_dict = datasets.load_dataset("wentingzhao/one-million-instructions")
    dataset_dict = dataset_map_multi_worker(dataset_dict, create_ompi_ex)

    return dataset_dict["train"]


def load_anthropic_toxic_prompts() -> datasets.Dataset:
    d = datasets.load_dataset("wentingzhao/anthropic-hh-first-prompt")["train"]
    d = d.rename_column("user", "text")
    return d


def load_luar_reddit() -> datasets.Dataset:
    d = datasets.load_dataset("friendshipkim/reddit_eval_embeddings_luar")
    d = d.rename_column("full_text", "text")
    d = d.rename_column("embedding", "frozen_embeddings")
    return d


def dataset_from_args(data_args: DataArguments) -> datasets.DatasetDict:
    """Loads a dataset from data_args create in `run_args`."""
    if data_args.dataset_name == "nq":
        raw_datasets = load_nq_dpr_corpus()
        raw_datasets["validation"] = raw_datasets["dev"]
    elif data_args.dataset_name == "msmarco":
        raw_datasets = load_msmarco_corpus()
        raw_datasets = raw_datasets.train_test_split(test_size=0.01)
        raw_datasets["validation"] = raw_datasets["test"]
    elif data_args.dataset_name == "one_million_instructions":
        raw_datasets = load_one_million_instructions()
        raw_datasets = raw_datasets.train_test_split(test_size=0.01)
        raw_datasets["validation"] = raw_datasets["test"]
    elif data_args.dataset_name == "one_million_paired_instructions":
        raw_datasets = load_one_million_paired_instructions()
        raw_datasets = raw_datasets.train_test_split(test_size=0.01)
        raw_datasets["validation"] = raw_datasets["test"]
    elif data_args.dataset_name == "one_million_instructions":
        raw_datasets = load_one_million_instructions()
        raw_datasets = raw_datasets.train_test_split(test_size=0.01)
        raw_datasets["validation"] = raw_datasets["test"]
    elif data_args.dataset_name == "luar_reddit":
        all_luar_datasets = load_luar_reddit()
        raw_datasets = datasets.DatasetDict(
            {
                "train": all_luar_datasets["candidates"],
                "validation": all_luar_datasets["queries"],
            }
        )
    else:
        # Any other name is treated as a (local) BEIR corpus, e.g. "scifact".
        local_path = _local_corpus_path(data_args.dataset_name)
        if local_path is None:
            raise ValueError(
                f"unsupported dataset {data_args.dataset_name}; "
                f"known BEIR corpora can be prepared with scripts/prepare_datasets.py"
            )
        logger.info(
            "Loading local BEIR dataset '%s' from %s",
            data_args.dataset_name,
            local_path,
        )
        raw_datasets = _load_local_jsonl_dataset(local_path)
        raw_datasets = raw_datasets.train_test_split(test_size=0.01)
        raw_datasets["validation"] = raw_datasets["test"]
    return raw_datasets


def load_ag_news_test() -> datasets.Dataset:
    return datasets.load_dataset("ag_news")["test"]


def load_xsum_val(col: str) -> datasets.Dataset:
    d = datasets.load_dataset("xsum")["validation"]
    d = d.rename_column(col, "text")
    return d


def load_wikibio_val() -> datasets.Dataset:
    d = datasets.load_dataset("wiki_bio", trust_remote_code=True)["val"]
    d = d.rename_column("target_text", "text")
    return d


def load_arxiv_val() -> datasets.Dataset:
    d = datasets.load_dataset("ccdv/arxiv-summarization")["validation"]
    d = d.rename_column("abstract", "text")
    return d


def load_python_code_instructions_18k_alpaca() -> datasets.Dataset:
    d = datasets.load_dataset("iamtarun/python_code_instructions_18k_alpaca")["train"]
    d = d.rename_column("instruction", "text")
    return d


def load_beir_corpus(name: str) -> List[str]:
    """Load a BEIR corpus (first 100k documents) as a list of texts.

    Prefers a local BEIR copy (``VEC2TEXT_BEIR_DATASETS_DIR`` or the sibling UCP
    ``datasets/`` folder) and downloads the BEIR zip when missing.
    """
    MAX_N = 100_000
    if name == "cqadupstack":
        full_corpus: List[str] = []
        for folder in [
            "android",
            "english",
            "gaming",
            "gis",
            "mathematica",
            "physics",
            "programmers",
            "stats",
            "tex",
            "unix",
            "webmasters",
            "wordpress",
        ]:
            full_corpus.extend(
                load_beir_corpus_texts(
                    os.path.join("cqadupstack", folder), max_docs=MAX_N
                )
            )
        random.shuffle(full_corpus)
        return full_corpus[:MAX_N]
    return load_beir_corpus_texts(name, max_docs=MAX_N)


def load_beir_dataset(name: str) -> datasets.Dataset:
    cache_path = (
        datasets.config.HF_DATASETS_CACHE
    )  # something like /home/jxm3/.cache/huggingface/datasets
    dataset_path = os.path.join(cache_path, "emb_inv_beir", name)
    # print(f"loading BEIR dataset: {name}")
    if os.path.exists(dataset_path):
        logging.info("Loading BEIR dataset %s path %s", dataset_path)
        dataset = datasets.load_from_disk(dataset_path)
    else:
        logging.info(
            "Loading BEIR dataset %s from JSON (slow) at path %s", dataset_path
        )
        corpus = load_beir_corpus(name=name)
        dataset = datasets.Dataset.from_list([{"text": t} for t in corpus])
        os.makedirs(os.path.join(cache_path, "emb_inv_beir"), exist_ok=True)
        dataset.save_to_disk(dataset_path)
        logging.info("Saved BEIR dataset as HF path %s", dataset_path)
    return dataset


def load_beir_datasets() -> datasets.DatasetDict:
    all_beir_datasets = [
        ####### public datasets #######
        "arguana",
        "climate-fever",
        "cqadupstack",
        "dbpedia-entity",
        "fever",
        "fiqa",
        "hotpotqa",
        "msmarco",
        "nfcorpus",
        "nq",
        "quora",
        "scidocs",
        "scifact",
        "trec-covid",
        "webis-touche2020",
        ####### private datasets #######
        "signal1m",
        "trec-news",
        "robust04",
        "bioasq",
    ]
    return datasets.DatasetDict({k: load_beir_dataset(k) for k in all_beir_datasets})


def _load_local_beir_val_datasets(names: List[str]) -> Dict[str, datasets.Dataset]:
    d = {}
    for name in names:
        path = _local_corpus_path(name)
        if path is None:
            logger.warning(
                "Local validation corpus for '%s' not found (looked under %s)",
                name,
                _default_local_beir_dir(),
            )
            continue
        logger.info("Loading local validation corpus %s from %s", name, path)
        d[name] = retain_dataset_columns(_load_local_jsonl_dataset(path), ["text"])
    return d


def load_standard_val_datasets() -> datasets.DatasetDict:
    """Loads a pre-defined set of standard val datasets.

    Set ``VEC2TEXT_VAL_DATASETS`` to control this:
      - ``auto`` (default): try the standard Hub datasets, fall back to local BEIR
        corpora, and finally to an empty dict (only the training dataset's own
        validation split is evaluated).
      - ``none``: return no extra validation datasets.
      - a comma-separated list of BEIR dataset names (e.g. ``scifact,arguana``):
        load those local ``corpus.jsonl`` files.
    """
    mode = os.environ.get("VEC2TEXT_VAL_DATASETS", "auto").strip()
    if mode.lower() in {"none", "off", "0", "false", ""}:
        return datasets.DatasetDict({})
    if mode.lower() != "auto":
        names = [n.strip() for n in mode.split(",") if n.strip()]
        return datasets.DatasetDict(_load_local_beir_val_datasets(names))

    loaders = {
        "ag_news": load_ag_news_test,
        "anthropic_toxic_prompts": load_anthropic_toxic_prompts,
        "arxiv": load_arxiv_val,
        "python_code_alpaca": load_python_code_instructions_18k_alpaca,
        # "xsum_doc": lambda: load_xsum_val("document"),
        # "xsum_summ": lambda: load_xsum_val("summary"),
        "wikibio": load_wikibio_val,
    }
    d = {}
    for name, loader in loaders.items():
        try:
            d[name] = retain_dataset_columns(loader(), ["text"])
        except Exception as e:  # offline / missing dataset: skip it
            logger.warning("Skipping validation dataset '%s': %s", name, e)
    if not d:
        d = _load_local_beir_val_datasets(["scifact", "arguana"])
    return datasets.DatasetDict(d)
