#!/usr/bin/env python3
"""Micro-benchmark for estimating the vec2text *corrector* stage training time.

It measures, with the default recipe shapes (T5-base decoder, max_seq_length=128,
num_repeat_tokens=16, corrector batch size 32, hypothesis generation batch size
2*batch_size):
  * seconds per corrector training step (forward + backward + AdamW step, bf16)
  * generated hypotheses per second (InversionModel.generate)
  * hypothesis re-embedding examples per second (embedder forward)

The measured rates are used by scripts/scheduler/vec2text_training_pipeline.py to
estimate how long the corrector stage (hypothesis precomputation + training) will
take, before the hypothesizer has finished training.

Usage:
    python scripts/scheduler/benchmark_vec2text_corrector.py --output /tmp/bench.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

# This file lives in <repo>/scripts/scheduler/, so the repo root is three levels up.
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402

from vec2text.models.config import InversionConfig  # noqa: E402
from vec2text.models.corrector_encoder import CorrectorEncoderModel  # noqa: E402
from vec2text.models.inversion import InversionModel  # noqa: E402

EMBEDDER_HUB_IDS = {
    "contriever": "facebook/contriever",
    "contriever-msmarco": "facebook/contriever-msmarco",
    "dpr-multi": "facebook/dpr-ctx_encoder-multiset-base",
    "dpr-single": "facebook/dpr-ctx_encoder-single-nq-base",
    "e5-base-v2": "intfloat/e5-base-v2",
    "ance": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "bge-m3": "BAAI/bge-m3",
    "simlm": "intfloat/simlm-base-msmarco",
    "simlm-msmarco": "intfloat/simlm-base-msmarco-finetuned",
}
DECODER_HUB_IDS = {
    "t5-base": "google-t5/t5-base",
    "t5-large": "google-t5/t5-large",
    "t5-small": "google-t5/t5-small",
}


def is_complete_model_dir(path: str) -> bool:
    if not os.path.isdir(path) or not os.path.isfile(os.path.join(path, "config.json")):
        return False
    return any(
        os.path.isfile(os.path.join(path, name))
        for name in (
            "model.safetensors",
            "pytorch_model.bin",
            "model.safetensors.index.json",
            "pytorch_model.bin.index.json",
        )
    )


def resolve_model_dir(code: str, hub_ids: dict, roots) -> str:
    if is_complete_model_dir(code):
        return os.path.abspath(code)
    repo_id = hub_ids.get(code) or (code if "/" in code else None)
    names = [code] + ([repo_id.split("/")[-1]] if repo_id else [])
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for name in names:
            cand = os.path.join(root, name)
            if is_complete_model_dir(cand):
                return os.path.abspath(cand)
    return repo_id or code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder-model-code", default="contriever")
    parser.add_argument("--decoder-model", default="t5-base")
    parser.add_argument("--model-root", default=str(REPO_ROOT / "models" / "weights"))
    parser.add_argument(
        "--extra-model-roots",
        default=str(REPO_ROOT.parent / "unsupervised_corpus_poisoning" / "models" / "weights"),
        help="colon-separated additional model roots",
    )
    parser.add_argument("--max-seq-length", type=int, default=128)
    parser.add_argument("--num-repeat-tokens", type=int, default=16)
    parser.add_argument("--corrector-batch-size", type=int, default=32)
    parser.add_argument(
        "--generate-batch-size",
        type=int,
        default=0,
        help="batch size used for hypothesis generation (default: 2 * corrector-batch-size)",
    )
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--train-steps", type=int, default=5)
    parser.add_argument("--gen-warmup", type=int, default=1)
    parser.add_argument("--gen-batches", type=int, default=2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=None)
    parser.add_argument("--num-train-examples", type=int, default=None)
    parser.add_argument("--num-epochs", type=float, default=100.0)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(0)
    use_amp = device.type == "cuda"

    roots = [args.model_root] + [
        p for p in args.extra_model_roots.split(":") if p
    ]
    decoder_dir = resolve_model_dir(args.decoder_model, DECODER_HUB_IDS, roots)
    embedder_dir = resolve_model_dir(args.embedder_model_code, EMBEDDER_HUB_IDS, roots)
    print(f"[benchmark] decoder={decoder_dir}", flush=True)
    print(f"[benchmark] embedder={embedder_dir}", flush=True)
    print(f"[benchmark] device={device}, amp={'bf16' if use_amp else 'off'}", flush=True)

    config = InversionConfig(
        model_name_or_path=decoder_dir,
        embedder_model_name=embedder_dir,
        max_seq_length=args.max_seq_length,
        num_repeat_tokens=args.num_repeat_tokens,
        embedder_no_grad=True,
        embedder_fake_with_zeros=False,
        use_frozen_embeddings_as_input=True,
        encoder_dropout_disabled=False,
        decoder_dropout_disabled=False,
        embeddings_from_layer_n=None,
        freeze_strategy="none",
        embedder_model_api=None,
        use_lora=False,
        embedder_torch_dtype="float32",
        embedding_transform_strategy="repeat",
        embedder_gaussian_noise_level=0.0,
        embedder_pooling="auto",
        embedder_normalize=False,
        embedder_prefix=None,
        corrector_ignore_hypothesis_embedding=False,
    )

    print("[benchmark] loading InversionModel (hypothesizer) ...", flush=True)
    inversion_model = InversionModel(config).to(device)
    inversion_model.eval()
    for p in inversion_model.parameters():
        p.requires_grad_(False)

    print("[benchmark] loading CorrectorEncoderModel ...", flush=True)
    corrector = CorrectorEncoderModel(config).to(device)
    corrector.train()

    tokenizer = inversion_model.tokenizer
    embedder_tokenizer = inversion_model.embedder_tokenizer
    embedder_dim = inversion_model.embedder_dim

    bs = args.corrector_batch_size
    gen_bs = args.generate_batch_size or (2 * bs)
    dummy_text = (
        "The quick brown fox jumps over the lazy dog near the river bank while "
        "scientists study dense retrieval models and text inversion. "
    )
    dummy_texts = [dummy_text] * max(bs, gen_bs)

    def amp_ctx():
        if use_amp:
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize()

    # ---------------- corrector training step ----------------
    encoded = tokenizer(
        dummy_texts[:bs],
        padding="max_length",
        truncation=True,
        max_length=args.max_seq_length,
        return_tensors="pt",
    )
    ids = encoded["input_ids"].to(device)
    attn = encoded["attention_mask"].to(device)
    labels = ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100
    frozen_embeddings = (
        torch.randn(bs, embedder_dim, device=device) * 0.1
    ).float()
    hypothesis_embedding = (
        torch.randn(bs, embedder_dim, device=device) * 0.1
    ).float()
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=1e-3, eps=1e-6, weight_decay=0.01)

    train_step_times = []
    for i in range(args.warmup_steps + args.train_steps):
        optimizer.zero_grad(set_to_none=True)
        sync()
        t0 = time.perf_counter()
        with amp_ctx():
            outputs = corrector(
                embedding=frozen_embeddings,
                hypothesis_embedding=hypothesis_embedding,
                hypothesis_input_ids=ids,
                hypothesis_attention_mask=attn,
                labels=labels,
            )
            loss = outputs.loss
        loss.backward()
        optimizer.step()
        sync()
        dt = time.perf_counter() - t0
        if i >= args.warmup_steps:
            train_step_times.append(dt)
    sec_per_step = sum(train_step_times) / max(1, len(train_step_times))
    print(
        f"[benchmark] corrector train step: {sec_per_step:.4f} s/step "
        f"({1.0 / sec_per_step:.3f} steps/s) over {len(train_step_times)} steps",
        flush=True,
    )

    # ---------------- hypothesis generation ----------------
    gen_kwargs = {
        "early_stopping": False,
        "num_beams": 1,
        "do_sample": False,
        "no_repeat_ngram_size": 0,
        "max_length": args.max_seq_length,
    }
    frozen_gen = (
        torch.randn(gen_bs, embedder_dim, device=device) * 0.1
    ).float()
    gen_times = []
    with torch.no_grad():
        for i in range(args.gen_warmup + args.gen_batches):
            sync()
            t0 = time.perf_counter()
            with amp_ctx():
                _ = inversion_model.generate(
                    inputs={"frozen_embeddings": frozen_gen},
                    generation_kwargs=gen_kwargs,
                )
            sync()
            dt = time.perf_counter() - t0
            if i >= args.gen_warmup:
                gen_times.append(dt)
    gen_sec = sum(gen_times) / max(1, len(gen_times))
    gen_rate = gen_bs / gen_sec
    print(
        f"[benchmark] hypothesis generation: {gen_sec:.4f} s for {gen_bs} examples "
        f"({gen_rate:.2f} examples/s)",
        flush=True,
    )

    # ---------------- hypothesis re-embedding ----------------
    emb_enc = embedder_tokenizer(
        dummy_texts[:gen_bs],
        padding="max_length",
        truncation=True,
        max_length=args.max_seq_length,
        return_tensors="pt",
    )
    emb_ids = emb_enc["input_ids"].to(device)
    emb_mask = emb_enc["attention_mask"].to(device)
    emb_times = []
    with torch.no_grad():
        for i in range(args.gen_warmup + args.gen_batches):
            sync()
            t0 = time.perf_counter()
            with amp_ctx():
                _ = inversion_model.call_embedding_model(
                    input_ids=emb_ids, attention_mask=emb_mask
                )
            sync()
            dt = time.perf_counter() - t0
            if i >= args.gen_warmup:
                emb_times.append(dt)
    emb_sec = sum(emb_times) / max(1, len(emb_times))
    emb_rate = gen_bs / emb_sec
    print(
        f"[benchmark] hypothesis re-embedding: {emb_sec:.4f} s for {gen_bs} examples "
        f"({emb_rate:.2f} examples/s)",
        flush=True,
    )

    combined_rate = 1.0 / (1.0 / gen_rate + 1.0 / emb_rate)
    result = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "amp": "bf16" if use_amp else None,
        "embedder_model_code": args.embedder_model_code,
        "decoder_model": args.decoder_model,
        "max_seq_length": args.max_seq_length,
        "num_repeat_tokens": args.num_repeat_tokens,
        "corrector_batch_size": bs,
        "generate_batch_size": gen_bs,
        "corrector_training_seconds_per_step": sec_per_step,
        "corrector_training_steps_per_second": 1.0 / sec_per_step,
        "hypothesis_generation_seconds_per_batch": gen_sec,
        "hypothesis_generation_examples_per_second": gen_rate,
        "hypothesis_embedding_seconds_per_batch": emb_sec,
        "hypothesis_embedding_examples_per_second": emb_rate,
        "hypothesis_precompute_examples_per_second": combined_rate,
        "peak_gpu_memory_gb": (
            torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
        ),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    if args.num_train_examples:
        n = int(args.num_train_examples)
        steps_per_epoch = max(1, (n + bs - 1) // bs)
        total_steps = int(round(steps_per_epoch * args.num_epochs))
        train_seconds = total_steps * sec_per_step
        precompute_seconds = n / combined_rate
        result["estimate"] = {
            "num_train_examples": n,
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "estimated_precompute_seconds": precompute_seconds,
            "estimated_training_seconds": train_seconds,
            "estimated_total_seconds": precompute_seconds + train_seconds,
        }

    print("[benchmark] result: " + json.dumps(result, indent=2), flush=True)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
