import json
import os
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import transformers
from sentence_transformers import SentenceTransformer

EMBEDDER_MODEL_NAMES = [
    "bert",
    "bert__random_init",
    "contriever",
    "contriever-msmarco",
    "dpr",
    "dpr-single",
    "dpr-multi",
    "e5-base-v2",
    "ance",
    "bge-m3",
    "simlm",
    "simlm-msmarco",
    "gte_base",
    "gtr_base",
    "gtr_base__random_init",
    "medicalai/ClinicalBERT",
    "gtr_large",
    "ance_tele",
    "dpr_st",
    "gtr_base_st",
    "gte_base_st",
    "paraphrase-distilroberta",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L12-v2",
    "meta-llama/Llama-2-7b-hf",
    "meta-llama/Llama-2-13b-hf",
    "meta-llama/Llama-2-7b-chat-hf",
    "meta-llama/Llama-2-13b-chat-hf",
    "nomic-ai/nomic-embed-text-v1",
    "gpt2",
    "gpt2-medium",
    "gpt2-large",
    "gpt2-xl",
]

# Short embedder codes -> Hugging Face repo ids. A local directory path can also
# be passed directly as the embedder name; it takes precedence in the loader.
EMBEDDER_HUB_IDS = {
    "contriever": "facebook/contriever",
    "contriever-msmarco": "facebook/contriever-msmarco",
    "contriever_msmarco": "facebook/contriever-msmarco",
    "dpr": "facebook/dpr-ctx_encoder-single-nq-base",
    "dpr-single": "facebook/dpr-ctx_encoder-single-nq-base",
    "dpr-multi": "facebook/dpr-ctx_encoder-multiset-base",
    "e5-base-v2": "intfloat/e5-base-v2",
    "e5-large-v2": "intfloat/e5-large-v2",
    "ance": "sentence-transformers/msmarco-roberta-base-ance-firstp",
    "ance_tele": "OpenMatch/ance-tele_nq_psg-encoder",
    "bge-m3": "BAAI/bge-m3",
    "bge_m3": "BAAI/bge-m3",
    "simlm": "intfloat/simlm-base-msmarco",
    "simlm-msmarco": "intfloat/simlm-base-msmarco-finetuned",
    "gtr_base": "sentence-transformers/gtr-t5-base",
    "gtr_large": "sentence-transformers/gtr-t5-large",
    "gte_base": "thenlper/gte-base",
    "paraphrase-distilroberta": "sentence-transformers/paraphrase-distilroberta-base-v1",
}

# Text prefixes the official embedders expect on corpus/passage inputs. Stored
# without the trailing ": " (callers format as f"{prefix}: {text}").
EMBEDDER_TEXT_PREFIXES = {
    "nomic-ai/nomic-embed-text-v1": "search_document",
    "nomic-ai/nomic-embed-text-v1.5": "search_document",
    "e5-base-v2": "passage",
    "intfloat/e5-base-v2": "passage",
    "e5-large-v2": "passage",
    "intfloat/e5-large-v2": "passage",
}

EMBEDDER_POOLING_STRATEGIES = ["auto", "mean", "cls", "pooler", "last"]


FREEZE_STRATEGIES = ["decoder", "encoder_and_decoder", "encoder", "none"]
EMBEDDING_TRANSFORM_STRATEGIES = ["repeat"]


def get_device():
    """
    Function that checks
    for GPU availability and returns
    the appropriate device.
    :return: torch.device
    """
    if torch.cuda.is_available():
        dev = "cuda"
    elif torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    device = torch.device(dev)
    return device


device = get_device()


def disable_dropout(model: nn.Module):
    dropout_modules = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    for m in dropout_modules:
        m.p = 0.0
    print(
        f"Disabled {len(dropout_modules)} dropout modules from model type {type(model)}"
    )


def freeze_params(model: nn.Module):
    total_num_params = 0
    for name, params in model.named_parameters():
        params.requires_grad = False
        total_num_params += params.numel()
    # print(f"Froze {total_num_params} params from model type {type(model)}")


def mean_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    B, S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.sum(dim=1) / attention_mask.sum(dim=1)[:, None]
    assert pooled_outputs.shape == (B, D)
    return pooled_outputs


def max_pool(hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    B, S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.max(dim=1).values
    assert pooled_outputs.shape == (B, D)
    return pooled_outputs


def stack_pool(
    hidden_states: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    B, S, D = hidden_states.shape
    unmasked_outputs = hidden_states * attention_mask[..., None]
    pooled_outputs = unmasked_outputs.reshape((B, S * D))  # stack along seq length
    assert pooled_outputs.shape == (B, S * D)
    return pooled_outputs


def embedder_text_prefix(name: Optional[str]) -> Optional[str]:
    """Return the passage prefix expected by an embedder (e.g. 'passage' for E5)."""
    if not name:
        return None
    lowered = name.lower().rstrip("/")
    base = os.path.basename(lowered)
    for key, prefix in EMBEDDER_TEXT_PREFIXES.items():
        if lowered == key or lowered.endswith("/" + key) or base == os.path.basename(key):
            return prefix
    if "nomic-embed-text" in lowered:
        return "search_document"
    if base in {"e5-base-v2", "e5-base", "e5-large-v2", "e5-large"}:
        return "passage"
    return None


def _is_dpr_config(config) -> bool:
    if config is None:
        return False
    model_type = (getattr(config, "model_type", "") or "").lower()
    archs = getattr(config, "architectures", None) or []
    return "dpr" in model_type or any("dpr" in (a or "").lower() for a in archs)


def _is_dpr_model(model: nn.Module) -> bool:
    if _is_dpr_config(getattr(model, "config", None)):
        return True
    dpr_cls = getattr(transformers, "DPRContextEncoder", None)
    if dpr_cls is not None and isinstance(model, dpr_cls):
        return True
    question_cls = getattr(transformers, "DPRQuestionEncoder", None)
    return question_cls is not None and isinstance(model, question_cls)


def _read_local_pooling_config(path: str) -> Optional[str]:
    """Read sentence-transformers' 1_Pooling/config.json from a local model dir."""
    if not path or not os.path.isdir(path):
        return None
    pooling_cfg = os.path.join(path, "1_Pooling", "config.json")
    if not os.path.isfile(pooling_cfg):
        return None
    try:
        with open(pooling_cfg, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    except Exception:
        return None
    if cfg.get("pooling_mode_cls_token"):
        return "cls"
    if cfg.get("pooling_mode_mean_tokens"):
        return "mean"
    return None


def infer_embedder_pooling(name: str, model: nn.Module, pooling: str = "auto") -> str:
    """Decide how to turn an embedder's token states into a sentence embedding.

    ``auto`` reproduces the canonical pooling for the embedders supported here:
    Contriever / E5 -> mean pooling, ANCE / BGE-M3 / SimLM -> CLS, DPR ->
    ``pooler_output`` (which is the CLS/projected state of the DPR context encoder).
    """
    if pooling and pooling != "auto":
        if pooling not in EMBEDDER_POOLING_STRATEGIES:
            raise ValueError(
                f"unknown embedder_pooling {pooling}; expected one of {EMBEDDER_POOLING_STRATEGIES}"
            )
        return pooling

    if _is_dpr_model(model):
        return "pooler"

    candidates = [
        name or "",
        getattr(getattr(model, "config", None), "_name_or_path", "") or "",
    ]
    for candidate in candidates:
        local_pool = _read_local_pooling_config(candidate)
        if local_pool is not None:
            return local_pool

    label = " ".join(candidates).lower()
    base = os.path.basename((name or "").rstrip("/")).lower()
    if (
        "contriever" in label
        or base in {"e5-base-v2", "e5-base", "e5-large-v2", "e5-large"}
        or "e5-base" in base
        or "e5-large" in base
    ):
        return "mean"
    if "ance" in label:
        return "cls"
    if "bge" in label:
        return "cls"
    if "simlm" in label:
        return "cls"
    if "gtr" in label:
        return "mean"
    # Default: preserve historical vec2text behavior for BERT-like encoders
    # (use the pooler head if present, otherwise mean pooling).
    if hasattr(model, "pooler"):
        return "pooler"
    return "mean"


def load_embedder_and_tokenizer(name: str, torch_dtype: str, **kwargs):
    # TODO make abstract/argparse for it etc.
    # name = "gpt2" #### <--- TEMP. For debugging. Delete!
    model_kwargs = {
        "low_cpu_mem_usage": True,  # Not compatible with DeepSpeed
        "output_hidden_states": False,
    }

    resolved_name = EMBEDDER_HUB_IDS.get(name, name)
    is_local_dir = os.path.isdir(resolved_name)

    # DPR must be loaded as a *context* encoder: AutoModel maps model_type "dpr"
    # to DPRQuestionEncoder, leaving ctx_encoder.* weights uninitialized.
    dpr_config = None
    if is_local_dir:
        try:
            dpr_config = transformers.AutoConfig.from_pretrained(resolved_name)
        except Exception:
            dpr_config = None
    dpr_requested = (
        name in {"dpr", "dpr-single", "dpr-multi"}
        or "dpr-ctx_encoder" in resolved_name.lower()
        or "dpr-ctx_encoder" in name.lower()
        or _is_dpr_config(dpr_config)
    )

    if name == "dpr_st":
        # TODO figure out why model w/ sentence transformers gives different results.
        model = SentenceTransformer(
            "sentence-transformers/facebook-dpr-question_encoder-multiset-base"
        )
        tokenizer = model.tokenizer
    elif dpr_requested:
        model = transformers.DPRContextEncoder.from_pretrained(
            resolved_name, **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(resolved_name)
    elif name == "bert":
        model = transformers.AutoModel.from_pretrained(
            "bert-base-uncased", **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    elif name == "bert__random_init":
        config = transformers.AutoConfig.from_pretrained("bert-base-uncased")
        model = transformers.AutoModel.from_config(config)
        tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    elif name == "gtr_base":
        model = transformers.AutoModel.from_pretrained(
            "sentence-transformers/gtr-t5-base", **model_kwargs
        ).encoder
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
    elif name == "gtr_large":
        model = transformers.AutoModel.from_pretrained(
            "sentence-transformers/gtr-t5-large", **model_kwargs
        ).encoder
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/gtr-t5-large"
        )
    elif name == "gtr_base__random_init":
        config = transformers.AutoConfig.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
        model = transformers.AutoModel.from_config(config).encoder
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/gtr-t5-base"
        )
    elif name == "gtr_base_st":
        model = SentenceTransformer("sentence-transformers/gtr-t5-base")
        tokenizer = model.tokenizer
    elif name == "gtr_large_st":
        model = SentenceTransformer("sentence-transformers/gtr-t5-large")
        tokenizer = model.tokenizer
    elif name == "gte_base":
        model = transformers.AutoModel.from_pretrained(
            "thenlper/gte-base", **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "thenlper/gte-base"
        )
    elif name == "gte_base_st":
        model = SentenceTransformer('thenlper/gte-base')
        tokenizer = model.tokenizer
    elif name == "ance_tele":
        model = transformers.AutoModel.from_pretrained(
            "OpenMatch/ance-tele_nq_psg-encoder", **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "OpenMatch/ance-tele_nq_psg-encoder"
        )
    elif name == "paraphrase-distilroberta":
        model = transformers.AutoModel.from_pretrained(
            "sentence-transformers/paraphrase-distilroberta-base-v1", **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            "sentence-transformers/paraphrase-distilroberta-base-v1"
        )
    elif name == "medicalai/ClinicalBERT":
        model = transformers.AutoModel.from_pretrained(
            "medicalai/ClinicalBERT", **model_kwargs
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained("medicalai/ClinicalBERT")
    elif name.startswith("gpt2"):
        model = transformers.AutoModelForCausalLM.from_pretrained(
            name,
            **model_kwargs,
        )
        # model.to_bettertransformer()
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)
        tokenizer.pad_token = tokenizer.eos_token
    elif name.startswith("meta-llama/Llama-2-70b"):
        bnb_config = transformers.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model_config = transformers.AutoConfig.from_pretrained(
            name,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            name,
            trust_remote_code=True,
            config=model_config,
            quantization_config=bnb_config,
            device_map="auto",
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)
        model.eval()
    elif name.startswith("meta-llama/"):
        if torch_dtype == "float32":
            torch_dtype = torch.float32
        elif torch_dtype == "float16":
            torch_dtype = torch.float16
        elif torch_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        model = transformers.AutoModelForCausalLM.from_pretrained(
            name,
            **model_kwargs,
            token=os.environ.get("LLAMA_TOKEN"),
            torch_dtype=torch_dtype,
            **kwargs,
        )
        # if torch_dtype is not torch.float32:
        #     model.to_bettertransformer()
        tokenizer = transformers.AutoTokenizer.from_pretrained(name)
        tokenizer.pad_token = tokenizer.eos_token
    elif name.startswith("sentence-transformers/"):
        model = SentenceTransformer(resolved_name)
        tokenizer = model.tokenizer
    elif name.startswith("nomic-ai/nomic-embed-text-v1"):
        model = SentenceTransformer(
            "nomic-ai/nomic-embed-text-v1", trust_remote_code=True
        )
        tokenizer = model.tokenizer
    else:
        print(f"WARNING: Trying to initialize from unknown embedder {name}")
        config = None
        try:
            config = transformers.AutoConfig.from_pretrained(resolved_name)
        except Exception:
            config = None
        if _is_dpr_config(config):
            model = transformers.DPRContextEncoder.from_pretrained(
                resolved_name, **model_kwargs
            )
        else:
            model = transformers.AutoModel.from_pretrained(
                resolved_name, **model_kwargs
            )
        tokenizer = transformers.AutoTokenizer.from_pretrained(resolved_name)

    # model = torch.compile(model)
    return model, tokenizer


def load_encoder_decoder(
    model_name: str, lora: bool = False
) -> transformers.AutoModelForSeq2SeqLM:
    model_kwargs: Dict[str, Any] = {
        "low_cpu_mem_usage": True,
    }
    if lora:
        model_kwargs.update(
            {
                "load_in_8bit": True,
                "device_map": "auto",
            }
        )
    return transformers.AutoModelForSeq2SeqLM.from_pretrained(
        model_name, **model_kwargs
    )


def load_tokenizer(name: str, max_length: int) -> transformers.PreTrainedTokenizer:
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        name,
        padding="max_length",
        truncation="max_length",
        max_length=max_length,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Disable super annoying warning:
    # https://github.com/huggingface/transformers/issues/22638
    tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
    return tokenizer
