# vec2text

<img src="https://github.com/jxmorris12/vec2text-gif/blob/master/vec2text_v3.gif" width="500" />

This library contains code for doing text embedding inversion. We can train various architectures that reconstruct text sequences from embeddings as well as run pre-trained models. This repository contains code for the papers "Text Embeddings Reveal (Almost) As Much As Text" and "Language Model Inversion".

To get started, install this on PyPI:

```bash
pip install vec2text
```

[Link to Colab Demo](https://colab.research.google.com/drive/14RQFRF2It2Kb8gG3_YDhP_6qE0780L8h?usp=sharing)

### Development

If you're training a model you'll need to set up nltk:
```python
import nltk
nltk.download('punkt')
```

Before pushing any code, please run precommit:
```bash
pre-commit run --all
```


## Usage

### Quick Start

#### 1. Install uv

This project uses [uv](https://github.com/astral-sh/uv) to manage the Python environment and pins **Python 3.12** via `.python-version`.

```bash
# Install uv (choose one)
curl -LsSf https://astral.sh/uv/install.sh | sh
# or, if you already have pip:
pip install uv
```

#### 2. Create the environment and install dependencies

Run from the repository root:

```bash
uv sync
# Behind a proxy: proxychains uv sync
```

- `torch` is installed from PyTorch's **cu130** wheel index (CUDA 13.0 driver) via `[tool.uv.sources]` in `pyproject.toml`. If your driver targets a different CUDA version, update the `pytorch-cu130` index URL in `pyproject.toml` (e.g. `https://download.pytorch.org/whl/cu124`).
- Model weights live under `models/weights/<model>` (this directory is git-ignored, so download or place the weights yourself). The training script auto-downloads any missing embedder / decoder weights into this folder using `scripts/hfd.sh`.
- Training needs the NLTK tokenizer data: `python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"` (already present under `~/nltk_data` on this machine).

#### 3. Prepare datasets

```bash
python scripts/prepare_datasets.py
# or a subset, or cap the number of documents:
python scripts/prepare_datasets.py --datasets msmarco scifact arguana
python scripts/prepare_datasets.py --datasets all --max-docs 100000
```

- BEIR zips / extracted corpora are stored under `VEC2TEXT_BEIR_DATASETS_DIR` (default: the sibling `unsupervised_corpus_poisoning/datasets` folder, falling back to `<repo>/datasets`) and cached as `text` datasets under `$VEC2TEXT_CACHE/beir_datasets` (default `~/.cache/inversion/beir_datasets`). `msmarco` is the default training corpus and is streamed directly from `corpus.jsonl` (no duplicate Arrow cache).
- `--include-hub-val` additionally downloads the standard Hugging Face validation datasets (`ag_news`, `arxiv`, `wikibio`, ...), skipped automatically when offline. `--list` prints the known BEIR dataset names.
- Validation corpora (e.g. `scifact,arguana`) can be selected at training time with `--val_datasets scifact,arguana`; `--val_datasets none` (default) only uses the training corpus's own validation split.
- To reuse already-downloaded BEIR data from the sibling `unsupervised_corpus_poisoning` repo instead of downloading, link it into the repo: `python scripts/prepare_datasets.py --symlink-from ../unsupervised_corpus_poisoning/datasets` (this creates `datasets/<name> -> ...` symlinks for every local corpus; already done in this workspace for `msmarco` and the other BEIR datasets).

#### 4. Train the inversion model (one command)

After `uv sync`, just run the launcher — it automatically uses the repository `.venv` (no manual activation needed):

```bash
bash scripts/train_vec2text_local.sh --embedder_model_code contriever-msmarco
bash scripts/train_vec2text_local.sh --embedder_model_code contriever
bash scripts/train_vec2text_local.sh --embedder_model_code dpr-multi
bash scripts/train_vec2text_local.sh --embedder_model_code e5-base-v2
bash scripts/train_vec2text_local.sh --embedder_model_code ance
bash scripts/train_vec2text_local.sh --embedder_model_code bge-m3
bash scripts/train_vec2text_local.sh --embedder_model_code simlm
bash scripts/train_vec2text_local.sh --embedder_model_code simlm-msmarco
```

- `--embedder_model_code` supports: `contriever`, `contriever-msmarco`, `dpr-multi`, `dpr-single`, `e5-base-v2`, `ance`, `bge-m3`, `simlm`, `simlm-msmarco` (or an explicit local model directory / Hugging Face repo id).
- Missing embedder / decoder weights are downloaded with `scripts/hfd.sh`; embeddings use the canonical pooling for each embedder (mean for Contriever/E5, CLS for ANCE/BGE-M3/SimLM, `pooler_output` for DPR) and E5 passes get the `passage: ` prefix automatically.
- Defaults follow the original GTR recipe (`t5-base`, `msl=128`, 16 repeat tokens, batch size 128, `lr=1e-3`, `constant_with_warmup`, bf16, 100 epochs, frozen input embeddings) and launch `torch.distributed.run` across all visible GPUs. See **Local one-click training** under [Training a model](#training-a-model) for the full list of flags, or run `bash scripts/train_vec2text_local.sh --help`.

The library can be used to embed text and then invert it, or invert directly from embeddings. First you'll need to construct a `Corrector` object which wraps the necessary models, embedders, and tokenizers:

### Load a model via `load_pretrained_corrector`

```python
corrector = vec2text.load_pretrained_corrector("text-embedding-ada-002")
```

### Load a model via `load_corrector`

If you have trained you own custom models using vec2text, you can load them in using the `load_corrector` function.

```python
inversion_model = vec2text.models.InversionModel.from_pretrained("jxm/gtr__nq__32")
corrector_model = vec2text.models.CorrectorEncoderModel.from_pretrained("jxm/gtr__nq__32__correct")

corrector = vec2text.load_corrector(inversion_model, corrector_model)
```

Both `vec2text.models.InversionModel` and `vec2text.models.CorrectorEncoderModel` classes inherit `transformers.PreTrainedModel` therefore you can pass in a Hugging Face model name or path to a local directory.

### Invert text with `invert_strings`

```python
vec2text.invert_strings(
    [
        "Jack Morris is a PhD student at Cornell Tech in New York City",
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity"
    ],
    corrector=corrector,
)
['Morris is a PhD student at Cornell University in New York City',
 'It was the age of incredulity, the age of wisdom, the age of apocalypse, the age of apocalypse, it was the age of faith, the age of best faith, it was the age of foolishness']
```

By default, this will make a single guess (using the hypothesizer). For better results, you can make multiple steps:

```python
vec2text.invert_strings(
    [
        "Jack Morris is a PhD student at Cornell Tech in New York City",
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity"
    ],
    corrector=corrector,
    num_steps=20,
)
['Jack Morris is a PhD student in tech at Cornell University in New York City',
 'It was the best time of the epoch, it was the worst time of the epoch, it was the best time of the age of wisdom, it was the age of incredulity, it was the age of betrayal']
```

And for even better results, you can increase the size of the search space by setting `sequence_beam_width` to a positive integer:

```python
vec2text.invert_strings(
    [
        "Jack Morris is a PhD student at Cornell Tech in New York City",
        "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity"
    ],
    corrector=corrector,
    num_steps=20,
    sequence_beam_width=4,
)
['Jack Morris is a PhD student at Cornell Tech in New York City',
 'It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity']
```

Note that this technique has to store `sequence_beam_width * sequence_beam_width` hypotheses at each step, so if you set it too high, you'll run out of GPU memory.

### Invert embeddings with `invert_embeddings`

If you only have embeddings, you can invert them directly:

```python
import torch

def get_embeddings_openai(text_list, model="text-embedding-ada-002") -> torch.Tensor:
    client = openai.OpenAI()
    response = client.embeddings.create(
        input=text_list,
        model=model,
        encoding_format="float",  # override default base64 encoding...
    )
    outputs.extend([e["embedding"] for e in response["data"]])
    return torch.tensor(outputs)


embeddings = get_embeddings_openai([
       "Jack Morris is a PhD student at Cornell Tech in New York City",
       "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity"
])


vec2text.invert_embeddings(
    embeddings=embeddings.cuda(),
    corrector=corrector
)
['Morris is a PhD student at Cornell University in New York City',
 'It was the age of incredulity, the age of wisdom, the age of apocalypse, the age of apocalypse, it was the age of faith, the age of best faith, it was the age of foolishness']
```

This function also takes the same optional hyperparameters, `num_steps` and `sequence_beam_width`.

### Similarly, you can invert gtr-base embeddings with the following example:

```python
import vec2text
import torch
from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizer, PreTrainedModel


def get_gtr_embeddings(text_list,
                       encoder: PreTrainedModel,
                       tokenizer: PreTrainedTokenizer) -> torch.Tensor:

    inputs = tokenizer(text_list,
                       return_tensors="pt",
                       max_length=128,
                       truncation=True,
                       padding="max_length",).to("cuda")

    with torch.no_grad():
        model_output = encoder(input_ids=inputs['input_ids'], attention_mask=inputs['attention_mask'])
        hidden_state = model_output.last_hidden_state
        embeddings = vec2text.models.model_utils.mean_pool(hidden_state, inputs['attention_mask'])

    return embeddings


encoder = AutoModel.from_pretrained("sentence-transformers/gtr-t5-base").encoder.to("cuda")
tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/gtr-t5-base")
corrector = vec2text.load_pretrained_corrector("gtr-base")

embeddings = get_gtr_embeddings([
       "Jack Morris is a PhD student at Cornell Tech in New York City",
       "It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of foolishness, it was the epoch of belief, it was the epoch of incredulity"
], encoder, tokenizer)

vec2text.invert_embeddings(
    embeddings=embeddings.cuda(),
    corrector=corrector,
    num_steps=20,
)
['Jack Morris Morris is a PhD student at  Cornell Tech in New York City ',
'It was the best of times, it was the worst of times, it was the age of wisdom, it was the epoch of foolishness']

```

### Interpolation

You can mix two embeddings together for interesting results. Given embeddings of the previous two inputs, we can invert their mean:

```python
vec2text.invert_embeddings(
    embeddings=embeddings.mean(dim=0, keepdim=True).cuda(),
    corrector=corrector
)
['Morris was in the age of physics, the age of astronomy, the age of physics, the age of physics PhD at New York']
```

Or do linear interpolation (this isn't particularly interesting, feel free to submit a PR with a cooler example):

```python
import numpy as np

for alpha in np.arange(0.0, 1.0, 0.1):
  mixed_embedding = torch.lerp(input=embeddings[0], end=embeddings[1], weight=alpha)
  text = vec2text.invert_embeddings(
      embeddings=mixed_embedding[None].cuda(),
      corrector=corrector,
      num_steps=20,
      sequence_beam_width=4,
  )[0]
  print(f'alpha={alpha:.1f}\t', text)

alpha=0.0	 Jack Morris is a PhD student at Cornell Tech in New York City
alpha=0.1	 Jack Morris is a PhD student at Cornell Tech in New York City
alpha=0.2	 Jack Morris is a PhD student at Cornell Tech in New York City
alpha=0.3	 Jack Morris is a PhD student at Cornell Institute of Technology in New York City
alpha=0.4	 Jack Morris was a PhD student at Cornell Tech in New York City It is the epoch of wisdom, it is the epoch of incredulity
alpha=0.5	 Jack Morris is a Ph.D. student at Cornell Tech in New York City It was the epoch of wisdom, it was the epoch of incredulity, it was the epoch of times
alpha=0.6	 James Morris is a PhD student at New York Tech It was the epoch of wisdom, it was the age of incredulity, it was the best of times
alpha=0.7	 It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of incredulity, it was the epoch of incredulity at Morris, Ph.D
alpha=0.8	 It was the best of times, it was the worst of times, it was the epoch of wisdom, it was the age of incredulity, it was the age of incredulity
alpha=0.9	 It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of incredulity, it was the age of belief, it was the epoch of foolishness
  ```

## Training a model

Most of the code in this repository facilitates training inversion models, which happens in essentially three steps:

1. Training a 'zero-step' model to generate text from embeddings
2. Using the zero-step model to generate 'hypotheses', the training data for the correction model
3. Training a correction model conditioned on (true embedding, hypothesis, hypothesis embedding) tuples to generate corrected text

Steps 2 and 3 happen together by simply executing the training script. Our code also supports precomputing hypotheses using DDP, which is useful because hypothesis generation on the full MSMARCO can take quite some time (even a few days) on a single GPU. Also note that you'll need a good amount of disk space; for example, storing full-precision ada-2 embeddings for all 8.8m documents from MSMARCO [takes 54 GB of disk space](https://www.wolframalpha.com/input?i=%288.8+million%29+*+%281536%29+*+%2832+bits%290).


### Example: training a GTR corrector

Here's how you might train the zero-step model for GTR:
```bash
python run.py \
  --per_device_train_batch_size 128 \
  --per_device_eval_batch_size 128 \
  --max_seq_length 128 \
  --model_name_or_path t5-base \
  --dataset_name msmarco \
  --embedder_model_name gtr_base \
  --num_repeat_tokens 16 \
  --embedder_no_grad True \
  --num_train_epochs 100 \
  --max_eval_samples 500 \
  --eval_steps 20000 \
  --warmup_steps 10000 \
  --bf16=1 \
  --use_wandb=1 \
  --use_frozen_embeddings_as_input True \
  --experiment inversion \
  --lr_scheduler_type constant_with_warmup \
  --exp_group_name oct-gtr \
  --learning_rate 0.001 \
  --output_dir ./saves/gtr-1 \
  --save_steps 2000
```

Note that there are a lot of options to change things about the data and model architecture. If you want to train the small GTR inverter from the paper, this command will work, but you'll have to reduce the maximum sequence length to 32. Once this model trains, add its path to the file `aliases.py` along with the key `gtr_msmarco__msl128__100epoch` and then run the following command to train the corrector:

```bash
python run.py \
  --per_device_train_batch_size 32 \
  --per_device_eval_batch_size 32 \
  --max_seq_length 128 \
  --model_name_or_path t5-base \
  --dataset_name msmarco \
  --embedder_model_name gtr_base \
  --num_repeat_tokens 16 \
  --embedder_no_grad True \
  --num_train_epochs 100 \
  --max_eval_samples 500 \
  --eval_steps 20000 \
  --warmup_steps 10000 \
  --bf16=1 \
  --use_wandb=1 \
  --use_frozen_embeddings_as_input True \
  --experiment corrector \
  --lr_scheduler_type constant_with_warmup \
  --exp_group_name oct-gtr \
  --learning_rate 0.001 \
  --output_dir ./saves/gtr-corrector-1 \
  --save_steps 2000 \
  --corrector_model_alias gtr_msmarco__msl128__100epoch
```

If using DDP, run the same command using `torchrun run.py` instead of `python run.py`. You can upload these models to the Hugging Face Hub using our script by running `python scripts/upload_model.py <model_alias> <model_hub_name>`.

### Local one-click training for Contriever / DPR / E5 / ANCE / BGE-M3 / SimLM

`scripts/train_vec2text_local.sh` wraps the original GTR-style recipe (t5-base decoder, `msl=128`, 16 repeat tokens, batch size 128, `lr=1e-3`, `constant_with_warmup`, bf16, 100 epochs, frozen input embeddings) for the local environment:

```bash
# Setup (once): create the uv virtualenv
uv sync

# Train a zero-step inverter for one of the supported embedders:
bash scripts/train_vec2text_local.sh --embedder_model_code contriever
bash scripts/train_vec2text_local.sh --embedder_model_code contriever-msmarco
bash scripts/train_vec2text_local.sh --embedder_model_code dpr-multi
bash scripts/train_vec2text_local.sh --embedder_model_code e5-base-v2
bash scripts/train_vec2text_local.sh --embedder_model_code ance
bash scripts/train_vec2text_local.sh --embedder_model_code bge-m3
bash scripts/train_vec2text_local.sh --embedder_model_code simlm
bash scripts/train_vec2text_local.sh --embedder_model_code simlm-msmarco
```

What the launcher does automatically:

- **Models**: resolves the embedder / decoder from `models/weights` (and the sibling `unsupervised_corpus_poisoning/models/weights`), or downloads them with `scripts/hfd.sh` when missing. Embedders can also be passed as an explicit local directory or Hugging Face repo id.
- **Embedding semantics** (matching the UCP retrieval code): Contriever / Contriever-msmarco / E5 use masked mean pooling, ANCE / BGE-M3 / SimLM use CLS pooling, DPR uses the context-encoder `pooler_output`. E5 passages get the `passage: ` prefix automatically; normalization is off by default (enable with `--embedder_normalize 1`). Override with `--embedder_pooling mean|cls|pooler|last` or `--embedder_prefix`.
- **sentence-transformers head modules**: embedders shipped as sentence-transformers checkpoints pack a head after the pooling layer. `AutoModel` only loads the bare transformer, so the launcher now attaches those modules explicitly (`2_Dense` + `3_LayerNorm` for ANCE, `2_Normalize` for BGE-M3 / E5) via `attach_sentence_head` / `apply_sentence_head` in `vec2text/models/model_utils.py`. Without it ANCE's embedding was completely wrong (cosine ~0 against the real ANCE embedding, norm ~17 instead of ~26.8) and BGE-M3 / E5 were unnormalized (norm ~26.5 / ~13.4 instead of 1.0). The head ops are part of the dataset cache key (`embedder_head_ops`), so stale frozen-embedding caches are recomputed automatically. Contriever / SimLM / DPR have no head and are unaffected.
- **Padding**: batches are padded to the longest sequence in the batch (`--dynamic_padding`, default on) instead of always to `max_seq_length`. Because the T5 decoder is causal and the loss ignores `-100`, the padded tail never influences a real position, so loss and gradients are numerically identical (measured max |Δloss| = 9.5e-7, relative gradient difference 5.0e-6) while the step time drops from 1.18 s to 0.71 s (~1.67x) at batch size 128. Pass `--dynamic_padding 0` to reproduce the old fixed-length padding exactly.
- **Data**: uses the local MSMARCO corpus (`VEC2TEXT_MSMARCO_CORPUS_PATH` or the sibling UCP `datasets/msmarco/corpus.jsonl`) instead of downloading from the Hub. Any prepared BEIR corpus can be selected for training with `--dataset_name <name>` (e.g. `--dataset_name scifact`). Validation defaults to the training dataset's own validation split (`--val_datasets none`); use `--val_datasets scifact,arguana` for local BEIR corpora or `--val_datasets auto` for the standard Hub validation sets.
- **Runtime**: launches `torch.distributed.run` on all visible GPUs (override with `--nproc_per_node`), auto-resumes the latest checkpoint (`--resume_from_checkpoint auto`), caches tokenized/frozen-embedding datasets under `VEC2TEXT_CACHE` (default `output/cache/inversion`), and defaults to offline mode (`HF_HUB_OFFLINE=1`, `WANDB_MODE=offline`).

Useful flags: `--bf16/--fp16/--fp32`, `--use_frozen_embeddings_as_input 0` (compute embeddings on the fly instead of precomputing), `--use_wandb 1`, `--use_less_data N` (debug), `--` followed by any extra `vec2text/run.py` arguments. Run `bash scripts/train_vec2text_local.sh --help` for the full list.

### Scheduled full pipeline (hypothesizer -> corrector) and time estimates

- `scripts/scheduler/vec2text_training_pipeline.py` waits until a tmux session stops (default: session `0`), no `reconstruction_model_train_trainer.py` process is running and the GPUs are free, then:
  1. runs a short corrector speed benchmark (`scripts/scheduler/benchmark_vec2text_corrector.py`) on the corrector GPU and estimates the full corrector stage duration (hypothesis precomputation + training);
  2. trains the hypothesizer (zero-step inversion model) on GPU0 with the default recipe;
  3. after the hypothesizer finishes, trains the corrector on GPU1 using the trained hypothesizer to generate hypotheses (the corrector depends on the hypothesizer, so stage 2 starts automatically once stage 1 completes);
  4. on CUDA OOM, halves the per-device batch size and retries from the cached dataset;
  5. writes live timing reports to `output/training_reports/vec2text_<embedder>_<dataset>_pipeline.{json,md}` (data prep time, steps/s, ETA, estimated/actual totals) and keeps training running until completion.
- `scripts/launch_vec2text_pipeline.sh` starts the scheduler in a detached tmux session (`vec2text_pipeline`):

```bash
bash scripts/launch_vec2text_pipeline.sh          # defaults: contriever / t5-base / msmarco, waits for tmux session 0
# or pass scheduler options, e.g. --embedder-model-code contriever --wait-tmux-session 0

# monitor:
tail -f output/logs/pipeline/scheduler.log
cat output/training_reports/vec2text_contriever_msmarco_pipeline.md
```

Outputs default to `output/vec2text_models/<embedder>/<decoder>_<dataset>/{hypothesizer,corrector,hypothesizer_final}` and logs under `output/logs/pipeline/`.


## Pre-trained models

Currently we only support models for inverting OpenAI `text-embedding-ada-002` embeddings but are hoping to add more soon. (We can provide the GTR inverters used in the paper upon request.)

Our models come in one of two forms: a zero-step 'hypothesizer' model that makes a guess for what text is from an embedding and a 'corrector' model that iteratively corrects and re-embeds text to bring it closer to the target embedding. We also support *sequence-level beam search* which makes multiple corrective guesses at each step and takes the one closest to the ground-truth embedding.

### How to upload a pre-trained model to the HuggingFace model hub

1. Add your model to [`CHECKPOINT_FOLDERS_DICT` in `aliases.py`](https://github.com/jxmorris12/vec2text/blob/master/vec2text/aliases.py#L12). This tells our codebase (i) what the name (alias) of your model is and (ii) the folder where its weights are stored.
2. Log into the model hub using `huggingface-cli login`
3. From the project root directory, run `python scripts/upload_model.py <model_alias> <hf_alias>` where `<model_alias>` is the key of the model you added to aliases.py and `<hf_alias>` will be the model's name on HuggingFace

### pre-commit

```bash
pip install isort black flake8 mypy --upgrade
```

```bash
pre-commit run --all
```

#### Evaluate the models from the papers

Here's how to load and evaluate the sequence-length 32 GTR inversion model in the paper:

```python
from vec2text import analyze_utils

experiment, trainer = analyze_utils.load_experiment_and_trainer_from_pretrained(
     "jxm/gtr__nq__32__correct"
)
train_datasets = experiment._load_train_dataset_uncached(
    model=trainer.model,
    tokenizer=trainer.tokenizer,
    embedder_tokenizer=trainer.embedder_tokenizer
)

val_datasets = experiment._load_val_datasets_uncached(
    model=trainer.model,
    tokenizer=trainer.tokenizer,
    embedder_tokenizer=trainer.embedder_tokenizer
)
trainer.args.per_device_eval_batch_size = 16
trainer.sequence_beam_width = 1
trainer.num_gen_recursive_steps = 20
trainer.evaluate(
    eval_dataset=train_datasets["validation"]
)
```


### Sample model-training command for Language Model Inversion

This repository was also used to train language model inverters for our paper *Language Model Inversion*.

This is the dataset of prompts used for training (referred to as "Two Million Instructions" in the manuscript but One Million Instructions on HuggingFace): https://huggingface.co/datasets/wentingzhao/one-million-instructions

Here is a sample command for training a language model inverter:
```bash
python vec2text/run.py \
  --per_device_train_batch_size 16 \
  --per_device_eval_batch_size 16 \
  --max_seq_length 128 \
  --num_train_epochs 100 \
  --max_eval_samples 1000 \
  --eval_steps 25000 \
  --warmup_steps 100000 \
  --learning_rate 0.0002 \
  --dataset_name one_million_instructions \
  --model_name_or_path t5-base \
  --use_wandb=0 \
  --embedder_model_name gpt2 \
  --experiment inversion_from_logits_emb \
  --bf16=1 \
  --embedder_torch_dtype float16 \
  --lr_scheduler_type constant_with_warmup \
  --use_frozen_embeddings_as_input 1 \
  --mock_embedder 0
```

#### Pre-trained models

The models used for our Language Model Inversion paper are available for download from HuggingFace. Here is the [LLAMA-2 base inverter](https://huggingface.co/jxm/t5-base__llama-7b__one-million-instructions__emb) and the [LLAMA-2 chat inverter](https://huggingface.co/jxm/t5-base__llama-7b-chat__one-million-instructions__emb). Those models can also be pre-trained from scratch using this repository (everything you need should be downloaded automatically from HuggingFace). 

The training dataset of 2.33M prompts is available here: https://huggingface.co/datasets/wentingzhao/one-million-instructions
As well as our Private Prompts synthetic evaluation data: https://huggingface.co/datasets/jxm/private_prompts

#### Example

Here's an example of how to evaluate on the Python-Alpaca dataset:

```python
from vec2text import analyze_utils
experiment, trainer = analyze_utils.load_experiment_and_trainer_from_pretrained(
    "jxm/t5-base__llama-7b__one-million-instructions__emb"
)
trainer.model.use_frozen_embeddings_as_input = False
trainer.args.per_device_eval_batch_size = 16
trainer.evaluate(
    eval_dataset=trainer.eval_dataset["python_code_alpaca"].remove_columns("frozen_embeddings").select(range(200))
)
```


### Citations

If you benefit from the code or the research, please cite our papers! 

This repository includes code for two papers:

**Text Embeddings Reveal (Almost) As Much As Text (EMNLP 2023)**

```bibtex
@misc{morris2023text,
      title={Text Embeddings Reveal (Almost) As Much As Text},
      author={John X. Morris and Volodymyr Kuleshov and Vitaly Shmatikov and Alexander M. Rush},
      year={2023},
      eprint={2310.06816},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```

**Language Model Inversion (ICLR 2024)**

```bibtex
@misc{morris2023language,
      title={Language Model Inversion}, 
      author={John X. Morris and Wenting Zhao and Justin T. Chiu and Vitaly Shmatikov and Alexander M. Rush},
      year={2023},
      eprint={2311.13647},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}
```
