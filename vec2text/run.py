import os

import transformers
from vec2text.experiments import experiment_from_args
from vec2text.run_args import DataArguments, ModelArguments, TrainingArguments


def main():
    parser = transformers.HfArgumentParser(
        (ModelArguments, DataArguments, TrainingArguments)
    )
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()
    experiment = experiment_from_args(model_args, data_args, training_args)
    cache_only = os.environ.get("VEC2TEXT_CACHE_ONLY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if cache_only:
        experiment.precompute_datasets()
    else:
        experiment.run()


if __name__ == "__main__":
    main()
