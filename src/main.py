import argparse
import random
from datetime import datetime
import numpy as np
import torch
from env_config import DEFAULT_API_MODEL, configure_args_from_api_env, list_env_api_models

def get_args():
    parser = argparse.ArgumentParser()
    # environment
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="out/")

    # data
    parser.add_argument("--data_dir", type=str, default="./datasets/")
    parser.add_argument(
        "--data",
        type=str,
        default="gsm8k",
        help="Dataset (default: gsm8k): gsm8k (GSM8K), math (MATH), csqa (CSQA), "
        "arc-c (ARC-C), mmlu-pro (MMLU-Pro), gpqa (GPQA, full set)",
    )
    parser.add_argument(
        "--data_size",
        type=int,
        default=300,
        help="Number of samples to run after shuffle; -1 for the full split",
    )
    parser.add_argument(
        "--data_idx",
        type=int,
        default=None,
        help="If set, run only this 0-based sample index (skips jsonl resume)",
    )
    env_models = list_env_api_models()
    api_model_help = (
        f"API config name; loads env/<name>.env. Available: {', '.join(env_models)}"
        if env_models
        else "API config name; loads env/<name>.env"
    )

    parser.add_argument(
        "--api_model",
        type=str,
        default=DEFAULT_API_MODEL,
        help=api_model_help,
    )

    # run statistics (on by default)
    parser.add_argument(
        "--log_tokens",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Track API tokens and log per-sample average input/output tokens (default: on)",
    )

    parser.add_argument(
        "--log_time",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Track wall-clock time (seconds) for this dataset run and log to logs.tsv (default: on)",
    )

    args = parser.parse_args()
    configure_args_from_api_env(args, args.api_model.strip())
    return args

if __name__ == "__main__":
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    args.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

    if args.data_size == -1:
        from data.data_utils import resolve_data_size
        args.data_size = resolve_data_size(args)

    from model.debate import run_debate
    run_debate(args)

