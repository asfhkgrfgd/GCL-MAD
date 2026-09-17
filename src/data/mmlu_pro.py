"""MMLU-Pro (HuggingFace: TIGER-Lab/MMLU-Pro, 10-option multiple choice)."""

from __future__ import annotations

from data.data_utils import apply_data_size_limit
from data.hf_snapshot import load_hf_split

HF_PATH = "TIGER-Lab/MMLU-Pro"
SNAPSHOT_KEY = "mmlu-pro"
SNAPSHOT_SPLITS = ("test", "validation")
CHOICE_LETTERS = "ABCDEFGHIJ"


def _format_question(question: str, options: list) -> str:
    lines = [str(question).strip()]
    for letter, opt in zip(CHOICE_LETTERS, options):
        lines.append(f"({letter}) {opt}")
    return "\n".join(lines) + "\n\n"


def _normalize_label(answer, answer_index) -> str:
    if answer is not None and str(answer).strip():
        key = str(answer).strip().upper()
        if len(key) == 1 and key in CHOICE_LETTERS:
            return f"({key})"
    try:
        idx = int(answer_index)
        if 0 <= idx < len(CHOICE_LETTERS):
            return f"({CHOICE_LETTERS[idx]})"
    except (TypeError, ValueError):
        pass
    return ""


def _resolve_hf_split(split: str) -> str:
    if split == "validation":
        return "validation"
    return "test"


def load_data(args, split="validation"):
    if split == "train":
        raise ValueError("TIGER-Lab/MMLU-Pro has no train split; use test or validation")

    hf_split = _resolve_hf_split(split)
    dataset = load_hf_split(
        args.data_dir,
        hf_split,
        path=HF_PATH,
        snapshot_key=SNAPSHOT_KEY,
        parquet_repo=HF_PATH,
        parquet_splits=SNAPSHOT_SPLITS,
    )

    dataset = apply_data_size_limit(
        dataset.sample(frac=1, random_state=0).reset_index(drop=True),
        args.data_size,
    )

    questions, labels = [], []
    for query, options, answer, answer_index in zip(
        dataset["question"],
        dataset["options"],
        dataset["answer"],
        dataset["answer_index"],
    ):
        opts = list(options) if options is not None else []
        if len(opts) < 2 or len(opts) > len(CHOICE_LETTERS):
            continue
        label = _normalize_label(answer, answer_index)
        if not label:
            continue
        questions.append(_format_question(query, opts))
        labels.append(label)

    return questions, labels
