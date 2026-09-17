"""GPQA multiple-choice dataset (HuggingFace: Idavidrein/gpqa, config gpqa_main)."""

from __future__ import annotations

import random
from typing import Any, Mapping

from data.hf_snapshot import load_hf_split

HF_PATH = "Idavidrein/gpqa"
HF_CONFIG = "gpqa_main"
SNAPSHOT_KEY = "gpqa_main"
CSV_FILE = "gpqa_main.csv"
# Public mirror of gpqa_main.csv (same schema); official repo is gated.
CSV_REPO = "Wanfq/gpqa"
CHOICE_LETTERS = "ABCD"

_TEMPLATE = "{}\n(A) {}\n(B) {}\n(C) {}\n(D) {}\n\n"


def _field(row: Mapping[str, Any], *names: str) -> str:
    for name in names:
        if name in row and row[name] is not None:
            return str(row[name]).strip()
    raise KeyError(f"GPQA row missing any of {names!r}; keys={list(row.keys())}")


def _shuffle_choices(
    correct: str,
    incorrect: list[str],
    rng: random.Random,
) -> tuple[list[str], int]:
    choices = incorrect + [correct]
    rng.shuffle(choices)
    return choices, choices.index(correct)


def format_example(row: Mapping[str, Any], rng: random.Random) -> tuple[str, str]:
    question = _field(row, "Question", "question")
    correct = _field(row, "Correct Answer", "correct_answer", "answer")
    incorrect = [
        _field(row, "Incorrect Answer 1", "incorrect_answer_1"),
        _field(row, "Incorrect Answer 2", "incorrect_answer_2"),
        _field(row, "Incorrect Answer 3", "incorrect_answer_3"),
    ]
    choices, correct_idx = _shuffle_choices(correct, incorrect, rng)
    prompt = _TEMPLATE.format(question, choices[0], choices[1], choices[2], choices[3])
    label = f"({CHOICE_LETTERS[correct_idx]})"
    return prompt, label


def load_data(args, split="validation"):
    # Hub CSV is exposed as `train`; use it for eval splits too.
    dataset = load_hf_split(
        args.data_dir,
        "train",
        path=HF_PATH,
        name=HF_CONFIG,
        snapshot_key=SNAPSHOT_KEY,
        csv_repo=CSV_REPO,
        csv_files={"train": CSV_FILE},
    )

    seed = getattr(args, "seed", 42)
    dataset = dataset.sample(frac=1, random_state=0).reset_index(drop=True)
    # GPQA always uses the full shuffled set (--data_size -1 or any value).

    questions, labels = [], []
    for idx, row in dataset.iterrows():
        rng = random.Random((seed, int(idx)))
        question, label = format_example(row, rng)
        questions.append(question)
        labels.append(label)

    return questions, labels
