import pandas as pd
import re

from data.data_utils import apply_data_size_limit
from data.hf_snapshot import load_hf_split

ANS_RE = re.compile(r"#### (\-?[0-9\.\,]+)")


def extract_answer(full_ans_text: str) -> str:
    match = ANS_RE.search(full_ans_text)
    if match:
        match_str = match.group(1).strip()
        match_str = match_str.replace(",", "")
        return int(match_str.strip())
    return None


def load_data(args, split="validation"):
    dataset = load_hf_split(
        args.data_dir,
        split,
        path="openai/gsm8k",
        name="main",
        snapshot_key="gsm8k",
    )

    if split == "train":
        dataset = dataset.sample(frac=1, random_state=0).reset_index(drop=True)
    else:
        dataset = apply_data_size_limit(
            dataset.sample(frac=1, random_state=0).reset_index(drop=True),
            args.data_size,
        )

    questions, labels = [], []
    for question, answer in zip(dataset["question"], dataset["answer"]):
        label = extract_answer(answer)
        questions.append(question)
        labels.append(label)

    return questions, labels
