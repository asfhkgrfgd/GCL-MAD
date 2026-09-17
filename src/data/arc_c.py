"""ARC-Challenge (allenai/ai2_arc, config ARC-Challenge)."""

from data.data_utils import apply_data_size_limit
from data.hf_snapshot import load_hf_split

HF_PATH = "allenai/ai2_arc"
HF_CONFIG = "ARC-Challenge"
SNAPSHOT_KEY = "arc-c"

_TEMPLATE = "{}\n(A) {}\n(B) {}\n(C) {}\n(D) {}\n\n"


def _resolve_hf_split(split: str) -> str:
    if split == "train":
        return "train"
    if split == "validation":
        return "validation"
    return "test"


def load_data(args, split="validation"):
    hf_split = _resolve_hf_split(split)
    dataset = load_hf_split(
        args.data_dir,
        hf_split,
        path=HF_PATH,
        name=HF_CONFIG,
        snapshot_key=SNAPSHOT_KEY,
        parquet_repo=HF_PATH,
        parquet_prefix=HF_CONFIG,
    )

    dataset = dataset.sample(frac=1, random_state=0).reset_index(drop=True)
    if hf_split != "train":
        dataset = apply_data_size_limit(dataset, args.data_size)

    questions, labels = [], []
    for question, choices, answer_key in zip(
        dataset["question"], dataset["choices"], dataset["answerKey"]
    ):
        texts = choices.get("text") or choices.get("texts")
        option_labels = choices.get("label") or choices.get("labels")
        if not texts or len(texts) != 4:
            continue
        if option_labels and len(option_labels) == 4:
            by_label = {
                str(lab).strip().upper(): str(txt).strip()
                for lab, txt in zip(option_labels, texts)
            }
            ordered = [by_label.get(letter, texts[i]) for i, letter in enumerate("ABCD")]
        else:
            ordered = [str(t).strip() for t in texts[:4]]

        key = str(answer_key).strip().upper()
        if key not in "ABCD":
            continue

        prompt = _TEMPLATE.format(
            question.strip(),
            ordered[0],
            ordered[1],
            ordered[2],
            ordered[3],
        )
        questions.append(prompt)
        labels.append(f"({key})")

    return questions, labels
