"""CommonsenseQA (HuggingFace: tau/commonsense_qa)."""

from data.data_utils import apply_data_size_limit
from data.hf_snapshot import load_hf_split

HF_PATH = "tau/commonsense_qa"
SNAPSHOT_KEY = "commonsense_qa"

_TEMPLATE = "{}\n(A) {}\n(B) {}\n(C) {}\n(D) {}\n(E) {}\n\n"


def _choice_texts(choices) -> list[str] | None:
    if isinstance(choices, dict):
        texts = choices.get("text")
    else:
        texts = None
    if texts is None:
        return None
    return [str(t).strip() for t in list(texts)]


def load_data(args, split="validation"):
    hf_split = "validation" if split == "test" else split
    dataset = load_hf_split(
        args.data_dir,
        hf_split,
        path=HF_PATH,
        snapshot_key=SNAPSHOT_KEY,
        parquet_repo=HF_PATH,
    )

    dataset = apply_data_size_limit(
        dataset.sample(frac=1, random_state=0).reset_index(drop=True),
        args.data_size,
    )

    questions, labels = [], []
    for ctx, choices, answer in zip(
        dataset["question"], dataset["choices"], dataset["answerKey"]
    ):
        options = _choice_texts(choices)
        if not options or len(options) != 5:
            continue
        question = _TEMPLATE.format(
            ctx, options[0], options[1], options[2], options[3], options[4]
        )
        key = str(answer).strip().upper()
        if key not in "ABCDE":
            continue
        questions.append(question)
        labels.append(f"({key})")

    return questions, labels
