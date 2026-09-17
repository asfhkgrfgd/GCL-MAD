def apply_data_size_limit(dataset, data_size: int):
    """Truncate shuffled dataset to data_size samples; -1 keeps the full split."""
    if data_size < 0:
        return dataset
    return dataset.head(data_size)


def resolve_data_size(args, split="test") -> int:
    """Return the effective sample count for args.data_size (-1 means full split)."""
    if args.data_size >= 0:
        return args.data_size
    questions, _ = load_data(args, split=split)
    return len(questions)


def load_data(args, split):
    if args.data == "gsm8k":
        from data.gsm8k import load_data as load_gsm8k

        return load_gsm8k(args, split=split)
    if args.data == "math":
        from data.math import load_data as load_math

        return load_math(args, split=split)
    if args.data == "csqa":
        from data.csqa import load_data as load_csqa

        return load_csqa(args, split=split)
    if args.data == "arc-c":
        from data.arc_c import load_data as load_arc_c

        return load_arc_c(args, split=split)
    if args.data == "mmlu-pro":
        from data.mmlu_pro import load_data as load_mmlu_pro

        return load_mmlu_pro(args, split=split)
    if args.data == "gpqa":
        from data.gpqa import load_data as load_gpqa

        return load_gpqa(args, split=split)
    raise ValueError(
        f"Unsupported dataset: {args.data!r}. "
        "Choose from: gsm8k, math, csqa, arc-c, mmlu-pro, gpqa."
    )
