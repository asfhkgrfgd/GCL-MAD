"""Run output naming helpers shared by main pipelines and retry runners."""


def sanitize_filename_label(label: str) -> str:
    """Filesystem-safe slug for API model names in output paths."""
    s = str(label).strip()
    for ch in r'\/:*?"<>|':
        s = s.replace(ch, "-")
    return s.replace(" ", "_") or "model"


def run_jsonl_stem(
    data: str,
    api_model: str = None,
    *,
    model: str = "debate",
) -> str:
    """Output filename stem: {dataset}__{api_model}_{model}."""
    data_label = sanitize_filename_label(data)
    model_label = sanitize_filename_label(api_model or "model")
    mode_label = sanitize_filename_label(model)
    return f"{data_label}__{model_label}_{mode_label}"


def run_log_stem(
    data: str,
    api_model: str = None,
    *,
    model: str = "debate",
) -> str:
    """Log filename stem: {dataset}__{api_model}__{model}."""
    data_label = sanitize_filename_label(data)
    model_label = sanitize_filename_label(api_model or "model")
    mode_label = sanitize_filename_label(model)
    return f"{data_label}__{model_label}__{mode_label}"
