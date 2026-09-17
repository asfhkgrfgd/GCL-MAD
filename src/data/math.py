"""MATH competition dataset (HuggingFace: qwedsacf/competition_math)."""

from __future__ import annotations

import re

import numpy as np

from data.data_utils import apply_data_size_limit
from data.hf_snapshot import load_hf_split

HF_PATH = "qwedsacf/competition_math"
SNAPSHOT_KEY = "competition_math"

_UNICODE_GREEK = {
    "π": r"\pi",
    "Π": r"\Pi",
    "θ": r"\theta",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "σ": r"\sigma",
    "φ": r"\phi",
    "ω": r"\omega",
}

_SLASH_FRAC_RE = re.compile(r"(-?\d+)/(-?\d+)")


def _last_boxed_only_string(string: str) -> str | None:
    """Return the last \\boxed{...} or \\fbox{...} span in *string*."""
    for marker in ("\\boxed", "\\fbox"):
        idx = string.rfind(marker)
        if idx < 0:
            continue
        depth = 0
        for i in range(idx, len(string)):
            if string[i] == "{":
                depth += 1
            elif string[i] == "}":
                depth -= 1
                if depth == 0:
                    return string[idx : i + 1]
    return None


def _remove_boxed(s: str) -> str:
    for prefix in (r"\boxed{", r"\fbox{"):
        if s.startswith(prefix) and s.endswith("}"):
            return s[len(prefix) : -1]
    return s


def extract_boxed_answer(solution: str) -> str:
    """Extract inner content from the last \\boxed{...} in a MATH solution."""
    boxed = _last_boxed_only_string(solution or "")
    if not boxed:
        return ""
    return _remove_boxed(boxed).strip()


def _convert_slash_fractions(s: str) -> str:
    prev = None
    while prev != s:
        prev = s
        s = _SLASH_FRAC_RE.sub(r"\\frac{\1}{\2}", s)
    return s


def _repair_truncated_latex(s: str) -> str:
    if re.search(r"\\sqrt\{[^}]*$", s):
        s = s + "}"
    return s


def _is_tuple_string(s: str) -> bool:
    return len(s) >= 2 and s[0] == "(" and s[-1] == ")"


def _split_tuple_elements(s: str) -> list[str]:
    inner = s[1:-1]
    parts: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in inner:
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
            continue
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        buf.append(ch)
    parts.append("".join(buf))
    return parts


def _prepare_for_sympy(s: str) -> str:
    expr = s
    while True:
        match = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", expr)
        if not match:
            break
        num, den = match.group(1), match.group(2)
        expr = expr[: match.start()] + f"(({num})/({den}))" + expr[match.end() :]
    expr = expr.replace(r"\pi", "pi")
    expr = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", expr)
    expr = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", expr)
    expr = re.sub(r"\^([A-Za-z0-9])", r"**\1", expr)
    expr = re.sub(r"(\d)([A-Za-z(])", r"\1*\2", expr)
    expr = re.sub(r"(\d)\(", r"\1*(", expr)
    expr = re.sub(r"\)(\d)", r")*\1", expr)
    expr = re.sub(r"\)\(", r")*(", expr)
    expr = re.sub(r"([A-Za-z])\(", r"\1*(", expr)
    return expr


def _sympy_equiv(a: str, b: str) -> bool:
    try:
        from sympy import expand, simplify, sympify
    except ImportError:
        return False
    try:
        ea = expand(sympify(_prepare_for_sympy(a)))
        eb = expand(sympify(_prepare_for_sympy(b)))
        return simplify(ea - eb) == 0
    except Exception:
        return False


def normalize_math_label(text: str) -> str:
    """Normalize gold/model answers to a canonical LaTeX-ish string."""
    if text is None:
        return ""
    s = str(text).strip()
    if not s:
        return ""

    s = s.replace("$", "")
    for uni, latex in _UNICODE_GREEK.items():
        s = s.replace(uni, latex)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\d?frac\s*\{", r"\\frac{", s)
    s = re.sub(r"\s+", "", s)
    s = _repair_truncated_latex(s)
    s = _convert_slash_fractions(s)

    try:
        val = float(s.replace(",", ""))
        rounded = np.round(val, 1)
        if rounded == int(rounded):
            return int(rounded)
        return rounded
    except (TypeError, ValueError):
        pass
    return s


def math_answers_equal(pred, gold) -> bool:
    """Return True when pred matches gold after normalization or symbolic equivalence."""
    pred_norm = normalize_math_label(pred)
    gold_norm = normalize_math_label(gold)
    if pred_norm == "" or gold_norm == "":
        return False
    if pred_norm == gold_norm:
        return True

    try:
        if float(pred_norm) == float(gold_norm):
            return True
    except (TypeError, ValueError):
        pass

    if _is_tuple_string(str(pred_norm)) and _is_tuple_string(str(gold_norm)):
        pred_parts = _split_tuple_elements(str(pred_norm))
        gold_parts = _split_tuple_elements(str(gold_norm))
        if len(pred_parts) == len(gold_parts):
            return all(
                math_answers_equal(p, g) for p, g in zip(pred_parts, gold_parts)
            )

    return _sympy_equiv(str(pred_norm), str(gold_norm))


def load_data(args, split="validation"):
    # Hub dataset only exposes `train`; use it for eval splits too.
    dataset = load_hf_split(
        args.data_dir,
        "train",
        path=HF_PATH,
        snapshot_key=SNAPSHOT_KEY,
    )

    dataset = dataset.sample(frac=1, random_state=0).reset_index(drop=True)
    if split != "train":
        dataset = apply_data_size_limit(dataset, args.data_size)

    questions, labels = [], []
    for problem, solution in zip(dataset["problem"], dataset["solution"]):
        questions.append(problem)
        labels.append(normalize_math_label(extract_boxed_answer(solution)))

    return questions, labels
