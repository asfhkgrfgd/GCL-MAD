

import argparse, sys, os, copy, time, random, json, pickle, re, collections
from itertools import combinations
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from datetime import datetime
from rouge_score import rouge_scorer

from model.utils.prompts import is_mcq_data

ROUGE = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'])




def get_instruction_suffix(args):
    if args.data in ["gsm8k", "math"]:
        if args.bae :
            return ' Make sure to state your answer at the end of the response.'
        elif args.cot :
            return " Make sure to state your final answer in curly brackets at the very end of your response, just like: '{final answer: 123}'. Let's think step by step."
        else :
            return ' Make sure to state your final answer in curly brackets at the very end of your response, just like: "{final answer: 123}".'
    elif is_mcq_data(args.data):
        if args.bae :
            return ' Put your final answer in the form (X) at the end of your response.'
        elif args.cot :
            return " Make sure to state your final answer choice in curly brackets at the very end of your response, just like: '{final answer: (A)}'. Let's think step by step."
        else :
            return ' Make sure to state your final answer choice in curly brackets at the very end of your response, just like: "{final answer: (A)}".'


def parse_agent_json(response: str):
    """Parse JSON object from agent structured output."""
    if not response or not response.strip():
        return None
    text = response.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


_FINAL_ANSWER_PREFIX_RE = re.compile(
    r"\{\s*final\s+answer\s*:\s*",
    re.IGNORECASE,
)

_FINAL_ANSWER_DICT_KEYS = ("final answer", "final_answer", "answer")


def _extract_brace_balanced_final_answer(text: str) -> str | None:
    """Extract payload from {final answer: ...} with nested LaTeX braces."""
    matches = list(_FINAL_ANSWER_PREFIX_RE.finditer(text))
    if not matches:
        return None
    match = matches[-1]
    open_brace = match.start()
    payload_start = match.end()
    depth = 0
    for i in range(open_brace, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[payload_start:i].strip()
    return None


def _unwrap_answer_raw(answer_raw):
    """Coerce agent answer field (str, dict, number, list) to a string payload."""
    if answer_raw is None:
        return ""
    if isinstance(answer_raw, (int, float, np.integer, np.floating)):
        return str(answer_raw)
    if isinstance(answer_raw, list):
        if not answer_raw:
            return ""
        return _unwrap_answer_raw(answer_raw[-1])
    if isinstance(answer_raw, dict):
        for key in _FINAL_ANSWER_DICT_KEYS:
            if key in answer_raw:
                return _unwrap_answer_raw(answer_raw[key])
        lower_map = {
            str(k).lower().replace("_", " "): v for k, v in answer_raw.items()
        }
        for key in ("final answer", "answer"):
            if key in lower_map:
                return _unwrap_answer_raw(lower_map[key])
        if len(answer_raw) == 1:
            return _unwrap_answer_raw(next(iter(answer_raw.values())))
        return ""
    return str(answer_raw).strip()


def extract_brace_final_answer_payload(answer_raw) -> str:
    """Extract inner value from {{final answer: ...}}; fallback to raw string."""
    text = _unwrap_answer_raw(answer_raw)
    if not text:
        return ""
    payload = _extract_brace_balanced_final_answer(text)
    if payload is not None:
        return payload
    return text


def normalize_symbolic_answer(answer_raw, data: str):
    """Normalize answer from {{final answer: ...}} or plain text for comparison."""
    text = extract_brace_final_answer_payload(answer_raw)
    if not text:
        return ""
    if data in ["gsm8k"]:
        try:
            val = float(text.replace(",", ""))
            rounded = np.round(val, 1)
            if rounded == int(rounded):
                return int(rounded)
            return rounded
        except (TypeError, ValueError):
            return ""
    if data == "math":
        from data.math import normalize_math_label

        return normalize_math_label(text)
    if is_mcq_data(data):
        text = text.strip("() ")
        if not text:
            return ""
        return f"({text[0].upper()})"
    return text


def evaluate_answer(final_answer, gold, data: str) -> dict:
    """Score a normalized final answer against gold."""
    if data in ["gsm8k"]:
        gold_norm = np.round(gold, 1)
        is_correct = final_answer != "" and final_answer == gold_norm
    elif data == "math":
        from data.math import math_answers_equal

        gold_norm = gold
        is_correct = final_answer != "" and math_answers_equal(final_answer, gold_norm)
    elif is_mcq_data(data):
        is_correct = final_answer == gold
        gold_norm = gold
    else:
        raise NotImplementedError(f"Unsupported dataset: {data}")

    return {
        "final_answer": final_answer,
        "gold": gold_norm,
        "is_correct": is_correct,
    }


def answer_changed_from_symbolic(symbolic_norm, final_norm) -> bool:
    """True when pipeline final answer differs from symbolic (a1) baseline."""
    if symbolic_norm in ("", None) or final_norm in ("", None):
        return False
    return symbolic_norm != final_norm


def evaluate_phase1_sample(symbolic_response: str, gold, data: str) -> dict:
    """Score phase1 using symbolic agent JSON `answer` field."""
    parsed = parse_agent_json(symbolic_response)
    answer_raw = parsed.get("answer") if parsed else None
    final_answer = normalize_symbolic_answer(answer_raw, data)

    scored = evaluate_answer(final_answer, gold, data)
    return {
        "parsed_symbolic": parsed,
        "final_answer": scored["final_answer"],
        "gold": scored["gold"],
        "is_correct": scored["is_correct"],
    }


def extract_final_answer_text(response: str, data: str = "gsm8k") -> str:
    """
    从 {{final answer: ...}} 解析短字符串（通常仅为数字或选项）。
    解析失败返回空字符串。
    """
    normalized = normalize_symbolic_answer(response, data)
    if normalized == "":
        return ""
    return str(normalized)


def evaluate_debate_responses(responses: dict, gold, data: str):
    """
    Majority vote over agent responses using dataset-aware answer parsing.

    Unlike evaluate_arithmetics (gsm8k-only float regex), this uses
    normalize_symbolic_answer + evaluate_answer so MATH LaTeX / tuples work.
    """
    final_answers = []
    for response in responses.values():
        norm = normalize_symbolic_answer(response, data)
        final_answers.append("" if norm == "" else norm)

    valid = [x for x in final_answers if x != ""]
    if not valid:
        debate_answer = ""
        is_correct = False
    else:
        counter = collections.Counter(valid)
        max_count = max(counter.values())
        most_common = [k for k, v in counter.items() if v == max_count]
        debate_answer = random.choice(most_common)
        is_correct = evaluate_answer(debate_answer, gold, data)["is_correct"]

    return final_answers, debate_answer, is_correct


def evaluate_arithmetics(responses, answer):
    # Returns True if corret, False if incorrect
    final_answers = []
    for _, response in responses.items():

        try:
            pred = re.findall(r"\{(.*?)\}", response)[-1]
            pred = float(pred.replace("final answer:", "").strip())
            final_answers.append(np.round(pred, 1))
        except :
            final_answers.append("")


    if len(set(final_answers)) == 1 and list(set(final_answers))[0] == "":
        final_answers = [""] * len(final_answers)
        debate_answer = ""
    else :
        counter = collections.Counter([x for x in final_answers if x != ""])
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly

    return final_answers, debate_answer, debate_answer == np.round(answer, 1)


def evaluate_mcq(responses, answer):
    # Returns True if corret, False if incorrect
    final_answers = []
    for _, response in responses.items():

        try:
            pred = re.findall(r"\{(.*?)\}", response)[-1]
            pred = pred.replace("final answer:", "").strip()
            if len(pred) == 0 :
                final_answers.append("")
            elif len(pred) < 3 :
                pred = pred[0]
                final_answers.append(f"({pred})")
            else :
                pred = pred[1]
                final_answers.append(f"({pred})")
        except :
            final_answers.append("")
    
    if len(set(final_answers)) == 1 and list(set(final_answers))[0] == "":
        final_answers = [""] * len(final_answers)
        debate_answer = ""
    else :
        counter = collections.Counter([x for x in final_answers if x != ""])
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    return final_answers, debate_answer, debate_answer == answer

def evaluate_gen(responses, answer):
    final_answers = []
    debate_answer = None
    best_score = 0
    best_scores = (0, 0, 0)
    for _, input_str in responses.items():
        summary = input_str.split("# Summary #")[-1]
        final_answers.append(summary)

        scores = ROUGE.score(answer, summary)
        rouge1 = scores['rouge1'].fmeasure
        rouge2 = scores['rouge2'].fmeasure
        rougeL = scores['rougeL'].fmeasure

        if rougeL > best_score :
            debate_answer = summary 
            best_scores = (rouge1, rouge2, rougeL)
        
    return final_answers, debate_answer, best_scores

def base_evaluate_arithmetics(responses, answer):
    final_answers = []
    for _, sentence in responses.items():
        parts = sentence.split(" ")

        for part in parts[::-1]:
            try:
                ans = float(part)
                final_answers.append(ans)
                break
            except:
                continue

    counter = collections.Counter([x for x in final_answers if x != ""])
    try:
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    except :
        debate_answer = "" 

    return final_answers, debate_answer, debate_answer == np.round(answer, 1)

def base_evaluate_mcq(responses, answer):

    final_answers = []
    for _, input_str in responses.items():

        pattern = r'\((\w)\)'
        matches = re.findall(pattern, input_str)

        solution = None
        for match_str in matches[::-1]:
            solution = match_str.upper()
            if solution:
                final_answers.append(f"({solution})")
                break

    counter = collections.Counter([x for x in final_answers if x != ""])
    try :
        max_count = max(counter.values())
        most_common = [key for key, value in counter.items() if value == max_count]
        debate_answer = random.choice(most_common) # if there is a tie, will choose randomly
    except :
        debate_answer = ""
    return final_answers, debate_answer, debate_answer == answer



