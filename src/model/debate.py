import json
import os
import time
from typing import Optional

import numpy as np
from tqdm import tqdm

from data.data_utils import load_data
from evaluator import (
    answer_changed_from_symbolic,
    evaluate_answer,
    evaluate_phase1_sample,
    normalize_symbolic_answer,
    parse_agent_json,
)
from model.utils.model_utils import get_agents, engine
from model.utils.graph_utils import (
    answer_from_judge_selection,
    build_derived_candidates,
    coerce_final_to_candidate,
    filter_edge_verifications_diff_from_symbolic,
    format_executable_candidates_json,
    format_judge_candidates_answers,
    format_judge_edge_verifications_json,
    format_graph_edges_list,
    format_graph_nodes_json,
    format_nodes_catalog,
    graph_requires_verification,
    nodes_for_edge_focus,
    normalize_edge_verification_entry,
)
from model.utils.graph_pipeline import (
    MIN_EDGE_CONFIDENCE_FOR_VERIFICATION,
    apply_edge_reviews,
    filter_edges_by_min_confidence,
    filter_and_merge_graph,
    format_edge_candidates_json,
    generate_edge_candidates,
    parse_edge_review_response,
    validate_nodes_catalog,
)
from model.utils.run_names import run_jsonl_stem, run_log_stem
from model.utils.prompts import (
    build_edge_case_prompt,
    build_graph_edge_review_prompt,
    build_judge_prompt,
    build_skeptical_prompt,
    build_symbolic_prompt,
    build_verification_prompt,
)

PHASE1_AGENT_IDS = ("symbolic_agent", "skeptical_agent", "edge_case_agent")
GRAPH_AGENT_ID = "graph_construction_agent"
VERIFICATION_AGENT_ID = "verification_agent"
JUDGE_AGENT_ID = "judge_agent"

_EMPTY_SKEPTICAL_JSON = (
    '{"skeptical_points":[],"uncertainties_and_verification_targets":[]}'
)
_EMPTY_EDGE_CASE_JSON = '{"edge_cases":[],"verification_targets":[]}'


def _symbolic_only_decision(symbolic_answer) -> dict:
    """Final answer from symbolic baseline; no phase3 verification or judge."""
    return {
        "decision_source": "symbolic",
        "final_answer": symbolic_answer,
        "verification_edges": None,
        "verification_agent_raw": None,
        "judge": None,
        "judge_agent_raw": None,
        "executable_candidates": None,
        "verification": None,
    }


_complete_log_fp = None


def complete_log_path(out_dir: str, log_stem: str) -> str:
    """Path for full pipeline log: out/{dataset}__{api_model}__{model}.log"""
    return os.path.join(out_dir, f"{log_stem}.log")


def open_complete_log(
    out_dir: str,
    log_stem: str,
    *,
    append: bool = False,
    header_lines: Optional[list] = None,
) -> str:
    """Open complete log file; returns absolute path."""
    global _complete_log_fp
    close_complete_log()
    os.makedirs(out_dir, exist_ok=True)
    path = complete_log_path(out_dir, log_stem)
    mode = "a" if append and os.path.isfile(path) else "w"
    _complete_log_fp = open(path, mode, encoding="utf-8")
    if header_lines:
        for line in header_lines:
            _complete_log_fp.write(line.rstrip("\n") + "\n")
        _complete_log_fp.flush()
    return os.path.abspath(path)


def close_complete_log() -> None:
    global _complete_log_fp
    if _complete_log_fp is not None:
        _complete_log_fp.close()
        _complete_log_fp = None


def convert_numpy(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(f"Type {type(obj)} not serializable")


def _debate_print(msg: str = "") -> None:
    """Print to console (tqdm-safe) and append to complete log if open."""
    tqdm.write(msg)
    if _complete_log_fp is not None:
        _complete_log_fp.write(msg + "\n")
        _complete_log_fp.flush()


def _print_section(title: str) -> None:
    sep = "=" * 60
    _debate_print(f"\n{sep}\n{title}\n{sep}")


def _brief_summary(label: str, obj) -> str:
    """One-line log summary without dumping JSON bodies."""
    if obj is None:
        return f"{label}: (none)"
    if isinstance(obj, str):
        return f"{label}: (text, len={len(obj)})" if obj.strip() else f"{label}: (empty)"

    if isinstance(obj, dict):
        if "ok" in obj and "node_count" in obj:
            w = len(obj.get("warnings") or [])
            e = len(obj.get("errors") or [])
            return f"{label}: ok={obj['ok']}, node_count={obj['node_count']}, warnings={w}, errors={e}"
        if "reviews" in obj:
            reviews = obj.get("reviews") or []
            kept = sum(1 for r in reviews if isinstance(r, dict) and r.get("keep"))
            return f"{label}: reviews={len(reviews)}, keep={kept}"
        if "selected_candidate_id" in obj:
            return (
                f"{label}: id={obj.get('selected_candidate_id')}, "
                f"answer={str(obj.get('final_answer', ''))[:48]}"
            )
        if "proposed_answer" in obj:
            return (
                f"{label}: edge={obj.get('edge_index')} "
                f"answer={str(obj.get('proposed_answer', ''))[:40]}"
            )
        return f"{label}: dict({len(obj)} keys)"

    if isinstance(obj, list):
        if not obj:
            return f"{label}: []"
        first = obj[0] if isinstance(obj[0], dict) else None
        if first and "candidate_id" in first:
            ids = [c.get("candidate_id") for c in obj if isinstance(c, dict)]
            return f"{label}: n={len(obj)}, ids={ids}"
        if first and "from" in first and "to" in first:
            parts = [
                f"{e.get('from')}->{e.get('to')}:{e.get('edge_type', '?')}"
                for e in obj[:6]
                if isinstance(e, dict)
            ]
            tail = f" +{len(obj) - 6} more" if len(obj) > 6 else ""
            return f"{label}: n={len(obj)}, {parts}{tail}"
        if first and "proposed_answer" in first:
            parts = []
            for e in obj[:5]:
                if not isinstance(e, dict):
                    continue
                parts.append(
                    f"{e.get('edge_index')}:{str(e.get('proposed_answer', ''))[:24]}"
                )
            tail = f" +{len(obj) - 5} more" if len(obj) > 5 else ""
            return f"{label}: n={len(obj)}, [{', '.join(parts)}{tail}]"
        return f"{label}: list n={len(obj)}"

    return f"{label}: {type(obj).__name__}"


def _print_json(label: str, obj, *, indent: int = 2) -> None:
    _debate_print(_brief_summary(label, obj))


def _print_json_full(label: str, obj, *, indent: int = 2) -> None:
    """Log full JSON body (used sparingly for high-signal artifacts)."""
    _debate_print(f"\n--- {label} ---")
    _debate_print(
        json.dumps(obj, ensure_ascii=False, indent=indent, default=convert_numpy)
    )


def _print_agent_io(agent_name: str, user_prompt: str, response: str) -> None:
    sep = "=" * 60
    _debate_print(f"\n{sep}\n[{agent_name}] INPUT\n{sep}\n{user_prompt}\n")
    _debate_print(f"{sep}\n[{agent_name}] OUTPUT\n{sep}\n{response}\n")


def _call_agent(
    api_agent,
    user_prompt: str,
    agent_name: str,
    *,
    empty_retries: int = 2,
    empty_fallback: Optional[str] = None,
    log_io: bool = True,
    log_call_header: bool = True,
) -> str:
    if log_io and log_call_header:
        _print_section(f"Calling {agent_name}")
    messages = [{"role": "user", "content": user_prompt}]
    response = ""
    for attempt in range(empty_retries + 1):
        response = engine(messages, api_agent, 1)[0]
        if response and response.strip():
            if log_io:
                _print_agent_io(agent_name, user_prompt, response)
            return response
        _debate_print(
            f"[{agent_name}] empty API response "
            f"(attempt {attempt + 1}/{empty_retries + 1})"
        )
    if empty_fallback is not None:
        _debate_print(
            f"[{agent_name}] using empty JSON scaffold (API returned no text)"
        )
        if log_io:
            _print_agent_io(agent_name, user_prompt, empty_fallback)
        return empty_fallback
    if log_io:
        _print_agent_io(agent_name, user_prompt, response or "")
    return response


def run_phase1(problem: str, api_agent, data: str = "gsm8k") -> dict:
    """
    Phase 1 pipeline (sequential):
      1. symbolic agent  -> structured epistemic state
      2. skeptical agent -> failure-analysis state (reads symbolic output)
      3. edge-case agent -> boundary-risk state (reads symbolic output)
    """
    _print_section("[phase1]")

    symbolic_state = _call_agent(
        api_agent,
        build_symbolic_prompt(problem, data=data),
        PHASE1_AGENT_IDS[0],
    )
    skeptical_state = _call_agent(
        api_agent,
        build_skeptical_prompt(problem, symbolic_state, data=data),
        PHASE1_AGENT_IDS[1],
        empty_fallback=_EMPTY_SKEPTICAL_JSON,
    )
    edge_state = _call_agent(
        api_agent,
        build_edge_case_prompt(problem, symbolic_state, data=data),
        PHASE1_AGENT_IDS[2],
        empty_fallback=_EMPTY_EDGE_CASE_JSON,
    )

    return {
        PHASE1_AGENT_IDS[0]: symbolic_state,
        PHASE1_AGENT_IDS[1]: skeptical_state,
        PHASE1_AGENT_IDS[2]: edge_state,
    }


def run_graph_construction(
    problem: str, phase1: dict, api_agent, data: str = "gsm8k"
) -> dict:
    """
    Phase 2: modular graph build.
      1. validate nodes (deterministic)
      2. rule-based edge candidates
      3. LLM review / annotate candidates (skipped if no candidates)
      4. keep only edges with confidence == 3 (before verification)
      5. filter and merge graph (deterministic)
    """
    symbolic_state = phase1[PHASE1_AGENT_IDS[0]]
    skeptical_state = phase1[PHASE1_AGENT_IDS[1]]
    edge_case_state = phase1[PHASE1_AGENT_IDS[2]]

    _print_section("[phase2]")

    nodes, validation = validate_nodes_catalog(
        symbolic_state, skeptical_state, edge_case_state
    )
    _debate_print(f"\n--- nodes (n={len(nodes)}) ---")
    _debate_print(format_nodes_catalog(nodes))

    candidates = generate_edge_candidates(
        nodes,
        symbolic_state,
        skeptical_state,
        edge_case_state,
        data=data,
    )
    _print_json_full(f"edge_candidates (n={len(candidates)})", candidates)

    raw_response = None
    review = None
    if candidates:
        prompt = build_graph_edge_review_prompt(
            problem,
            format_nodes_catalog(nodes),
            format_edge_candidates_json(candidates),
            data=data,
        )
        raw_response = _call_agent(api_agent, prompt, GRAPH_AGENT_ID)
        review = parse_edge_review_response(raw_response)

    edges = apply_edge_reviews(candidates, review)
    _print_json_full(f"edge_review_kept (n={len(edges)})", edges)
    n_reviewed = len(edges)
    edges = filter_edges_by_min_confidence(edges)
    if n_reviewed != len(edges):
        _debate_print(
            f"[phase2] dropped {n_reviewed - len(edges)} edge(s) with "
            f"confidence != {MIN_EDGE_CONFIDENCE_FOR_VERIFICATION}"
        )

    graph = filter_and_merge_graph(nodes, edges)
    _print_json_full(f"final_edges (n={len(graph['edges'])})", graph["edges"])
    if not graph["edges"]:
        _debate_print(
            "[phase2] final_edges=0 -> symbolic answer (skip phase3)"
        )

    if not validation.get("ok"):
        _debate_print(f"[phase2] validation errors: {validation['errors']}")

    return {
        "disagreement_graph": graph,
        "graph_agent_raw": raw_response,
        "graph_validation": validation,
        "edge_candidates": candidates,
        "edge_review": review,
    }


def resolve_final_answer(problem: str, graph: dict, phase1: dict, api_agent, data: str) -> dict:
    """
    No cross-group edges: use symbolic agent answer (a1).
    Cross-group edges present:
      1. verification_agent — one API call per edge → new answer + conflict_point + edge
      2. judge_agent — select final answer from derived_candidates
    """
    edges = graph.get("edges") or []
    phase1 = phase1 or {}
    symbolic_raw = phase1.get(PHASE1_AGENT_IDS[0], "")
    symbolic_parsed = parse_agent_json(symbolic_raw)
    symbolic_answer = normalize_symbolic_answer(
        symbolic_parsed.get("answer") if symbolic_parsed else None, data
    )

    if not edges:
        return _symbolic_only_decision(symbolic_answer)

    _print_section("[phase3]")

    if not graph_requires_verification(edges):
        _debate_print("[phase3] skip — no cross-group edges")
        return _symbolic_only_decision(symbolic_answer)

    symbolic_answer_for_prompt = (
        symbolic_parsed.get("answer")
        if symbolic_parsed and symbolic_parsed.get("answer")
        else f"{{final answer: {symbolic_answer}}}"
    )
    nodes = graph["nodes"]
    edges_list = format_graph_edges_list(edges)

    edge_verifications = []
    verify_raw_list = []
    for edge in edges_list:
        eidx = edge.get("edge_index")
        focus = nodes_for_edge_focus(nodes, edge["from"], edge["to"])
        prompt = build_verification_prompt(
            problem,
            format_graph_nodes_json(focus),
            json.dumps(edge, ensure_ascii=False, indent=2),
            symbolic_answer_for_prompt,
            data=data,
        )
        raw = _call_agent(
            api_agent,
            prompt,
            f"{VERIFICATION_AGENT_ID} (edge {eidx})",
        )
        verify_raw_list.append(raw)
        parsed = parse_agent_json(raw) or {}
        entry = normalize_edge_verification_entry(parsed, edge)
        edge_verifications.append(entry)

    verify_parsed = {"edge_verifications": edge_verifications}
    _print_json_full(
        f"edge_verifications (n={len(edge_verifications)})", edge_verifications
    )

    candidates = build_derived_candidates(symbolic_raw, verify_parsed, data)
    if not candidates and symbolic_parsed and symbolic_parsed.get("answer"):
        candidates = build_derived_candidates(symbolic_raw, None, data)

    judge_verifications = filter_edge_verifications_diff_from_symbolic(
        edge_verifications, symbolic_answer, data
    )

    if not judge_verifications:
        _debate_print("[phase3] judge skipped — no verification answer differs from symbolic")
        decision = _symbolic_only_decision(symbolic_answer)
        decision["executable_candidates"] = candidates
        decision["verification_edges"] = verify_parsed
        decision["verification_agent_raw"] = verify_raw_list
        return decision

    judge_prompt = build_judge_prompt(
        problem,
        format_judge_candidates_answers(candidates),
        format_judge_edge_verifications_json(judge_verifications),
        symbolic_raw,
        data=data,
    )
    judge_raw = _call_agent(
        api_agent, judge_prompt, JUDGE_AGENT_ID, log_io=True, log_call_header=False
    )
    judge_parsed = parse_agent_json(judge_raw) or {}
    judge_parsed.pop("answer_changed", None)

    answer_raw = judge_parsed.get("final_answer")
    if not answer_raw:
        answer_raw = answer_from_judge_selection(judge_parsed, candidates, data)
    final_answer = normalize_symbolic_answer(answer_raw, data)
    if final_answer == "" or final_answer is None:
        final_answer = symbolic_answer
    final_answer = coerce_final_to_candidate(
        final_answer, symbolic_answer, candidates
    )
    return {
        "decision_source": "judge",
        "final_answer": final_answer,
        "executable_candidates": candidates,
        "verification_edges": verify_parsed,
        "verification_agent_raw": verify_raw_list,
        "judge": judge_parsed,
        "judge_agent_raw": judge_raw,
        "verification": judge_parsed,
    }


def _log_basename(args) -> str:
    return run_log_stem(args.data, getattr(args, "api_model", None))


def optional_data_idx(args, num_samples: int) -> Optional[int]:
    """Validate --data_idx; return None when running the full dataset."""
    data_idx = getattr(args, "data_idx", None)
    if data_idx is None:
        return None
    if data_idx < 0 or data_idx >= num_samples:
        raise ValueError(
            f"--data_idx {data_idx} out of range [0, {num_samples - 1}] "
            f"(data_size={num_samples})"
        )
    return data_idx


def history_path_for_run(out_dir: str, run_stem: str, data_idx: Optional[int]) -> str:
    if data_idx is not None:
        return os.path.join(out_dir, f"{run_stem}__idx{data_idx}.jsonl")
    return os.path.join(out_dir, f"{run_stem}.jsonl")


def _history_basename(args) -> str:
    return run_jsonl_stem(args.data, getattr(args, "api_model", None))


def run_meta_path(out_dir: str, run_stem: str) -> str:
    return os.path.join(out_dir, f"{run_stem}.run_meta.json")


def _default_run_meta() -> dict:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "elapsed_s": 0.0,
        "resume_index": None,
    }


def load_run_meta(meta_path: str) -> dict:
    defaults = _default_run_meta()
    if not os.path.isfile(meta_path):
        return defaults.copy()
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return defaults.copy()
        ri = data.get("resume_index")
        resume_index = int(ri) if ri is not None else None
        meta = {
            "input_tokens": int(data.get("input_tokens", 0) or 0),
            "output_tokens": int(data.get("output_tokens", 0) or 0),
            "elapsed_s": float(data.get("elapsed_s", 0.0) or 0.0),
            "resume_index": resume_index,
        }
        if isinstance(data.get("run_summary"), dict):
            meta["run_summary"] = data["run_summary"]
        return meta
    except Exception:
        return defaults.copy()


def save_run_meta(meta_path: str, meta: dict) -> None:
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def init_run_meta(meta_path: str, start_idx: int) -> None:
    """Fresh run (no resume): reset cumulative tokens/time."""
    if start_idx == 0:
        save_run_meta(meta_path, _default_run_meta())


def write_jsonl_history(history_path: str, sample_responses: list) -> None:
    with open(history_path, "w", encoding="utf-8") as f:
        for row in sample_responses:
            f.write(
                json.dumps(row, default=convert_numpy, ensure_ascii=False) + "\n"
            )


def resolve_resume_start_idx(
    meta_path: str, sample_responses: list, history_path: str
) -> int:
    """
    Resume from failed sample index (not len(jsonl)).
    If jsonl has extra rows after a crash, truncate back to resume_index.
    """
    n = len(sample_responses)
    meta = load_run_meta(meta_path)
    ri = meta.get("resume_index")
    if ri is None:
        return n
    ri = max(0, int(ri))
    if n > ri:
        del sample_responses[ri:]
        write_jsonl_history(history_path, sample_responses)
        _debate_print(
            f"[resume] truncated jsonl {n} -> {ri} row(s); retry sample index {ri}"
        )
    return ri


def mark_sample_failed(meta_path: str, idx: int) -> None:
    meta = load_run_meta(meta_path)
    meta["resume_index"] = int(idx)
    save_run_meta(meta_path, meta)


def clear_resume_index(meta_path: str) -> None:
    meta = load_run_meta(meta_path)
    if meta.get("resume_index") is not None:
        meta["resume_index"] = None
        save_run_meta(meta_path, meta)


def finalize_global_run_stats(
    sample_responses: list,
    api_agent,
    *,
    meta_path: str,
    run_start: Optional[float],
    log_tokens: bool,
    log_time: bool,
    expected_samples: Optional[int] = None,
) -> Optional[dict]:
    """Global stats over all jsonl rows; accumulate tokens/time into run_meta."""
    n = len(sample_responses)
    if n == 0:
        return None

    correct = sum(1 for r in sample_responses if r.get("debate_answer_iscorr"))
    acc = correct / n
    meta = load_run_meta(meta_path)

    if log_tokens:
        meta["input_tokens"] += int(api_agent.usage.get("input_tokens", 0))
        meta["output_tokens"] += int(api_agent.usage.get("output_tokens", 0))
    if log_time and run_start is not None:
        meta["elapsed_s"] += time.perf_counter() - run_start

    stats = {
        "accuracy": acc,
        "correct": correct,
        "num_samples": n,
        "elapsed_s": meta["elapsed_s"] if log_time else None,
        "total_input_tokens": meta["input_tokens"] if log_tokens else None,
        "total_output_tokens": meta["output_tokens"] if log_tokens else None,
    }
    if log_tokens:
        stats["avg_input_tokens"] = meta["input_tokens"] / n
        stats["avg_output_tokens"] = meta["output_tokens"] / n

    if expected_samples is not None:
        run_summary = {
            "accuracy": acc,
            "correct": correct,
            "num_samples": n,
            "expected_samples": expected_samples,
            "complete": n == expected_samples,
        }
        if log_tokens:
            run_summary["avg_input_tokens"] = stats["avg_input_tokens"]
            run_summary["avg_output_tokens"] = stats["avg_output_tokens"]
            run_summary["total_input_tokens"] = meta["input_tokens"]
            run_summary["total_output_tokens"] = meta["output_tokens"]
        if log_time:
            run_summary["elapsed_s"] = meta["elapsed_s"]
        meta["run_summary"] = run_summary

    save_run_meta(meta_path, meta)
    return stats


def log_global_run_summary(stats: dict, *, log_tokens: bool, log_time: bool) -> None:
    _print_section("Run summary (global)")
    _debate_print(
        f"Final accuracy: {stats['accuracy']:.4f} "
        f"({stats['correct']}/{stats['num_samples']})"
    )
    if log_tokens and stats.get("avg_input_tokens") is not None:
        _debate_print(
            f"Avg tokens/sample: input={stats['avg_input_tokens']:.2f}, "
            f"output={stats['avg_output_tokens']:.2f} "
            f"(total in={stats['total_input_tokens']}, out={stats['total_output_tokens']})"
        )
    if log_time and stats.get("elapsed_s") is not None:
        _debate_print(f"Elapsed (cumulative): {stats['elapsed_s']:.2f}s")


def _append_run_log(
    logs_path: str,
    timestamp: str,
    run_id: str,
    accuracy: float,
    num_samples: int,
    *,
    model: str = "debate",
    log_tokens: bool = False,
    log_time: bool = False,
    avg_input_tokens: float = None,
    avg_output_tokens: float = None,
    elapsed_s: float = None,
) -> None:
    cols = ["timestamp", "run_id", "model", "accuracy", "num_samples"]
    values = [timestamp, run_id, model, f"{accuracy:.4f}", str(num_samples)]
    if log_tokens:
        cols.extend(["avg_input_tokens", "avg_output_tokens"])
        values.extend(
            [
                f"{avg_input_tokens:.2f}" if avg_input_tokens is not None else "",
                f"{avg_output_tokens:.2f}" if avg_output_tokens is not None else "",
            ]
        )
    if log_time:
        cols.append("elapsed_s")
        values.append(f"{elapsed_s:.2f}" if elapsed_s is not None else "")

    header = "\t".join(cols) + "\n"
    row = "\t".join(values) + "\n"
    write_header = True
    if os.path.exists(logs_path) and os.path.getsize(logs_path) > 0:
        with open(logs_path, "r", encoding="utf-8") as f:
            first_line = f.readline().strip()
        write_header = first_line != header.strip()
    with open(logs_path, "a", encoding="utf-8") as f:
        if write_header:
            f.write(header)
        f.write(row)


def maybe_append_run_log(
    args,
    run_stem: str,
    sample_responses: list,
    expected_samples: int,
    stats: dict,
    *,
    model: str,
    log_tokens: bool,
    log_time: bool,
) -> None:
    """Append logs.tsv only when all expected samples finished (no mid-run error)."""
    if not stats or len(sample_responses) != expected_samples:
        return
    logs_path = os.path.join(args.out_dir, "logs.tsv")
    _append_run_log(
        logs_path,
        args.timestamp,
        run_stem,
        stats["accuracy"],
        stats["num_samples"],
        model=model,
        log_tokens=log_tokens,
        log_time=log_time,
        avg_input_tokens=stats.get("avg_input_tokens"),
        avg_output_tokens=stats.get("avg_output_tokens"),
        elapsed_s=stats.get("elapsed_s"),
    )


def run_debate(args):
    log_tokens = bool(getattr(args, "log_tokens", False))
    log_time = bool(getattr(args, "log_time", False))
    run_start = time.perf_counter() if log_time else None

    api_agent = get_agents(args)
    if log_tokens:
        api_agent.reset_usage()
    test_X, test_Y = load_data(args, split="test")
    data_idx = optional_data_idx(args, len(test_X))
    expected_samples = len(test_X)

    os.makedirs(args.out_dir, exist_ok=True)
    run_stem = _history_basename(args)
    history_path = history_path_for_run(args.out_dir, run_stem, data_idx)

    sample_responses = []
    start_idx = 0
    meta_path = run_meta_path(args.out_dir, run_stem)
    resume_err = None

    if data_idx is None and os.path.exists(history_path):
        try:
            with open(history_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        sample_responses.append(json.loads(line))
        except Exception as e:
            sample_responses = []
            resume_err = str(e)

    if data_idx is None:
        start_idx = resolve_resume_start_idx(
            meta_path, sample_responses, history_path
        )
    else:
        start_idx = data_idx
    init_run_meta(meta_path, start_idx if data_idx is None else 0)

    log_header = [
        "=== run complete log ===",
        f"run_stem={run_stem}",
        f"data={args.data}",
        f"jsonl={os.path.abspath(history_path)}",
        f"started={time.strftime('%Y-%m-%d %H:%M:%S')}",
    ]
    if data_idx is not None:
        log_header.append(f"data_idx={data_idx}")
    if start_idx > 0 and data_idx is None:
        log_header.append(f"resume_start_idx={start_idx}")
        if resume_err:
            log_header.append(f"resume_load_error={resume_err}")

    complete_path = open_complete_log(
        args.out_dir,
        _log_basename(args),
        append=start_idx > 0 and data_idx is None,
        header_lines=log_header,
    )
    _debate_print(f"[debate] jsonl: {history_path}")
    _debate_print(f"[debate] log: {complete_path}")
    if data_idx is not None:
        _debate_print(f"[debate] Single-sample mode: data_idx={data_idx}")
    elif start_idx > 0:
        _debate_print(f"[debate] Resuming from sample index {start_idx}")

    try:
        for idx, (x, y) in enumerate(tqdm(zip(test_X, test_Y), total=len(test_X))):
            if data_idx is not None:
                if idx != data_idx:
                    continue
            elif idx < start_idx:
                continue

            try:
                _print_section(f"Sample [{idx}]")
                _debate_print(f"Question:\n{x}\n")
                _debate_print(f"Gold: {y}")

                phase1_responses = run_phase1(x, api_agent, data=args.data)
                phase1_eval = evaluate_phase1_sample(
                    phase1_responses[PHASE1_AGENT_IDS[0]], y, args.data
                )

                graph_result = run_graph_construction(
                    x, phase1_responses, api_agent, data=args.data
                )
                graph = graph_result["disagreement_graph"]
                if not graph.get("edges"):
                    decision = _symbolic_only_decision(phase1_eval["final_answer"])
                else:
                    decision = resolve_final_answer(
                        x,
                        graph,
                        phase1_responses,
                        api_agent,
                        args.data,
                    )
                scored = evaluate_answer(decision["final_answer"], y, args.data)
                answer_changed = answer_changed_from_symbolic(
                    phase1_eval["final_answer"], scored["final_answer"]
                )

                record = {
                    "phase1": phase1_responses,
                    "disagreement_graph": graph_result["disagreement_graph"],
                    "graph_agent_raw": graph_result["graph_agent_raw"],
                    "graph_validation": graph_result.get("graph_validation"),
                    "edge_candidates": graph_result.get("edge_candidates"),
                    "edge_review": graph_result.get("edge_review"),
                    "decision_source": decision["decision_source"],
                    "executable_candidates": decision.get("executable_candidates"),
                    "verification_edges": decision.get("verification_edges"),
                    "verification_agent_raw": decision.get(
                        "verification_agent_raw"
                    ),
                    "judge": decision.get("judge"),
                    "judge_agent_raw": decision.get("judge_agent_raw"),
                    "verification": decision.get("verification"),
                    "parsed_symbolic": phase1_eval["parsed_symbolic"],
                    "symbolic_answer": phase1_eval["final_answer"],
                    "answer_changed": answer_changed,
                    "final_answer": scored["final_answer"],
                    "debate_answer": scored["final_answer"],
                    "debate_answer_iscorr": scored["is_correct"],
                    "answer": scored["gold"],
                }

                _print_section("Sample summary")
                _debate_print(
                    f"decision_source={decision['decision_source']} "
                    f"symbolic={phase1_eval['final_answer']} "
                    f"final_answer={scored['final_answer']} "
                    f"answer_changed={answer_changed} "
                    f"gold={scored['gold']} correct={scored['is_correct']}"
                )
                sym_ok = phase1_eval.get("is_correct")
                _debate_print(f"symbolic-only correct={sym_ok}")

                sample_responses.append(record)
                write_jsonl_history(history_path, sample_responses)
                if data_idx is None:
                    clear_resume_index(meta_path)
                _debate_print(
                    f"[debate] saved {len(sample_responses)} sample(s) -> {history_path}"
                )

                if data_idx is not None:
                    break

            except Exception as e:
                _debate_print(
                    f"\nError at sample {idx}, will retry this index next run: {e}\n"
                )
                mark_sample_failed(meta_path, idx)
                break

        if data_idx is None:
            clear_resume_index(meta_path)
        stats = finalize_global_run_stats(
            sample_responses,
            api_agent,
            meta_path=meta_path,
            run_start=run_start,
            log_tokens=log_tokens,
            log_time=log_time,
            expected_samples=expected_samples,
        )
        if stats:
            log_global_run_summary(stats, log_tokens=log_tokens, log_time=log_time)
            if data_idx is None:
                maybe_append_run_log(
                    args,
                    run_stem,
                    sample_responses,
                    expected_samples,
                    stats,
                    model="debate",
                    log_tokens=log_tokens,
                    log_time=log_time,
                )
    finally:
        close_complete_log()
