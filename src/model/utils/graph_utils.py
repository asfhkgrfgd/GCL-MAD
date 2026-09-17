"""Epistemic graph: deterministic nodes + cross-group agent-inferred edges."""

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from evaluator import normalize_symbolic_answer, parse_agent_json

# Symbolic (a1–a3), skeptical (b1–b2), edge-case (c1–c2)
SYMBOLIC_UV_FIELD = "uncertainties_and_verification_targets"
SYMBOLIC_ASSUMPTIONS_FIELD = "core_assumptions"
SYMBOLIC_STEPS_FIELD = "symbolic_reasoning_steps"
SKEPTICAL_POINTS_FIELD = "skeptical_points"
EDGE_CASES_FIELD = "edge_cases"
EDGE_CASE_VERIFICATION_TARGETS_FIELD = "verification_targets"
SYMBOLIC_NODE_SPECS = [
    ("a1", "answer", "answer"),
    ("a2", SYMBOLIC_ASSUMPTIONS_FIELD, "assumption"),
    ("a3", SYMBOLIC_STEPS_FIELD, "step"),
]
SKEPTICAL_NODE_SPECS = [
    ("b1", SKEPTICAL_POINTS_FIELD, "skepticism"),
    ("b2", SYMBOLIC_UV_FIELD, "step"),
]
EDGE_CASE_NODE_SPECS = [
    ("c1", EDGE_CASES_FIELD, "edge_case"),
    ("c2", EDGE_CASE_VERIFICATION_TARGETS_FIELD, "verification_target"),
]

EDGE_TYPES = frozenset(
    {
        "direct_conflict",
        "assumption_risk",
        "ambiguity_risk",
        "boundary_risk",
        "dependency",
        "uncertainty_propagation",
    }
)

_TRIVIAL_UNCERTAINTY_PHRASES = (
    "none relevant",
    "no uncertainties",
    "no uncertainty",
    "none (",
    "none.",
    "none under",
    "none identified",
    "no relevant uncertainty",
)

_UNCERTAINTY_RISK_SIGNALS = (
    "alternative",
    "ambig",
    "interpret",
    "uncertain",
    "could ",
    "might ",
    "may ",
    "otherwise",
    "different answer",
    "different total",
    "different result",
    "boundary",
    "contradict",
    "vs ",
    " versus ",
)


def _node_group(node_id: str) -> Optional[str]:
    if not node_id:
        return None
    prefix = node_id[0].lower()
    if prefix in ("a", "b", "c"):
        return prefix
    return None


def _is_cross_group_edge(src: str, dst: str) -> bool:
    g1, g2 = _node_group(src), _node_group(dst)
    return bool(g1 and g2 and g1 != g2)


# Only symbolic (a) linked to skeptical (b) or edge-case (c); no b-c, no a-a.
_SYMBOLIC_ANCHOR_PRIORITY = {
    "a1": 0,
    "a3": 1,
    "a2": 2,
}


def _is_a_to_bc_edge(src: str, dst: str) -> bool:
    """Directed epistemic edge: symbolic anchor (a*) → risk node (b* or c*)."""
    g1, g2 = _node_group(src), _node_group(dst)
    return g1 == "a" and g2 in ("b", "c")


def _orient_edge_a_to_bc(src: str, dst: str) -> Optional[Tuple[str, str]]:
    """Return (from=a, to=b|c); None if not an a→b/c pair."""
    if _is_a_to_bc_edge(src, dst):
        return src, dst
    if _is_a_to_bc_edge(dst, src):
        return dst, src
    return None


def _risk_node_id(src: str, dst: str) -> Optional[str]:
    """Risk endpoint (b*/c*) of a directed a→b/c edge."""
    if _is_a_to_bc_edge(src, dst):
        return dst
    return None


def _symbolic_anchor_priority(node_id: str) -> int:
    return _SYMBOLIC_ANCHOR_PRIORITY.get(node_id, 99)


def field_content(field: str, value: Any) -> str:
    """Node payload: single-field JSON fragment, e.g. {"answer": "120"}."""
    return json.dumps({field: value}, ensure_ascii=False)


def _node(node_id: str, field: str, node_type: str, source: str, value: Any) -> dict:
    return {
        "id": node_id,
        "field": field,
        "type": node_type,
        "content": field_content(field, value),
        "source": source,
    }


def _nodes_from_parsed(
    parsed: Optional[Dict],
    specs: List[Tuple[str, str, str]],
    source: str,
) -> List[Dict]:
    if not parsed:
        return []
    nodes = []
    for node_id, field, node_type in specs:
        if field not in parsed:
            continue
        value = parsed[field]
        if value is None or value == "" or value == []:
            continue
        if field in (SYMBOLIC_UV_FIELD, EDGE_CASE_VERIFICATION_TARGETS_FIELD) and (
            not _symbolic_uv_items_meaningful(value)
        ):
            continue
        nodes.append(_node(node_id, field, node_type, source, value))
    return nodes


def _expand_executable_candidate_nodes(
    parsed: Optional[Dict],
    source: str,
    list_field: str,
    answer_key: str,
    id_prefix: str,
) -> List[Dict]:
    """One graph node per item with an executable answer (b7+, c7+, ...)."""
    if not parsed:
        return []
    items = parsed.get(list_field)
    if not isinstance(items, list):
        return []
    nodes = []
    idx = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        answer_raw = item.get(answer_key)
        if not answer_raw or not str(answer_raw).strip():
            continue
        node_id = f"{id_prefix}_{idx}"
        idx += 1
        nodes.append(
            _node(node_id, list_field, "answer_candidate", source, item)
        )
    return nodes


def extract_executable_candidates(
    symbolic_state: str,
    skeptical_state: str,
    edge_case_state: str,
    data: str,
) -> List[Dict]:
    """Deterministic executable candidates for verification (symbolic a1 only)."""
    candidates: List[Dict] = []

    def _add(
        candidate_id: str,
        source: str,
        node_id: str,
        answer_raw: str,
        extra: Optional[Dict] = None,
    ) -> None:
        norm = normalize_symbolic_answer(answer_raw, data)
        if norm == "" and not str(answer_raw).strip():
            return
        entry = {
            "candidate_id": candidate_id,
            "source": source,
            "node_id": node_id,
            "answer": str(answer_raw).strip(),
            "answer_normalized": norm,
        }
        if extra:
            entry.update(extra)
        candidates.append(entry)

    sym = parse_agent_json(symbolic_state)
    if sym and sym.get("answer"):
        _add("symbolic_a1", "symbolic", "a1", sym["answer"])

    return candidates


def format_executable_candidates_json(candidates: List[Dict]) -> str:
    if not candidates:
        return "[]"
    return json.dumps(candidates, ensure_ascii=False, indent=2)


def format_judge_candidates_answers(candidates: List[Dict]) -> str:
    """Judge prompt: source + answer_normalized only."""
    slim = []
    for c in candidates or []:
        slim.append(
            {
                "source": c.get("source"),
                "answer_normalized": c.get("answer_normalized"),
            }
        )
    if not slim:
        return "[]"
    return json.dumps(slim, ensure_ascii=False, indent=2)


def answer_from_judge_selection(
    judge_parsed: Dict,
    candidates: List[Dict],
    data: str,
) -> Optional[str]:
    """Resolve brace answer from judge selected_source + selected_answer_normalized."""
    if not judge_parsed:
        return None
    norm = judge_parsed.get("selected_answer_normalized")
    if norm is None or norm == "":
        norm = normalize_symbolic_answer(judge_parsed.get("final_answer"), data)
    source = judge_parsed.get("selected_source")
    if source:
        for c in candidates or []:
            if c.get("source") == source and c.get("answer_normalized") == norm:
                return c.get("answer")
    for c in candidates or []:
        if c.get("answer_normalized") == norm:
            return c.get("answer")
    cid = judge_parsed.get("selected_candidate_id")
    if cid:
        return answer_from_candidate_id(cid, candidates)
    return None


def allowed_normalized_answers(candidates: List[Dict]) -> Set:
    allowed = set()
    for c in candidates:
        norm = c.get("answer_normalized")
        if norm != "" and norm is not None:
            allowed.add(norm)
    return allowed


def coerce_final_to_candidate(
    final_answer: Any,
    symbolic_answer: Any,
    candidates: List[Dict],
) -> Any:
    """If final is not among candidates, fall back to symbolic."""
    allowed = allowed_normalized_answers(candidates)
    if not allowed:
        return final_answer if final_answer not in ("", None) else symbolic_answer
    if final_answer in allowed:
        return final_answer
    if symbolic_answer in allowed:
        return symbolic_answer
    return symbolic_answer


def extract_epistemic_nodes(
    symbolic_state: str,
    skeptical_state: str,
    edge_case_state: str,
) -> List[Dict]:
    """Build canonical nodes a1–a3, b1–b2, c1–c2 from structured agent JSON."""
    sym_parsed = parse_agent_json(symbolic_state)
    skep_parsed = parse_agent_json(skeptical_state)
    ec_parsed = parse_agent_json(edge_case_state)

    nodes = []
    nodes.extend(_nodes_from_parsed(sym_parsed, SYMBOLIC_NODE_SPECS, "symbolic"))
    nodes.extend(_nodes_from_parsed(skep_parsed, SKEPTICAL_NODE_SPECS, "skeptical"))
    nodes.extend(_nodes_from_parsed(ec_parsed, EDGE_CASE_NODE_SPECS, "edge-case"))
    return nodes


def format_graph_nodes_json(nodes: List[Dict]) -> str:
    return json.dumps(nodes, ensure_ascii=False, indent=2)


def format_graph_edges_json(edges: List[Dict]) -> str:
    """Edges for downstream agents (adds verdict when missing)."""
    return json.dumps(format_graph_edges_list(edges), ensure_ascii=False, indent=2)


def format_graph_edges_list(edges: List[Dict]) -> List[Dict]:
    """Ordered edge dicts with edge_index for sequential conflict verification."""
    formatted = []
    for idx, e in enumerate(edges or []):
        if not isinstance(e, dict):
            continue
        edge_type = e.get("edge_type", "direct_conflict")
        epistemic_reason = e.get("epistemic_reason") or e.get("conflict_reason", "")
        item = {
            "edge_index": idx,
            "from": e.get("from"),
            "to": e.get("to"),
            "node_a": e.get("from"),
            "node_b": e.get("to"),
            "edge_type": edge_type,
            "epistemic_reason": epistemic_reason,
            "verdict": e.get("verdict", "pending"),
            "confidence": e.get("confidence", 1),
        }
        if edge_type == "direct_conflict":
            item["conflict_reason"] = epistemic_reason
        formatted.append(item)
    return formatted


def nodes_for_edge_focus(
    nodes: List[Dict],
    from_id: str,
    to_id: str,
    *,
    include_a1: bool = True,
) -> List[Dict]:
    """Nodes shown to verification for one edge (endpoints + optional a1)."""
    wanted = {from_id, to_id}
    if include_a1:
        wanted.add("a1")
    return [n for n in nodes if n.get("id") in wanted]


def normalize_edge_verification_entry(
    parsed: Optional[Dict],
    edge: Dict,
) -> Dict:
    """Standardize per-edge verification: proposed_answer + conflict_point + edge."""
    edge_meta = {
        "from": edge.get("from"),
        "to": edge.get("to"),
        "edge_type": edge.get("edge_type"),
        "epistemic_reason": edge.get("epistemic_reason") or edge.get("conflict_reason", ""),
        "confidence": edge.get("confidence", 1),
        "edge_index": edge.get("edge_index"),
    }
    if not parsed:
        return {
            "edge_index": edge.get("edge_index"),
            "proposed_answer": "",
            "conflict_point": "",
            "edge": edge_meta,
        }
    out_edge = parsed.get("edge") if isinstance(parsed.get("edge"), dict) else {}
    return {
        "edge_index": edge.get("edge_index"),
        "proposed_answer": parsed.get("proposed_answer", ""),
        "conflict_point": (
            parsed.get("conflict_point")
            or parsed.get("resolution_note")
            or ""
        ),
        "edge": {
            "from": out_edge.get("from") or edge_meta["from"],
            "to": out_edge.get("to") or edge_meta["to"],
            "edge_type": out_edge.get("edge_type") or edge_meta["edge_type"],
            "epistemic_reason": (
                out_edge.get("epistemic_reason")
                or out_edge.get("conflict_reason")
                or edge_meta["epistemic_reason"]
            ),
            "confidence": out_edge.get("confidence", edge_meta["confidence"]),
            "edge_index": edge_meta["edge_index"],
        },
    }


def build_derived_candidates(
    symbolic_state: str,
    verification_parsed: Optional[Dict],
    data: str,
) -> List[Dict]:
    """
    Merge symbolic a1 with per-edge verification proposals into a candidate pool.
    verification_parsed: edge_verifications list.
    """
    candidates: List[Dict] = []
    seen_norm: Set = set()

    def _add(
        candidate_id: str,
        source: str,
        answer_raw: str,
        extra: Optional[Dict] = None,
    ) -> None:
        norm = normalize_symbolic_answer(answer_raw, data)
        if norm == "" and not str(answer_raw).strip():
            return
        if norm in seen_norm and source != "symbolic":
            return
        seen_norm.add(norm)
        entry = {
            "candidate_id": candidate_id,
            "source": source,
            "answer": str(answer_raw).strip(),
            "answer_normalized": norm,
        }
        if extra:
            entry.update(extra)
        candidates.append(entry)

    sym = parse_agent_json(symbolic_state) or {}
    sym_norm: Optional[Any] = None
    if sym.get("answer"):
        sym_norm = normalize_symbolic_answer(sym["answer"], data)
        _add(
            "symbolic_a1",
            "symbolic",
            sym["answer"],
            {"supported_by_edges": [], "rationale": "symbolic baseline a1"},
        )

    if not verification_parsed:
        return candidates

    per_edge = verification_parsed.get("edge_verifications") or []
    for res in per_edge:
        if not isinstance(res, dict):
            continue
        ans = res.get("proposed_answer")
        if not ans:
            continue
        ans_norm = normalize_symbolic_answer(ans, data)
        if sym_norm is not None and ans_norm != "" and ans_norm == sym_norm:
            continue
        eidx = res.get("edge_index", len(candidates))
        edge_info = res.get("edge") if isinstance(res.get("edge"), dict) else {}
        _add(
            f"verify_edge_{eidx}",
            "verification",
            ans,
            {
                "supported_by_edges": [eidx],
                "edge_index": eidx,
                "conflict_point": res.get("conflict_point", ""),
                "from": edge_info.get("from") or res.get("from"),
                "to": edge_info.get("to") or res.get("to"),
                "edge_type": edge_info.get("edge_type") or res.get("edge_type"),
                "epistemic_reason": edge_info.get("epistemic_reason")
                or res.get("epistemic_reason", ""),
            },
        )

    return candidates


def filter_edge_verifications_diff_from_symbolic(
    edge_verifications: List[Dict],
    symbolic_norm: Any,
    data: str,
) -> List[Dict]:
    """Per-edge verification entries whose proposed_answer != symbolic (for judge prompt)."""
    out: List[Dict] = []
    for res in edge_verifications or []:
        if not isinstance(res, dict):
            continue
        ans = res.get("proposed_answer")
        if not ans:
            continue
        if (
            symbolic_norm is not None
            and symbolic_norm != ""
            and normalize_symbolic_answer(ans, data) == symbolic_norm
        ):
            continue
        out.append(res)
    return out


def format_judge_edge_verifications_json(edge_verifications: List[Dict]) -> str:
    """Judge prompt payload: proposed_answer + conflict_point + edge (no confidence)."""
    stripped: List[Dict] = []
    for res in edge_verifications or []:
        if not isinstance(res, dict):
            continue
        item: Dict[str, Any] = {
            "edge_index": res.get("edge_index"),
            "proposed_answer": res.get("proposed_answer", ""),
            "conflict_point": res.get("conflict_point", ""),
        }
        edge = res.get("edge")
        if isinstance(edge, dict):
            item["edge"] = {
                k: v
                for k, v in edge.items()
                if k != "confidence"
            }
        stripped.append(item)
    return json.dumps(stripped, ensure_ascii=False, indent=2)


def answer_from_candidate_id(
    candidate_id: str,
    candidates: List[Dict],
) -> Optional[str]:
    for c in candidates:
        if c.get("candidate_id") == candidate_id:
            return c.get("answer")
    return None


def format_nodes_catalog(nodes: List[Dict]) -> str:
    lines = []
    for n in nodes:
        lines.append(
            f"- {n['id']} [{n['type']}, {n['source']}, field={n['field']}]: {n['content']}"
        )
    return "\n".join(lines) if lines else "(no nodes extracted)"


def parse_graph_agent_response(response: str) -> Optional[Dict]:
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
        data = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return data


def _symbolic_uv_items_meaningful(value: Any) -> bool:
    """True when merged uncertainties/verification_targets has substantive items."""
    if value is None or value == "" or value == []:
        return False
    items = value if isinstance(value, list) else [value]
    for item in items:
        text = str(item).strip().lower()
        if not text or text in ("none", "n/a"):
            continue
        if any(phrase in text for phrase in _TRIVIAL_UNCERTAINTY_PHRASES):
            continue
        if text.startswith("verify") or text.startswith("confirm") or text.startswith("check"):
            return True
        if any(signal in text for signal in _UNCERTAINTY_RISK_SIGNALS):
            return True
    return False


def graph_requires_verification(edges: List[Dict]) -> bool:
    """True when at least one cross-group edge exists (a↔b, a↔c, b↔c)."""
    for e in edges or []:
        src = e.get("from")
        dst = e.get("to")
        if src and dst and _is_a_to_bc_edge(src, dst):
            return True
    return False


def _normalize_edge(edge: Dict, valid_ids: Set[str]) -> Optional[Dict]:
    src = edge.get("from") or edge.get("source")
    dst = edge.get("to") or edge.get("target")
    if not src or not dst or src == dst:
        return None
    if src not in valid_ids or dst not in valid_ids:
        return None
    oriented = _orient_edge_a_to_bc(src, dst)
    if not oriented:
        return None
    src, dst = oriented
    edge_type = (edge.get("edge_type") or "direct_conflict").strip()
    if edge_type not in EDGE_TYPES:
        edge_type = "direct_conflict"
    epistemic_reason = (
        edge.get("epistemic_reason")
        or edge.get("conflict_reason")
        or edge.get("reason")
        or ""
    ).strip()
    if not epistemic_reason:
        return None
    confidence = edge.get("confidence", 1)
    try:
        confidence = int(confidence)
    except (TypeError, ValueError):
        confidence = 1
    if confidence not in (1, 2, 3):
        confidence = 1
    norm: Dict = {
        "from": src,
        "to": dst,
        "edge_type": edge_type,
        "epistemic_reason": epistemic_reason,
        "confidence": confidence,
    }
    if edge_type == "direct_conflict":
        norm["conflict_reason"] = epistemic_reason
    if edge.get("source"):
        norm["source"] = edge["source"]
    return norm


def _append_edge(edges: List[Dict], seen: Set[Tuple], norm: Optional[Dict]) -> None:
    if not norm:
        return
    key = (norm["from"], norm["to"], norm["edge_type"], norm["epistemic_reason"])
    if key in seen:
        return
    seen.add(key)
    edges.append(norm)


def merge_graph(canonical_nodes: List[Dict], agent_graph: Optional[Dict]) -> Dict:
    """
    Store as JSON adjacency list (portable, jsonl-friendly, easy for downstream agents).

    Schema:
      nodes: list[{id, field, type, content, source}]
      edges: list[{from, to, ...}]  # directed a→b/c only
    """
    valid_ids = {n["id"] for n in canonical_nodes}
    edges: List[Dict] = []
    seen: Set[Tuple] = set()

    raw_edges: List = []
    if agent_graph:
        raw_edges = agent_graph.get("edges") or []
        if not isinstance(raw_edges, list):
            raw_edges = []

    for edge in raw_edges:
        if not isinstance(edge, dict):
            continue
        _append_edge(edges, seen, _normalize_edge(edge, valid_ids))

    return {
        "nodes": canonical_nodes,
        "edges": edges,
        "directed": True,
    }
