"""
Modular epistemic graph construction pipeline.

1. validate_nodes_catalog   — deterministic node validation / normalization
2. generate_edge_candidates — rule-based cross-group edge candidates
3. apply_edge_reviews       — merge LLM review labels onto candidates
4. filter_and_merge_graph   — dedup, cross-group filter, per-node degree cap
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from evaluator import normalize_symbolic_answer, parse_agent_json

from model.utils.graph_utils import (
    EDGE_TYPES,
    _append_edge,
    _is_a_to_bc_edge,
    _node_group,
    _normalize_edge,
    _risk_node_id,
    _symbolic_anchor_priority,
    extract_epistemic_nodes,
    format_nodes_catalog,
    parse_graph_agent_response,
)

_REQUIRED_NODE_KEYS = frozenset({"id", "field", "type", "content", "source"})
_VALID_SOURCES = frozenset({"symbolic", "skeptical", "edge-case"})
_NODE_ID_RE = re.compile(r"^[abc]\d+(_\d+)?$", re.IGNORECASE)

_EDGE_PRIORITY = {
    "direct_conflict": 0,
    "ambiguity_risk": 1,
    "dependency": 2,
    "assumption_risk": 3,
    "boundary_risk": 4,
    "uncertainty_propagation": 5,
}

_WORD_RE = re.compile(r"[a-z0-9]+", re.IGNORECASE)
_OVERLAP_THRESHOLD = 0.25


def _parse_node_content(node: Dict) -> Any:
    try:
        return json.loads(node.get("content", "{}"))
    except json.JSONDecodeError:
        return {}


def _flatten_strings(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            out.extend(_flatten_strings(item))
        return out
    if isinstance(value, dict):
        parts = []
        for key in ("changed_assumption", "interpretation", "boundary_condition", "reason"):
            if value.get(key):
                parts.append(str(value[key]))
        for key in ("affected_reasoning_steps",):
            parts.extend(_flatten_strings(value.get(key)))
        for v in value.values():
            if isinstance(v, (str, list)):
                parts.extend(_flatten_strings(v))
        return parts
    return [str(value)] if value else []


def _word_overlap(a: str, b: str) -> float:
    wa = set(_WORD_RE.findall(a.lower()))
    wb = set(_WORD_RE.findall(b.lower()))
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / min(len(wa), len(wb))


def _best_pair_overlap(left: List[str], right: List[str]) -> Tuple[float, str, str]:
    best = 0.0
    best_l, best_r = "", ""
    for la in left:
        for rb in right:
            score = _word_overlap(la, rb)
            if score > best:
                best, best_l, best_r = score, la, rb
    return best, best_l, best_r


def _node_by_id(nodes: List[Dict]) -> Dict[str, Dict]:
    return {n["id"]: n for n in nodes}


def _answer_from_node(node: Optional[Dict], answer_key: str, data: str) -> Any:
    if not node:
        return ""
    payload = _parse_node_content(node)
    if not isinstance(payload, dict):
        return ""
    raw = payload.get(answer_key) or payload.get("answer")
    if raw is None:
        for value in payload.values():
            if isinstance(value, dict) and value.get(answer_key):
                raw = value[answer_key]
                break
    return normalize_symbolic_answer(raw, data)


def _template_reason(edge_type: str, src_id: str, dst_id: str, detail: str) -> str:
    return f"[{edge_type}] {src_id} → {dst_id}: {detail}"


# --- Module 1: node validation ---


def validate_nodes_catalog(
    symbolic_state: str,
    skeptical_state: str,
    edge_case_state: str,
    nodes: Optional[List[Dict]] = None,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """
    Validate and normalize the node catalog (no LLM).
    Re-extracts nodes when `nodes` is omitted.
    """
    report: Dict[str, Any] = {
        "ok": True,
        "errors": [],
        "warnings": [],
        "node_count": 0,
    }

    if nodes is None:
        nodes = extract_epistemic_nodes(
            symbolic_state, skeptical_state, edge_case_state
        )

    standardized: List[Dict] = []
    seen_ids: Set[str] = set()

    for idx, raw in enumerate(nodes):
        if not isinstance(raw, dict):
            report["errors"].append(f"node[{idx}]: not a dict")
            report["ok"] = False
            continue

        missing = _REQUIRED_NODE_KEYS - set(raw.keys())
        if missing:
            report["errors"].append(
                f"node[{idx}] id={raw.get('id')}: missing keys {sorted(missing)}"
            )
            report["ok"] = False
            continue

        node_id = str(raw["id"]).strip()
        if not _NODE_ID_RE.match(node_id):
            report["errors"].append(f"node[{idx}]: invalid id '{node_id}'")
            report["ok"] = False
            continue

        if node_id in seen_ids:
            report["warnings"].append(f"duplicate id '{node_id}' skipped")
            continue
        seen_ids.add(node_id)

        source = str(raw["source"]).strip()
        if source not in _VALID_SOURCES:
            report["warnings"].append(
                f"node {node_id}: unexpected source '{source}'"
            )

        group = _node_group(node_id)
        expected_prefix = {"symbolic": "a", "skeptical": "b", "edge-case": "c"}.get(
            source
        )
        if group and expected_prefix and group != expected_prefix:
            report["warnings"].append(
                f"node {node_id}: id prefix '{group}' vs source '{source}'"
            )

        try:
            json.loads(raw["content"])
        except json.JSONDecodeError:
            report["errors"].append(f"node {node_id}: content is not valid JSON")
            report["ok"] = False
            continue

        standardized.append(
            {
                "id": node_id,
                "field": str(raw["field"]),
                "type": str(raw["type"]),
                "content": raw["content"],
                "source": source,
            }
        )

    report["node_count"] = len(standardized)
    if not standardized:
        report["warnings"].append("empty node catalog")

    return standardized, report


# --- Module 2: rule-based edge candidates ---


def _add_candidate(
    out: List[Dict],
    seen: Set[Tuple],
    *,
    candidate_id: str,
    src: str,
    dst: str,
    edge_type: str,
    conflict_reason: str,
    rule: str,
) -> None:
    if edge_type not in EDGE_TYPES:
        return
    if not _is_a_to_bc_edge(src, dst):
        return
    key = (src, dst, edge_type, rule)
    if key in seen:
        return
    seen.add(key)
    out.append(
        {
            "candidate_id": candidate_id,
            "from": src,
            "to": dst,
            "edge_type": edge_type,
            "conflict_reason": conflict_reason,
            "rule": rule,
        }
    )


# Fixed a→b/c candidate topology (12 edges); LLM review filters afterward.
_FIXED_CANDIDATE_EDGES: Tuple[Tuple[str, str, str, str], ...] = (
    ("a1", "b1", "ambiguity_risk", "fixed_a1_b1"),
    ("a1", "b2", "uncertainty_propagation", "fixed_a1_b2"),
    ("a2", "b1", "assumption_risk", "fixed_a2_b1"),
    ("a2", "b2", "assumption_risk", "fixed_a2_b2"),
    ("a3", "b1", "dependency", "fixed_a3_b1"),
    ("a3", "b2", "dependency", "fixed_a3_b2"),
    ("a1", "c1", "boundary_risk", "fixed_a1_c1"),
    ("a2", "c1", "boundary_risk", "fixed_a2_c1"),
    ("a3", "c1", "boundary_risk", "fixed_a3_c1"),
    ("a1", "c2", "uncertainty_propagation", "fixed_a1_c2"),
    ("a2", "c2", "assumption_risk", "fixed_a2_c2"),
    ("a3", "c2", "dependency", "fixed_a3_c2"),
)


def generate_edge_candidates(
    nodes: List[Dict],
    symbolic_state: str,
    skeptical_state: str,
    edge_case_state: str,
    data: str = "gsm8k",
) -> List[Dict]:
    """Emit fixed cross-group candidate edges when both endpoints exist."""
    valid_ids = {n["id"] for n in nodes if isinstance(n, dict) and n.get("id")}
    candidates: List[Dict] = []
    seen: Set[Tuple] = set()

    for idx, (src, dst, edge_type, rule) in enumerate(_FIXED_CANDIDATE_EDGES):
        if src not in valid_ids or dst not in valid_ids:
            continue
        detail = f"fixed cross-group link {src} → {dst}"
        _add_candidate(
            candidates,
            seen,
            candidate_id=f"cand_{idx:03d}",
            src=src,
            dst=dst,
            edge_type=edge_type,
            conflict_reason=_template_reason(edge_type, src, dst, detail),
            rule=rule,
        )

    return candidates


def format_edge_candidates_json(candidates: List[Dict]) -> str:
    if not candidates:
        return "[]"
    return json.dumps(candidates, ensure_ascii=False, indent=2)


# --- Module 3: apply LLM reviews ---


def parse_edge_review_response(response: str) -> Optional[Dict]:
    return parse_graph_agent_response(response)


def apply_edge_reviews(
    candidates: List[Dict],
    review: Optional[Dict],
) -> List[Dict]:
    """
    Merge LLM reviews onto rule candidates.
    confidence is set only from graph_construction_agent review (not from rules).
    """
    if not candidates or not review:
        return []

    reviews_raw = review.get("reviews") or review.get("edge_reviews") or []
    by_id: Dict[str, Dict] = {}
    for item in reviews_raw:
        if isinstance(item, dict) and item.get("candidate_id"):
            by_id[str(item["candidate_id"])] = item

    edges: List[Dict] = []
    for cand in candidates:
        cid = cand["candidate_id"]
        rev = by_id.get(cid)
        if rev is None:
            continue

        if rev.get("keep") is False:
            continue

        edge_type = cand["edge_type"]
        if rev.get("edge_type") in EDGE_TYPES:
            edge_type = rev["edge_type"]

        reason = cand["conflict_reason"]
        reason = (
            rev.get("conflict_reason")
            or rev.get("epistemic_reason")
            or reason
        ).strip()

        if "confidence" not in rev:
            continue
        confidence = _parse_edge_confidence(rev["confidence"])
        if confidence is None:
            continue

        if not reason:
            continue

        edge = {
            "from": cand["from"],
            "to": cand["to"],
            "edge_type": edge_type,
            "conflict_reason": reason,
            "confidence": confidence,
            "provenance": "rule+llm",
            "rule": cand.get("rule"),
            "candidate_id": cid,
        }
        edges.append(edge)

    return edges


def _parse_edge_confidence(raw: Any) -> Optional[int]:
    """Parse LLM confidence on the 1–3 scale; return None if invalid."""
    try:
        conf = int(raw)
    except (TypeError, ValueError):
        return None
    if conf not in (1, 2, 3):
        return None
    return conf


REQUIRED_EDGE_CONFIDENCE = 3
MIN_EDGE_CONFIDENCE_FOR_VERIFICATION = REQUIRED_EDGE_CONFIDENCE


def filter_edges_by_min_confidence(
    edges: List[Dict],
    required_confidence: int = REQUIRED_EDGE_CONFIDENCE,
) -> List[Dict]:
    """Keep only edges whose confidence equals required_confidence (default 3)."""
    kept: List[Dict] = []
    for edge in edges or []:
        conf = _parse_edge_confidence(edge.get("confidence"))
        if conf == required_confidence:
            kept.append(edge)
    return kept


# --- Module 4: filter and merge ---


def _edge_sort_key(edge: Dict) -> Tuple:
    et = edge.get("edge_type", "dependency")
    pri = _EDGE_PRIORITY.get(et, 99)
    conf = edge.get("confidence", 1)
    try:
        conf = int(conf)
    except (TypeError, ValueError):
        conf = 1
    if conf not in (1, 2, 3):
        conf = 1
    return (pri, -conf)


def _collapse_boundary_edges_per_anchor(edges: List[Dict]) -> List[Dict]:
    """At most one boundary_risk edge per symbolic anchor."""
    boundary: List[Dict] = []
    rest: List[Dict] = []
    for edge in edges:
        if edge.get("edge_type") == "boundary_risk":
            boundary.append(edge)
        else:
            rest.append(edge)
    if len(boundary) <= 1:
        return edges

    by_anchor: Dict[str, Dict] = {}
    for edge in boundary:
        anchor = edge["from"]
        prev = by_anchor.get(anchor)
        conf = int(edge.get("confidence", 1))
        if prev is None or conf > int(prev.get("confidence", 1)):
            by_anchor[anchor] = edge
    return rest + list(by_anchor.values())


def _collapse_edges_by_risk_source(edges: List[Dict]) -> List[Dict]:
    """
    One edge per (risk node b*/c*, edge_type): keep highest-priority symbolic anchor.
    Removes duplicate a1/a2 links to the same c* boundary risk.
    """
    buckets: Dict[Tuple[str, str], Dict] = {}
    for edge in edges:
        risk = _risk_node_id(edge["from"], edge["to"])
        if not risk:
            continue
        key = (risk, edge.get("edge_type", "dependency"))
        sym = edge["from"]
        pri = _symbolic_anchor_priority(sym)
        conf = int(edge.get("confidence", 1))
        prev = buckets.get(key)
        if prev is None:
            buckets[key] = {**edge, "_pri": pri, "_conf": conf}
            continue
        if pri < prev["_pri"] or (pri == prev["_pri"] and conf > prev["_conf"]):
            buckets[key] = {**edge, "_pri": pri, "_conf": conf}

    out: List[Dict] = []
    for item in buckets.values():
        cleaned = {k: v for k, v in item.items() if not k.startswith("_")}
        out.append(cleaned)
    return out


def _cap_edges_per_node(edges: List[Dict], max_per_node: int = 3) -> List[Dict]:
    """Greedy retain highest-priority edges under per-node degree cap."""
    if max_per_node <= 0:
        return []

    sorted_edges = sorted(edges, key=_edge_sort_key)
    degree: Dict[str, int] = {}
    kept: List[Dict] = []

    for edge in sorted_edges:
        src, dst = edge["from"], edge["to"]
        if degree.get(src, 0) >= max_per_node or degree.get(dst, 0) >= max_per_node:
            continue
        kept.append(edge)
        degree[src] = degree.get(src, 0) + 1
        degree[dst] = degree.get(dst, 0) + 1

    return kept


def filter_and_merge_graph(
    canonical_nodes: List[Dict],
    raw_edges: List[Dict],
    *,
    max_edges_per_node: int = 3,
) -> Dict:
    """
    Deterministic merge: normalize, cross-group only, dedup, degree cap.
    """
    valid_ids = {n["id"] for n in canonical_nodes}
    normalized: List[Dict] = []
    seen: Set[Tuple] = set()

    for edge in raw_edges or []:
        if not isinstance(edge, dict):
            continue
        payload = dict(edge)
        if "conflict_reason" in payload and "epistemic_reason" not in payload:
            payload["epistemic_reason"] = payload["conflict_reason"]
        _append_edge(normalized, seen, _normalize_edge(payload, valid_ids))

    collapsed = _collapse_edges_by_risk_source(normalized)
    collapsed = _collapse_boundary_edges_per_anchor(collapsed)
    capped = _cap_edges_per_node(collapsed, max_per_node=max_edges_per_node)

    return {
        "nodes": canonical_nodes,
        "edges": capped,
        "directed": True,
    }


def build_graph_from_phase1(
    problem: str,
    symbolic_state: str,
    skeptical_state: str,
    edge_case_state: str,
    data: str = "gsm8k",
) -> Dict[str, Any]:
    """
    Full deterministic graph build (no LLM).
    Useful for tests and debugging rule candidates.
    """
    nodes, validation = validate_nodes_catalog(
        symbolic_state, skeptical_state, edge_case_state
    )
    candidates = generate_edge_candidates(
        nodes, symbolic_state, skeptical_state, edge_case_state, data
    )
    edges = apply_edge_reviews(candidates, None)
    graph = filter_and_merge_graph(nodes, edges)
    return {
        "disagreement_graph": graph,
        "validation": validation,
        "edge_candidates": candidates,
        "catalog": format_nodes_catalog(nodes),
    }
