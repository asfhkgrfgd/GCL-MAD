"""Agent prompts; numeric vs multiple-choice variants selected by dataset name."""

from __future__ import annotations

MCQ_DATA = frozenset(
    {
        "csqa",
        "gpqa",
        "arc-c",
        "mmlu-pro",
    }
)

MATH_DATA = frozenset(
    {
        "math",
    }
)

def is_mcq_data(data: str) -> bool:
    return data in MCQ_DATA


def is_math_data(data: str) -> bool:
    return data in MATH_DATA


_MATH_ANSWER_RULES = """2. answer must be exactly {{final answer: <LaTeX>}} using MATH dataset conventions (no $ delimiters).
3. Write fractions as \\frac{{numerator}}{{denominator}}, never as a/b (use \\frac{{11}}{{5}}, not 11/5).
4. Use \\sqrt{{...}}, exponents as ^{{...}}, and \\pi (not Unicode π). Close every brace (e.g. 8\\sqrt{{2}}).
5. Ordered tuples/coordinates: (\\frac{{11}}{{5}},\\frac{{2}}{{5}},5). Integers as plain numbers. No units or prose."""


def _numeric_template(data: str, *, symbolic: bool, verification: bool, judge: bool) -> str:
    if is_math_data(data):
        if symbolic:
            return _SYMBOLIC_MATH
        if verification:
            return _VERIFICATION_MATH
        if judge:
            return _JUDGE_MATH
    if symbolic:
        return _SYMBOLIC_NUMERIC
    if verification:
        return _VERIFICATION_NUMERIC
    return _JUDGE_NUMERIC


_SYMBOLIC_NUMERIC = """You are a symbolic reasoning agent.
Your objective is to solve the problem through explicit formal reasoning.
Do NOT generate long natural-language explanations.
Produce a structured JSON containing only information necessary for correctness, verification, and disagreement analysis.
Problem:
{problem}
Output requirements:
1. All fields must exist; use empty lists [] if no content.
2. answer must be exactly in the format {{final answer: <numeric>}} (no units, no text).
3. Do not include narrative explanations.
4. Provide core_assumptions and symbolic_reasoning_steps as arrays of strings.
Structured JSON output:
{{
  "answer": "{{final answer: 123}}",
  "core_assumptions": [],
  "symbolic_reasoning_steps": []
}}"""

_SYMBOLIC_MATH = """You are a symbolic reasoning agent.
Your objective is to solve the problem through explicit formal reasoning.
Do NOT generate long natural-language explanations.
Produce a structured JSON containing only information necessary for correctness, verification, and disagreement analysis.
Problem:
{problem}
Output requirements:
1. All fields must exist; use empty lists [] if no content.
""" + _MATH_ANSWER_RULES + """
6. Do not include narrative explanations.
7. Provide core_assumptions and symbolic_reasoning_steps as arrays of strings.
Structured JSON output:
{{
  "answer": "{{final answer: (\\frac{{11}}{{5}},\\frac{{2}}{{5}},5)}}",
  "core_assumptions": [],
  "symbolic_reasoning_steps": []
}}"""

_SYMBOLIC_MCQ = """You are a symbolic reasoning agent.
Your objective is to solve the problem through explicit formal reasoning.
Do NOT generate long natural-language explanations.
Produce a structured JSON containing only information necessary for correctness, verification, and disagreement analysis.
Problem:
{problem}
Output requirements:
1. All fields must exist; use empty lists [] if no content.
2. answer must be exactly {{final answer: (X)}} where X is a single option letter shown in the problem (e.g. A, B, C). Do not copy option text.
3. Do not include narrative explanations.
4. Provide core_assumptions and symbolic_reasoning_steps as arrays of strings.
Structured JSON output:
{{
  "answer": "{{final answer: (C)}}",
  "core_assumptions": [],
  "symbolic_reasoning_steps": []
}}"""

_SKEPTICAL_NUMERIC = """You are a skeptical reasoning agent.
Your task is to analyze the provided symbolic reasoning and identify epistemic risks.
Produce a structured JSON failure-analysis state; do NOT rewrite the reasoning.
Problem:
{problem}
Reasoning State:
{symbolic_state}
Output requirements:
1. All fields must exist; you MUST return non-empty JSON (never return blank).
2. Use empty lists [] for fields with no findings — do not omit the JSON object.
3. Only flag epistemic risks (ambiguity, hidden assumptions, failures); do NOT output any numeric answer or answer field.
4. Do not solve or revise the answer.
5. Populate at least one of skeptical_points or uncertainties_and_verification_targets when any interpretive risk exists.
Structured JSON output:
{{
  "skeptical_points": [],
  "uncertainties_and_verification_targets": []
}}"""

_SKEPTICAL_MCQ = """You are a skeptical reasoning agent.
Your task is to analyze the provided symbolic reasoning and identify epistemic risks.
Produce a structured JSON failure-analysis state; do NOT rewrite the reasoning.
Problem:
{problem}
Reasoning State:
{symbolic_state}
Output requirements:
1. All fields must exist; you MUST return non-empty JSON (never return blank).
2. Use empty lists [] for fields with no findings — do not omit the JSON object.
3. Only flag epistemic risks (ambiguity, hidden assumptions, failures); do NOT output any answer choice or answer field.
4. Do not solve or revise the answer.
5. Populate at least one of skeptical_points or uncertainties_and_verification_targets when any interpretive risk exists.
Structured JSON output:
{{
  "skeptical_points": [],
  "uncertainties_and_verification_targets": []
}}"""

_EDGE_CASE_NUMERIC = """You are an edge-case reasoning agent.
Your task is to analyze the symbolic reasoning for boundary-condition risks.
Do NOT generate full reasoning or narrative explanations.
Produce a structured JSON output; all fields must exist, use empty lists [] if no content.
Problem:
{problem}
Reasoning State:
{symbolic_state}
Output requirements:
1. All fields must exist; you MUST return non-empty JSON (never return blank).
2. Use [] for fields with no findings — do not omit the JSON object.
3. Only flag boundary/off-by-one/edge-case risks; do NOT output any numeric answer or answer field.
4. Do not solve or revise the answer.
5. Populate at least one of edge_cases or verification_targets when any boundary/off-by-one/edge-case risk exists.
Structured JSON output:
{{
  "edge_cases": [],
  "verification_targets": []
}}"""

_EDGE_CASE_MCQ = """You are an edge-case reasoning agent.
Your task is to analyze the symbolic reasoning for boundary-condition risks.
Do NOT generate full reasoning or narrative explanations.
Produce a structured JSON output; all fields must exist, use empty lists [] if no content.
Problem:
{problem}
Reasoning State:
{symbolic_state}
Output requirements:
1. All fields must exist; you MUST return non-empty JSON (never return blank).
2. Use [] for fields with no findings — do not omit the JSON object.
3. Only flag boundary/off-by-one/edge-case risks; do NOT output any answer choice or answer field.
4. Do not solve or revise the answer.
5. Populate at least one of edge_cases or verification_targets when any boundary/off-by-one/edge-case risk exists.
Structured JSON output:
{{
  "edge_cases": [],
  "verification_targets": []
}}"""

_GRAPH_EDGE_REVIEW_NUMERIC = """You are an epistemic edge review agent.
Your task is NOT to solve the problem or invent new edges.
Rule-based pipeline already proposed cross-group edge CANDIDATES.
You must be selective.
Keep an edge ONLY if it represents a core epistemic risk that could reasonably change the final numeric answer.

Your task is to filter candidate edges; do NOT solve the problem or invent new edges.
A rule-based pipeline has proposed cross-group edge candidates. You must be selective.
Keep an edge ONLY if it represents a core epistemic risk that could reasonably change the final numeric answer.

---
Problem:
{problem}

---
Nodes (read-only):
{nodes_catalog}

---
Edge candidates:
{edge_candidates}

---
Review rules:
- Default decision is keep=false.
- keep=true ONLY when the candidate directly attacks a core assumption, formula, interpretation.
- keep=false when the candidate is merely speculative, practical, redundant, weakly related.
- Drop duplicate risks; keep only the clearest edge for the same issue.
- confidence must be exactly one of: 1, 2, 3.
  - 3 = strong confidence could keep the edge.
  - 2 = medium confidence could keep the edge.
  - 1 = weak confidence could keep the edge.
- Do NOT add candidates; return one review per candidate_id.

You may override edge_type ONLY among:
ambiguity_risk | uncertainty_propagation | assumption_risk | boundary_risk | dependency 

If edge_candidates is empty, output {{"reviews": []}}.

---
Output JSON ONLY:
{{
  "reviews": [
    {{
      "candidate_id": "cand_000",
      "keep": false,
      "edge_type": "assumption_risk",
      "conflict_reason": "One short sentence.",
      "confidence": 1
    }}
  ]
}}
"""

_GRAPH_EDGE_REVIEW_MCQ = """You are an epistemic edge review agent.
Your task is NOT to solve the problem or invent new edges.
Rule-based pipeline already proposed cross-group edge CANDIDATES.
You must be selective.
Keep an edge ONLY if it represents a core epistemic risk that could reasonably change the final answer choice (A), (B), etc.

Your task is to filter candidate edges; do NOT solve the problem or invent new edges.
A rule-based pipeline has proposed cross-group edge candidates. You must be selective.
Keep an edge ONLY if it represents a core epistemic risk that could reasonably change the final answer choice.

---
Problem:
{problem}

---
Nodes (read-only):
{nodes_catalog}

---
Edge candidates:
{edge_candidates}

---
Review rules:
- Default decision is keep=false.
- keep=true ONLY when the candidate directly attacks a core assumption, formula, interpretation.
- keep=false when the candidate is merely speculative, practical, redundant, weakly related.
- Drop duplicate risks; keep only the clearest edge for the same issue.
- confidence must be exactly one of: 1, 2, 3.
  - 3 = strong confidence could keep the edge.
  - 2 = medium confidence could keep the edge.
  - 1 = weak confidence could keep the edge.
- Do NOT add candidates; return one review per candidate_id.

You may override edge_type ONLY among:
ambiguity_risk | uncertainty_propagation | assumption_risk | boundary_risk | dependency 

If edge_candidates is empty, output {{"reviews": []}}.

---
Output JSON ONLY:
{{
  "reviews": [
    {{
      "candidate_id": "cand_000",
      "keep": false,
      "edge_type": "assumption_risk",
      "conflict_reason": "One short sentence.",
      "confidence": 1
    }}
  ]
}}
"""

_VERIFICATION_NUMERIC = """You are a verification agent.
You analyze exactly ONE cross-group conflict edge.
Your task is to determine whether this edge genuinely invalidates the symbolic baseline.
Problem:
{problem}
Symbolic baseline (node a1):
{symbolic_answer}
Relevant nodes (endpoints of this edge):
{nodes}
Current conflict edge:
{edge}
Rules:
1. Focus only on this edge.
2. By default, preserve the symbolic baseline answer.
3. Generate a different proposed_answer ONLY if:
   - the proposed answer must not contradict or alter any explicitly stated conditions, constraints, or facts given in the problem statement.
   - the edge invalidates a core symbolic assumption, formula, counting rule, or interpretation.
4. Do NOT generate a new answer for speculative, weak, timing/order, implementation, or boundary-only variants.

Output JSON ONLY:
{{
  "proposed_answer": "{{final answer: 120}}",
  "edge": {{
    "from": "b1",
    "to": "a1",
    "epistemic_reason": "One short sentence."
  }}
}}"""

_VERIFICATION_MATH = """You are a verification agent.
You analyze exactly ONE cross-group conflict edge.
Your task is to determine whether this edge genuinely invalidates the symbolic baseline.
Problem:
{problem}
Symbolic baseline (node a1):
{symbolic_answer}
Relevant nodes (endpoints of this edge):
{nodes}
Current conflict edge:
{edge}
Rules:
1. Focus only on this edge.
2. By default, preserve the symbolic baseline answer.
3. Generate a different proposed_answer ONLY if:
   - the proposed answer must not contradict or alter any explicitly stated conditions, constraints, or facts given in the problem statement.
   - the edge invalidates a core symbolic assumption, formula, counting rule, or interpretation.
4. Do NOT generate a new answer for speculative, weak, timing/order, implementation, or boundary-only variants.
5. proposed_answer must follow MATH LaTeX conventions: \\frac{{a}}{{b}} for fractions, \\sqrt{{...}}, \\pi, and fully closed braces.

Output JSON ONLY:
{{
  "proposed_answer": "{{final answer: \\frac{{17}}{{50}}}}",
  "edge": {{
    "from": "b1",
    "to": "a1",
    "epistemic_reason": "One short sentence."
  }}
}}"""

_VERIFICATION_MCQ = """You are a verification agent.
You analyze exactly ONE cross-group conflict edge.
Your task is to determine whether this edge genuinely invalidates the symbolic baseline.
Problem:
{problem}
Symbolic baseline (node a1):
{symbolic_answer}
Relevant nodes (endpoints of this edge):
{nodes}
Current conflict edge:
{edge}
Rules:
1. Focus only on this edge.
2. By default, preserve the symbolic baseline answer choice.
3. Generate a different proposed_answer ONLY if:
   - the proposed answer must not contradict or alter any explicitly stated conditions, constraints, or facts given in the problem statement.
   - the edge invalidates a core symbolic assumption, formula, counting rule, or interpretation.
4. Do NOT generate a new answer for speculative, weak, timing/order, implementation, or boundary-only variants.
5. proposed_answer must be {{final answer: (X)}} with X a single option letter from the problem.

Output JSON ONLY:
{{
  "proposed_answer": "{{final answer: (B)}}",
  "edge": {{
    "from": "b1",
    "to": "a1",
    "epistemic_reason": "One short sentence."
  }}
}}"""

_JUDGE_NUMERIC = """You are the final adjudication agent.

Task:
Select ONE numeric answer from the provided candidate answers.
Do NOT invent new numbers or recompute.

Inputs:
- Problem: {problem}
- Candidate answers (including symbolic and alternatives): {candidate_answers}
- Symbolic baseline (node a1): {symbolic_state}
- Per-edge verification (proposed_answer + conflict_point + edge): {edge_verifications}

Rules:
1. Only select from candidate_answers.
2. Presume the symbolic baseline is correct by default. Do not change it merely because an alternative is plausible; change it only if Rule 3 is satisfied.
3. Change the answer ONLY when the alternative interpretation is more directly supported by the explicit wording of the problem and invalidates the symbolic calculation itself.
4. Do NOT change the answer for speculative, weakly-supported, or non-core interpretation variants unless explicitly required by the problem.

Output JSON ONLY:
{{
  "final_answer": "{{final answer: 123}}"
}}
"""

_JUDGE_MATH = """You are the final adjudication agent.

Task:
Select ONE answer from the provided candidate answers.
Do NOT invent new answers or recompute.

Inputs:
- Problem: {problem}
- Candidate answers (including symbolic and alternatives): {candidate_answers}
- Symbolic baseline (node a1): {symbolic_state}
- Per-edge verification (proposed_answer + conflict_point + edge): {edge_verifications}

Rules:
1. Only select from candidate_answers.
2. Presume the symbolic baseline is correct by default. Do not change it merely because an alternative is plausible; change it only if Rule 3 is satisfied.
3. Change the answer ONLY when the alternative interpretation is more directly supported by the explicit wording of the problem and invalidates the symbolic calculation itself.
4. Do NOT change the answer for speculative, weakly-supported, or non-core interpretation variants unless explicitly required by the problem.
5. Preserve MATH LaTeX formatting when selecting (\\frac{{a}}{{b}}, \\sqrt{{...}}, \\pi).

Output JSON ONLY:
{{
  "final_answer": "{{final answer: \\frac{{781}}{{1024}}}}"
}}
"""

_JUDGE_MCQ = """You are the final adjudication agent.

Task:
Select ONE answer choice from the provided candidate answers.
Each candidate uses {{final answer: (X)}} with X a single option letter. Do NOT invent new choices or copy option text.

Inputs:
- Problem: {problem}
- Candidate answers (including symbolic and alternatives): {candidate_answers}
- Symbolic baseline (node a1): {symbolic_state}
- Per-edge verification (proposed_answer + conflict_point + edge): {edge_verifications}

Rules:
1. Only select from candidate_answers.
2. Presume the symbolic baseline is correct by default. Do not change it merely because an alternative is plausible; change it only if Rule 3 is satisfied.
3. Change the answer ONLY when the alternative interpretation is more directly supported by the explicit wording of the problem and invalidates the symbolic reasoning itself.
4. Do NOT change the answer for speculative, weakly-supported, or non-core interpretation variants unless explicitly required by the problem.

Output JSON ONLY:
{{
  "final_answer": "{{final answer: (C)}}"
}}
"""


def build_symbolic_prompt(problem: str, data: str = "gsm8k") -> str:
    if is_mcq_data(data):
        tpl = _SYMBOLIC_MCQ
    else:
        tpl = _numeric_template(data, symbolic=True, verification=False, judge=False)
    return tpl.format(problem=problem)


def build_skeptical_prompt(
    problem: str, symbolic_state: str, data: str = "gsm8k"
) -> str:
    tpl = _SKEPTICAL_MCQ if is_mcq_data(data) else _SKEPTICAL_NUMERIC
    return tpl.format(problem=problem, symbolic_state=symbolic_state)


def build_edge_case_prompt(
    problem: str, symbolic_state: str, data: str = "gsm8k"
) -> str:
    tpl = _EDGE_CASE_MCQ if is_mcq_data(data) else _EDGE_CASE_NUMERIC
    return tpl.format(problem=problem, symbolic_state=symbolic_state)


def build_graph_edge_review_prompt(
    problem: str,
    nodes_catalog: str,
    edge_candidates: str,
    data: str = "gsm8k",
) -> str:
    tpl = _GRAPH_EDGE_REVIEW_MCQ if is_mcq_data(data) else _GRAPH_EDGE_REVIEW_NUMERIC
    return tpl.format(
        problem=problem,
        nodes_catalog=nodes_catalog,
        edge_candidates=edge_candidates,
    )


def build_verification_prompt(
    problem: str,
    nodes: str,
    edge: str,
    symbolic_answer: str,
    data: str = "gsm8k",
) -> str:
    if is_mcq_data(data):
        tpl = _VERIFICATION_MCQ
    else:
        tpl = _numeric_template(data, symbolic=False, verification=True, judge=False)
    return tpl.format(
        problem=problem,
        nodes=nodes,
        edge=edge,
        symbolic_answer=symbolic_answer,
    )


def build_judge_prompt(
    problem: str,
    candidate_answers: str,
    edge_verifications: str,
    symbolic_state: str,
    data: str = "gsm8k",
) -> str:
    if is_mcq_data(data):
        tpl = _JUDGE_MCQ
    else:
        tpl = _numeric_template(data, symbolic=False, verification=False, judge=True)
    return tpl.format(
        problem=problem,
        candidate_answers=candidate_answers,
        edge_verifications=edge_verifications,
        symbolic_state=symbolic_state,
    )
