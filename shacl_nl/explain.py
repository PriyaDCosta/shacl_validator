"""
SHACL -> natural language: the inverse of `generate.py`.

`run_validation`'s `results_text` is accurate but written for someone who
already knows SHACL vocabulary (sh:minCount, FocusNode, ValueNode, ...). The
people who authored the constraint in the first place -- the actual target
audience of this package -- usually aren't. `explain_validation_result`
asks an LLM to translate a validation report into plain English, closing
the loop back to the domain owner who wrote the original NL constraint.
"""

from __future__ import annotations

from typing import Any

from .llm import LLMProvider

EXPLAIN_SYSTEM_PROMPT = """You are explaining a SHACL validation report to a non-technical reader
(a data steward or business analyst, not a software engineer).

Rules:
- Do not use SHACL/RDF jargon (sh:minCount, FocusNode, ValueNode, NodeShape, datatype IRIs, ...).
  Describe what's wrong in plain terms instead (e.g. "is missing a value for X", "has a negative
  weight, but weight should never be negative").
- Group by the record(s) affected. Refer to records by their identifier as it appears in the report.
- One short sentence or two per distinct issue. No preamble, no restating the whole report verbatim.
- If the report says everything conforms, say so in one sentence and stop.
"""


def explain_validation_result(
    result: dict[str, Any],
    llm: LLMProvider,
    constraint: str | None = None,
) -> str:
    """
    Translate a `run_validation(...)` result dict into a plain-English
    explanation via `llm`.

    Args:
        result: the dict returned by `validate.run_validation` (uses
            `conforms` and `results_text`).
        llm: the model to use for the explanation.
        constraint: optional original NL constraint, included as context so
            the explanation can reference intent ("this violates the rule
            that...") rather than just describing the raw report.

    Returns:
        A plain-English explanation string.
    """
    if result["conforms"]:
        constraint_line = f' ("{constraint}")' if constraint else ""
        prompt = f"The data fully conforms to the shape{constraint_line}. Confirm this in one sentence."
    else:
        constraint_line = f'Original constraint (if known): "{constraint}"\n\n' if constraint else ""
        prompt = (
            f"{constraint_line}"
            f"SHACL validation report ({result['violation_count']} result(s)):\n\n"
            f"{result['results_text']}\n\n"
            f"Explain what's wrong in plain English."
        )

    return llm.complete(system=EXPLAIN_SYSTEM_PROMPT, user=prompt)
