"""
Natural language -> SHACL shape generation, with a closed feedback loop.

The LLM's first attempt is treated as a draft, not an answer, on two axes:

1. Syntactic: every generated shape is parsed with rdflib, and parse errors
   are fed back to the model for a bounded number of retries.
2. Semantic (optional, off by default): a shape that parses cleanly can
   still fail to express the intended constraint (wrong boundary, wrong
   property, wrong cardinality). `semantic_check` asks a judge model --
   optionally grounded in an actual pySHACL dry-run against sample data --
   whether the shape's *effect* matches the constraint's *intent*, and
   `generate_shape` feeds a "no" back into the retry loop the same way it
   does a parse error.

This is what separates a usable tool from a one-shot prompt wrapper.
"""

from __future__ import annotations

import json
import logging
import re

from rdflib import Graph

from .embeddings import EmbeddingProvider
from .examples import format_examples, retrieve_examples
from .llm import LLMProvider
from .validate import run_validation

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are an expert in W3C SHACL (Shapes Constraint Language) and RDF/Turtle syntax.

Given a natural language constraint and a block of ontology context, produce a SHACL shape that
enforces the constraint.

Rules:
- Only use classes and properties that appear in the ONTOLOGY CONTEXT. Never invent predicates.
- Output ONLY valid Turtle syntax, optionally followed by an ASSUMPTIONS comment block (see
  below). No prose, no explanation, no markdown code fences.
- Always include the standard prefixes you use (sh:, rdf:, rdfs:, xsd:, and any ontology prefix
  needed).
- Give the shape a clear, descriptive IRI/local name related to what it constrains.
- Prefer sh:property with sh:path over less common SHACL constructs unless the constraint
  requires otherwise.
- After the shape, on new lines, add a Turtle comment block starting with "# ASSUMPTIONS:"
  listing, one per line each prefixed "#   - ", any non-obvious interpretive choices you made:
  ambiguous wording, boundary conditions (e.g. inclusive vs exclusive), or terms you had to
  approximate against the ontology context. If there are none, write "# ASSUMPTIONS: none".
"""

_CODE_FENCE_RE = re.compile(r"^```(?:turtle|ttl)?\s*|```\s*$", re.MULTILINE)


class ShaclGenerationError(Exception):
    """Raised when generation exhausts its retry budget without a parseable, semantically-matching shape."""


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text).strip()


def _build_prompt(
    constraint: str,
    ontology_context: str,
    num_examples: int = 2,
    embedder: EmbeddingProvider | None = None,
    examples: list[dict] | None = None,
) -> str:
    if examples is None:
        examples = retrieve_examples(constraint, k=num_examples, embedder=embedder)
    examples_text = format_examples(examples)
    return (
        f"{examples_text}\n\n"
        f"Now do the same for this request.\n\n"
        f"Constraint: \"{constraint}\"\n\n"
        f"Ontology context:\n{ontology_context}\n\n"
        f"Output:"
    )


def _build_retry_prompt(previous_prompt: str, previous_output: str, error: Exception) -> str:
    return (
        f"{previous_prompt}\n\n"
        f"Your previous attempt failed to parse as valid Turtle:\n\n"
        f"--- previous output ---\n{previous_output}\n\n"
        f"--- parser error ---\n{error}\n\n"
        f"Fix the syntax and return ONLY corrected Turtle, no explanation."
    )


def _build_semantic_retry_prompt(previous_prompt: str, previous_output: str, reason: str) -> str:
    return (
        f"{previous_prompt}\n\n"
        f"Your previous attempt parsed as valid Turtle, but on review it does not faithfully "
        f"express the stated constraint:\n\n"
        f"--- previous output ---\n{previous_output}\n\n"
        f"--- reviewer feedback ---\n{reason}\n\n"
        f"Revise the shape to correctly express the constraint. Return ONLY corrected Turtle "
        f"(plus the ASSUMPTIONS comment block), no explanation."
    )


def extract_assumptions(ttl: str) -> list[str]:
    """
    Pull the model-emitted "# ASSUMPTIONS:" comment block (if any) out of
    generated Turtle. Assumptions are encoded as Turtle line comments (per
    the SYSTEM_PROMPT instructions) so they survive rdflib parsing untouched
    and can be surfaced to a reviewer separately -- see the "why" in this
    module's docstring.
    """
    assumptions: list[str] = []
    in_block = False
    for raw_line in ttl.splitlines():
        line = raw_line.strip()
        if line.startswith("# ASSUMPTIONS:"):
            in_block = True
            rest = line[len("# ASSUMPTIONS:"):].strip()
            if rest and rest.lower() != "none":
                assumptions.append(rest)
            continue
        if not in_block:
            continue
        if not line.startswith("#"):
            break
        item = line.lstrip("#").strip().lstrip("-").strip()
        if item and item.lower() != "none":
            assumptions.append(item)
    return assumptions


SEMANTIC_JUDGE_SYSTEM_PROMPT = """You are auditing a generated SHACL shape for semantic correctness.

Given a natural-language constraint and the SHACL shape a model produced for it (plus, if
available, a summary of running that shape against sample data), decide whether the shape
actually enforces what the constraint says -- not just whether it parses.

Respond with ONLY a JSON object of the form:
{"matches": true or false, "reason": "<one concise sentence>"}

Common mismatches to watch for: wrong boundary (>= vs >), wrong cardinality, constraining the
wrong property, or constraining a property that doesn't correspond to the constraint's subject.
"""


def _build_judge_prompt(constraint: str, ttl: str, validation_summary: str | None) -> str:
    parts = [f'Constraint: "{constraint}"', f"\nGenerated shape:\n{ttl}"]
    if validation_summary:
        parts.append(f"\nResult of dry-running this shape against sample data:\n{validation_summary}")
    parts.append("\nDoes this shape faithfully enforce the constraint? Respond with the JSON object only.")
    return "\n".join(parts)


def semantic_check(
    constraint: str,
    ttl: str,
    llm: LLMProvider,
    sample_data: str | Graph | None = None,
) -> dict:
    """
    Ask `llm` (typically the same model, or a stronger one used as judge)
    whether `ttl` faithfully implements `constraint` -- the "does it actually
    mean what it says" check that syntax parsing alone can't catch. If
    `sample_data` is given, the shape is dry-run against it first with
    pySHACL and the observed conformance is included as grounding for the
    judgment, rather than relying purely on the judge reading the Turtle.

    Returns {"matches": bool, "reason": str}. Falls back to matches=True
    (i.e. don't block generation on this check) if the judge's response
    can't be parsed as the expected JSON, since a flaky judge shouldn't
    itself cause generation to fail.
    """
    validation_summary = None
    if sample_data is not None:
        try:
            shapes_graph = Graph()
            shapes_graph.parse(data=ttl, format="turtle")
            result = run_validation(shapes=shapes_graph, data=sample_data)
            validation_summary = (
                f"conforms={result['conforms']}, violations={result['violation_count']}\n"
                f"{result['results_text'][:1000]}"
            )
        except Exception as e:
            validation_summary = f"(could not dry-run shape against sample_data: {e})"

    prompt = _build_judge_prompt(constraint, ttl, validation_summary)
    raw = llm.complete(system=SEMANTIC_JUDGE_SYSTEM_PROMPT, user=prompt)

    try:
        data = json.loads(_strip_code_fences(raw))
        return {"matches": bool(data.get("matches", True)), "reason": str(data.get("reason", ""))}
    except Exception:
        return {"matches": True, "reason": "judge response unparsable; skipping semantic check"}


def generate_shape(
    constraint: str,
    ontology_context: str,
    llm: LLMProvider,
    max_retries: int = 3,
    num_examples: int = 2,
    example_embedder: EmbeddingProvider | None = None,
    semantic_check_enabled: bool = False,
    max_semantic_retries: int = 1,
    sample_data: str | Graph | None = None,
    judge: LLMProvider | None = None,
) -> tuple[str, Graph]:
    """
    Generate a SHACL shape from a natural language constraint.

    Args:
        constraint: the rule in plain English.
        ontology_context: text block from `grounding.extract_ontology_context`.
        llm: the generation model.
        max_retries: total attempt budget shared across syntax-error and
            semantic-mismatch retries.
        num_examples: how many few-shot examples to retrieve from
            `examples.EXAMPLE_LIBRARY` per prompt (similarity-ranked
            against `constraint`).
        example_embedder: embedding provider for example retrieval.
            Defaults to the dependency-free HashingEmbeddingProvider.
        semantic_check_enabled: if True, run `semantic_check` after each
            syntactically-valid attempt and retry (up to
            `max_semantic_retries` times) if the judge says the shape
            doesn't match the constraint's intent. Off by default since it
            costs an extra LLM call per attempt.
        max_semantic_retries: cap on how many attempts within `max_retries`
            may be consumed by semantic (not syntax) mismatches.
        sample_data: optional data graph/path to dry-run each candidate
            shape against during the semantic check, so the judge reasons
            about observed pass/fail rather than just reading the Turtle.
        judge: model to use for the semantic check. Defaults to `llm`.

    Returns:
        (turtle_text, parsed_graph) on success. Use `extract_assumptions(turtle_text)`
        to pull out any assumptions the model flagged.

    Raises:
        ShaclGenerationError if no acceptable shape is produced within max_retries attempts.
    """
    judge = judge or llm
    prompt = _build_prompt(constraint, ontology_context, num_examples=num_examples, embedder=example_embedder)
    last_error: Exception | None = None
    last_output = ""
    semantic_attempts = 0

    for _attempt in range(1, max_retries + 1):
        raw = llm.complete(system=SYSTEM_PROMPT, user=prompt)
        ttl = _strip_code_fences(raw)
        last_output = ttl

        try:
            g = Graph()
            g.parse(data=ttl, format="turtle")
        except Exception as e:  # rdflib raises several distinct error types
            last_error = e
            prompt = _build_retry_prompt(prompt, ttl, e)
            continue

        if len(g) == 0:
            last_error = ValueError("Parsed successfully but produced an empty graph.")
            prompt = _build_retry_prompt(prompt, ttl, last_error)
            continue

        if semantic_check_enabled and semantic_attempts < max_semantic_retries:
            verdict = semantic_check(constraint, ttl, judge, sample_data=sample_data)
            if not verdict["matches"]:
                semantic_attempts += 1
                last_error = ValueError(f"Semantic mismatch: {verdict['reason']}")
                logger.warning(
                    "shacl_nl semantic check failed (attempt %d/%d): %s",
                    semantic_attempts,
                    max_semantic_retries,
                    verdict["reason"],
                )
                prompt = _build_semantic_retry_prompt(prompt, ttl, verdict["reason"])
                continue

        return ttl, g

    raise ShaclGenerationError(
        f"Failed to generate a valid SHACL shape after {max_retries} attempts. "
        f"Last error: {last_error}\nLast output:\n{last_output}"
    )
