"""
Natural language -> SHACL shape generation, with a closed feedback loop.

The LLM's first attempt is treated as a draft, not an answer: every
generated shape is parsed with rdflib, and parse errors are fed back
to the model for a bounded number of retries before giving up. This
is what separates a usable tool from a one-shot prompt wrapper.
"""

from __future__ import annotations

import re

from rdflib import Graph

from .llm import LLMProvider

SYSTEM_PROMPT = """You are an expert in W3C SHACL (Shapes Constraint Language) and RDF/Turtle syntax.

Given a natural language constraint and a block of ontology context, produce a SHACL shape that
enforces the constraint.

Rules:
- Only use classes and properties that appear in the ONTOLOGY CONTEXT. Never invent predicates.
- Output ONLY valid Turtle syntax. No prose, no explanation, no markdown code fences.
- Always include the standard prefixes you use (sh:, rdf:, rdfs:, xsd:, and any ontology prefix needed).
- Give the shape a clear, descriptive IRI/local name related to what it constrains.
- Prefer sh:property with sh:path over less common SHACL constructs unless the constraint requires otherwise.
"""

FEW_SHOT_EXAMPLE = """Example.

Constraint: "Every Person must have exactly one email address."

Ontology context:
# Ontology context (schema (rdfs:domain/range))

Class: http://example.org/ns#Person
  - http://example.org/ns#email -> http://www.w3.org/2001/XMLSchema#string

Output:
@prefix sh: <http://www.w3.org/ns/shacl#> .
@prefix ex: <http://example.org/ns#> .
@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .

ex:PersonEmailShape
    a sh:NodeShape ;
    sh:targetClass ex:Person ;
    sh:property [
        sh:path ex:email ;
        sh:datatype xsd:string ;
        sh:minCount 1 ;
        sh:maxCount 1 ;
    ] .
"""

_CODE_FENCE_RE = re.compile(r"^```(?:turtle|ttl)?\s*|```\s*$", re.MULTILINE)


class ShaclGenerationError(Exception):
    """Raised when generation fails to produce a parseable shape within the retry budget."""


def _strip_code_fences(text: str) -> str:
    return _CODE_FENCE_RE.sub("", text).strip()


def _build_prompt(constraint: str, ontology_context: str) -> str:
    return (
        f"{FEW_SHOT_EXAMPLE}\n\n"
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


def generate_shape(
    constraint: str,
    ontology_context: str,
    llm: LLMProvider,
    max_retries: int = 3,
) -> tuple[str, Graph]:
    """
    Generate a SHACL shape from a natural language constraint.

    Returns:
        (turtle_text, parsed_graph) on success.

    Raises:
        ShaclGenerationError if no parseable shape is produced within max_retries attempts.
    """
    prompt = _build_prompt(constraint, ontology_context)
    last_error: Exception | None = None
    last_output = ""

    for attempt in range(1, max_retries + 1):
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

        return ttl, g

    raise ShaclGenerationError(
        f"Failed to generate a valid SHACL shape after {max_retries} attempts. "
        f"Last error: {last_error}\nLast output:\n{last_output}"
    )
