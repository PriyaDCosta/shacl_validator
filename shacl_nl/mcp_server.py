"""
MCP server front-end.

Exposes tools to any MCP-compatible client (Claude Desktop, Claude Code, or
any other MCP host):

  - generate_shacl_shape: NL constraint + ontology -> validated Turtle SHACL shape
  - validate_graph: shapes file + data file -> conformance report
  - explain_validation: shapes file + data file -> plain-English explanation
  - lint_shapes: shapes file + ontology -> list of drift issues (no LLM call)

Run directly for local/stdio use:
    python -m shacl_nl.mcp_server

Or via the CLI:
    shacl-nl serve-mcp

Then point your MCP client (e.g. Claude Desktop's config) at this command.
"""

from __future__ import annotations

import os

from mcp.server.fastmcp import FastMCP
from rdflib import Graph

from . import explain as _explain
from . import generate as _generate
from . import lint as _lint
from . import validate as _validate
from .generate import extract_assumptions
from .grounding import extract_ontology_context
from .llm import get_llm_provider

mcp = FastMCP("shacl-nl")

# Provider/model are configurable via environment so the MCP host doesn't
# need to pass credentials on every call.
DEFAULT_PROVIDER = os.environ.get("SHACL_NL_PROVIDER", "anthropic")
DEFAULT_MODEL = os.environ.get("SHACL_NL_MODEL")  # None -> provider's own default


@mcp.tool()
def generate_shacl_shape(
    constraint: str,
    ontology_path: str,
    target_class: str | None = None,
    provider: str = DEFAULT_PROVIDER,
    model: str | None = DEFAULT_MODEL,
    semantic_check: bool = False,
    sample_data_path: str | None = None,
) -> dict:
    """
    Generate a SHACL shape (Turtle) from a natural language constraint,
    grounded against the ontology at `ontology_path`.

    Args:
        constraint: the rule in plain English, e.g. "every Person must have exactly one email".
        ontology_path: path or URL to an RDF/OWL ontology (or a graph with instance
            data if no formal schema exists) to ground the generation against.
        target_class: optional full IRI to scope grounding to one class, for
            faster/more precise generation on large ontologies. Even without
            it, grounding automatically ranks ontology terms by embedding
            similarity to `constraint`.
        provider: LLM provider to use ("anthropic", "openai"). Defaults to
            the SHACL_NL_PROVIDER environment variable, or "anthropic".
        model: optional model override.
        semantic_check: if True, run an extra LLM pass verifying the shape's
            effect matches the constraint's intent, retrying (bounded) if not.
        sample_data_path: optional data file to dry-run each candidate shape
            against during the semantic check.

    Returns:
        A dict with: ttl (the generated Turtle, already verified to parse),
        assumptions (list of interpretive choices the model flagged, if any).
    """
    graph = Graph()
    graph.parse(ontology_path)

    context = extract_ontology_context(graph, target_class=target_class, constraint=constraint)
    llm = get_llm_provider(provider, model=model)

    ttl, _ = _generate.generate_shape(
        constraint,
        context,
        llm,
        semantic_check_enabled=semantic_check,
        sample_data=sample_data_path,
    )
    return {"ttl": ttl, "assumptions": extract_assumptions(ttl)}


@mcp.tool()
def validate_graph(
    shapes_path: str,
    data_path: str,
    inference: str = "none",
) -> dict:
    """
    Validate an RDF data graph against a SHACL shapes file.

    Args:
        shapes_path: path or URL to the SHACL shapes file (Turtle/RDF).
        data_path: path or URL to the RDF data graph to validate.
        inference: pySHACL inference mode: "none", "rdfs", "owlrl", or "both".

    Returns:
        A dict with: conforms (bool), results_text (human-readable report),
        results_ttl (machine-readable validation report as Turtle),
        violation_count (int).
    """
    return _validate.run_validation(shapes_path, data_path, inference=inference)


@mcp.tool()
def explain_validation(
    shapes_path: str,
    data_path: str,
    constraint: str | None = None,
    inference: str = "none",
    provider: str = DEFAULT_PROVIDER,
    model: str | None = DEFAULT_MODEL,
) -> str:
    """
    Validate a data graph against a shapes file, then explain the result in
    plain English -- no SHACL/RDF jargon -- for a non-technical reader.

    Args:
        shapes_path: path or URL to the SHACL shapes file.
        data_path: path or URL to the RDF data graph to validate.
        constraint: optional original NL constraint, given as context.
        inference: pySHACL inference mode: "none", "rdfs", "owlrl", or "both".
        provider: LLM provider for the explanation.
        model: optional model override.

    Returns:
        A plain-English explanation string.
    """
    result = _validate.run_validation(shapes_path, data_path, inference=inference)
    llm = get_llm_provider(provider, model=model)
    return _explain.explain_validation_result(result, llm, constraint=constraint)


@mcp.tool()
def lint_shapes(shapes_path: str, ontology_path: str) -> list[dict]:
    """
    Check a SHACL shapes file for terms that don't exist in the ontology it's
    meant to constrain -- catches drift after the ontology evolves. No LLM call.

    Args:
        shapes_path: path or URL to the SHACL shapes file.
        ontology_path: path or URL to the ontology the shapes should be grounded in.

    Returns:
        A list of {"issue", "term", "shape"} dicts. Empty list means no drift found.
    """
    shapes_graph = Graph()
    shapes_graph.parse(shapes_path)
    ontology_graph = Graph()
    ontology_graph.parse(ontology_path)
    return _lint.lint_shapes(shapes_graph, ontology_graph)


if __name__ == "__main__":
    mcp.run()
