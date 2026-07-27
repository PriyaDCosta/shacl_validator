"""
MCP server front-end.

Exposes two tools to any MCP-compatible client (Claude Desktop, Claude
Code, or any other MCP host):

  - generate_shacl_shape: NL constraint + ontology -> validated Turtle SHACL shape
  - validate_graph: shapes file + data file -> conformance report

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

from . import generate as _generate
from . import validate as _validate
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
) -> str:
    """
    Generate a SHACL shape (Turtle) from a natural language constraint,
    grounded against the ontology at `ontology_path`.

    Args:
        constraint: the rule in plain English, e.g. "every Person must have exactly one email".
        ontology_path: path or URL to an RDF/OWL ontology (or a graph with instance
            data if no formal schema exists) to ground the generation against.
        target_class: optional full IRI to scope grounding to one class, for
            faster/more precise generation on large ontologies.
        provider: LLM provider to use ("anthropic", "openai"). Defaults to
            the SHACL_NL_PROVIDER environment variable, or "anthropic".
        model: optional model override.

    Returns:
        The generated SHACL shape as a Turtle-serialized string. The shape
        has already been verified to parse as valid RDF before being returned.
    """
    graph = Graph()
    graph.parse(ontology_path)

    context = extract_ontology_context(graph, target_class=target_class)
    llm = get_llm_provider(provider, model=model)

    ttl, _ = _generate.generate_shape(constraint, context, llm)
    return ttl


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


if __name__ == "__main__":
    mcp.run()
