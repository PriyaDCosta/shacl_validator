# Changelog

## 0.2.0

**Added**

- `shacl_nl.embeddings` — pluggable embedding provider interface
  (`EmbeddingProvider`), a dependency-free default (`HashingEmbeddingProvider`),
  and an `OpenAIEmbeddingProvider`, with `rank_by_similarity` /
  `cosine_similarity` helpers.
- `extract_ontology_context` (`grounding.py`) gained `constraint`, `embedder`,
  and `top_k` params: retrieved rows can now be ranked by embedding
  similarity to the constraint and truncated, scoping large ontologies
  without requiring `target_class`.
- `shacl_nl.examples` — a 9-pattern few-shot example library
  (`EXAMPLE_LIBRARY`) retrieved by similarity per request
  (`retrieve_examples`, `format_examples`), replacing the single static
  example every prompt used to get regardless of the constraint.
- `generate_shape` gained a second, optional retry axis: `semantic_check_enabled=True`
  runs a judge pass (`shacl_nl.generate.semantic_check`) comparing a
  generated shape's effect against the constraint's stated intent —
  optionally grounded in an actual pySHACL dry-run via `sample_data` — and
  retries (bounded by `max_semantic_retries`) on mismatch.
- The generation system prompt now asks the model to append a
  `# ASSUMPTIONS:` Turtle-comment block; `extract_assumptions(ttl)` pulls it
  back out.
- `shacl_nl.explain` — `explain_validation_result()` translates a
  `run_validation` report into a plain-English explanation (no SHACL
  jargon), for the non-technical reader who wrote the original constraint.
- `shacl_nl.lint` — `lint_shapes()` / `format_lint_issues()`: a static (no
  LLM) check that flags `sh:targetClass` / `sh:class` / `sh:path` terms in a
  shapes file that don't exist in a given ontology, catching drift after the
  ontology evolves.
- CLI: new `shacl-nl explain` and `shacl-nl lint` commands; `shacl-nl generate`
  gained `--semantic-check`, `--sample-data`, `--num-examples`, and `--top-k`,
  and now prints any model-flagged assumptions to stderr.
- MCP server: two new tools, `explain_validation` and `lint_shapes`.
- `tests/fixtures/extensive_*.ttl` — a larger, multi-class ontology/data/shapes
  fixture set for more realistic-scale testing; `tests/test_shacl_nl.ipynb` is
  now a self-checking, 19-section tour of every feature in the package
  (embeddings, all grounding modes, generation, validation, explain, lint,
  custom providers, the CLI, and the MCP tools), asserting on its own output.
- Packaging: MIT `LICENSE`, GitHub Actions CI (`pytest` across Python
  3.10–3.12, plus `ruff`), `py.typed` marker, `ruff` lint config and `dev` extra.

**Changed (breaking)**

- MCP tool `generate_shacl_shape` now returns `{"ttl": str, "assumptions": list[str]}`
  instead of a bare Turtle string, so assumptions can be surfaced without the
  caller parsing comments out of the Turtle itself. Callers reading the tool
  result as a plain string need to switch to reading the `"ttl"` key.

## 0.1.0

Initial release: NL → SHACL generation grounded in SPARQL-retrieved ontology
context (`grounding.py`), a closed syntax-retry validation loop
(`generate.py`), a `pyshacl`-backed validator (`validate.py`), a
model-agnostic `LLMProvider` interface with Anthropic/OpenAI/Echo
implementations (`llm.py`), a typer CLI (`generate` / `validate` /
`serve-mcp`), and an MCP server exposing `generate_shacl_shape` and
`validate_graph`.
