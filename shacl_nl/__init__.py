"""shacl-nl: generate and validate SHACL shapes from natural language."""

from .embeddings import get_embedding_provider
from .explain import explain_validation_result
from .generate import ShaclGenerationError, extract_assumptions, generate_shape, semantic_check
from .grounding import extract_ontology_context
from .lint import lint_shapes
from .llm import get_llm_provider
from .validate import run_validation

__all__ = [
    "generate_shape",
    "ShaclGenerationError",
    "extract_assumptions",
    "semantic_check",
    "run_validation",
    "get_llm_provider",
    "get_embedding_provider",
    "extract_ontology_context",
    "explain_validation_result",
    "lint_shapes",
]

__version__ = "0.2.0"
