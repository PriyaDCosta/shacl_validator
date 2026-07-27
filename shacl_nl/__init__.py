"""shacl-nl: generate and validate SHACL shapes from natural language."""

from .generate import generate_shape, ShaclGenerationError
from .validate import run_validation
from .llm import get_llm_provider

__all__ = [
    "generate_shape",
    "ShaclGenerationError",
    "run_validation",
    "get_llm_provider",
]

__version__ = "0.1.0"
