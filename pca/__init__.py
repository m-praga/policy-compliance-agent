"""Policy Compliance Agent — a hands-on CCAR-P lab for RAG, workflows and agents.

The package is importable straight from the project root (no install step required):

    python -m pca --help

Layering (each layer only depends on the ones above it):

    ingest  ->  store  ->  rag  ->  workflow / agents  ->  eval
      |                              |
    llm  (shared, swappable: mock | anthropic | openai)
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
