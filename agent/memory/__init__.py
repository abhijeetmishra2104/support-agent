"""Cross-session memory: what the agent remembers about a customer between conversations.

The rest of the agent imports only from this package's top level.
"""

from agent.memory.embeddings import EMBEDDING_DIMENSIONS, Embedder, EmbeddingFailed
from agent.memory.types import (
    EndedConversation,
    ExtractionFailed,
    Memory,
    MemoryStatus,
    MemoryType,
    MemoryUnavailable,
    TranscriptLine,
)

__all__ = [
    "EMBEDDING_DIMENSIONS",
    "Embedder",
    "EmbeddingFailed",
    "EndedConversation",
    "ExtractionFailed",
    "Memory",
    "MemoryStatus",
    "MemoryType",
    "MemoryUnavailable",
    "TranscriptLine",
]
