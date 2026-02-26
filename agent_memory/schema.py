from __future__ import annotations

from lancedb.pydantic import LanceModel, Vector
from pydantic import Field


class MemoryRecord(LanceModel):
    """Core memory entry stored in LanceDB."""

    id: str
    content: str
    vector: Vector(512)
    memory_type: str = "fact"
    importance: float = 0.5
    source: str = "conversation"
    source_session: str | None = None
    context_tag: str | None = None
    source_message_ids: list[str] = Field(default_factory=list)
    source_turn_ids: list[str] = Field(default_factory=list)
    extraction_run_id: str | None = None
    peer_key: str | None = None
    agent_id: str | None = None
    # Keep this as str because LanceDB's pydantic bridge does not support Literal types.
    visibility: str = "private"
    entities: list[str] = Field(default_factory=list)
    created_at_ms: int = 0
    updated_at_ms: int = 0
    last_accessed_at_ms: int | None = None
    access_count: int = 0
    forgotten: int = 0
    version: int = 1


class AssociationEdge(LanceModel):
    """Directed edge between two memories."""

    id: str
    source_id: str
    target_id: str
    relation_type: str = "related_to"
    weight: float = 1.0
    provenance: str | None = None
    agent_id: str | None = None
    # Keep this as str because LanceDB's pydantic bridge does not support Literal types.
    visibility: str = "private"
    created_at_ms: int = 0
