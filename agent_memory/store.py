from __future__ import annotations

import inspect
import json
import os
import time
import uuid
from collections import Counter
from typing import Any

import lancedb
import pyarrow as pa

from agent_memory.protocols import EmbeddingProvider
from agent_memory.schema import AssociationEdge, MemoryRecord


def _quote(value: str) -> str:
    return value.replace("'", "''")


class MemoryGraphStore:
    def __init__(self, db_path: str, embedding: EmbeddingProvider):
        self._db_path = db_path
        self._embedding = embedding
        self._assert_embedding_dimensions()
        self._db = None
        self._memories = None
        self._associations = None

    @staticmethod
    def _schema_vector_dimensions() -> int:
        vector_schema = (
            MemoryRecord.model_json_schema()
            .get("properties", {})
            .get("vector", {})
        )
        min_items = vector_schema.get("minItems")
        max_items = vector_schema.get("maxItems")
        if isinstance(min_items, int) and isinstance(max_items, int) and min_items == max_items:
            return min_items
        raise ValueError("Unable to resolve fixed vector dimensions from MemoryRecord schema")

    def _assert_embedding_dimensions(self) -> None:
        expected = self._schema_vector_dimensions()
        actual_raw = getattr(self._embedding, "dimensions", None)
        try:
            actual = int(actual_raw)
        except (TypeError, ValueError):
            raise ValueError(
                f"Embedding provider dimensions must be an integer, got {actual_raw!r}"
            ) from None

        if actual != expected:
            raise ValueError(
                f"Embedding dimension mismatch: provider configured for {actual}, "
                f"but MemoryRecord.vector schema requires {expected}."
            )

    async def initialize(self) -> None:
        db_path = os.path.expanduser(self._db_path)
        self._db = await lancedb.connect_async(db_path)

        list_tables_response = await self._db.list_tables()
        table_names = set(list_tables_response.tables)
        if "memories" not in table_names:
            self._memories = await self._db.create_table("memories", schema=MemoryRecord)
            from lancedb.index import FTS

            await self._memories.create_index("content", config=FTS())
        else:
            self._memories = await self._db.open_table("memories")
            from lancedb.index import FTS

            try:
                await self._memories.create_index("content", config=FTS())
            except Exception:
                pass
            await self._ensure_memory_columns()

        if "associations" not in table_names:
            self._associations = await self._db.create_table("associations", schema=AssociationEdge)
        else:
            self._associations = await self._db.open_table("associations")
            await self._ensure_association_columns()

    async def _ensure_memory_columns(self) -> None:
        if self._memories is None:
            return

        schema = await self._memories.schema()
        existing = set(schema.names)
        new_fields: list[pa.Field] = []

        if "source_session" not in existing:
            new_fields.append(pa.field("source_session", pa.string(), nullable=True))
        if "context_tag" not in existing:
            new_fields.append(pa.field("context_tag", pa.string(), nullable=True))
        if "source_message_ids" not in existing:
            # Older LanceDB versions may stall on add_columns(list<utf8>); use JSON text for migration.
            new_fields.append(pa.field("source_message_ids", pa.string(), nullable=True))
        if "source_turn_ids" not in existing:
            # Older LanceDB versions may stall on add_columns(list<utf8>); use JSON text for migration.
            new_fields.append(pa.field("source_turn_ids", pa.string(), nullable=True))
        if "extraction_run_id" not in existing:
            new_fields.append(pa.field("extraction_run_id", pa.string(), nullable=True))
        if "peer_key" not in existing:
            new_fields.append(pa.field("peer_key", pa.string(), nullable=True))
        if "agent_id" not in existing:
            new_fields.append(pa.field("agent_id", pa.string(), nullable=True))
        if "visibility" not in existing:
            new_fields.append(pa.field("visibility", pa.string(), nullable=True))

        if new_fields:
            await self._memories.add_columns(new_fields)
        await self._memories.update(
            updates={"visibility": "private"},
            where="visibility IS NULL",
        )

    async def _ensure_association_columns(self) -> None:
        if self._associations is None:
            return

        schema = await self._associations.schema()
        existing = set(schema.names)
        new_fields: list[pa.Field] = []

        if "agent_id" not in existing:
            new_fields.append(pa.field("agent_id", pa.string(), nullable=True))
        if "visibility" not in existing:
            new_fields.append(pa.field("visibility", pa.string(), nullable=True))

        if new_fields:
            await self._associations.add_columns(new_fields)
        await self._associations.update(
            updates={"visibility": "private"},
            where="visibility IS NULL",
        )

    async def close(self) -> None:
        if self._db is not None:
            self._db.close()

    async def _ensure_initialized(self) -> None:
        if self._db is None or self._memories is None or self._associations is None:
            await self.initialize()

    async def _search(self, table: Any, *args: Any, **kwargs: Any) -> Any:
        query = table.search(*args, **kwargs)
        if inspect.isawaitable(query):
            query = await query
        return query

    def _scan(self, table: Any) -> Any:
        return table.query()

    async def _column_is_string(self, column_name: str) -> bool:
        if self._memories is None:
            return False
        schema = await self._memories.schema()
        try:
            field = schema.field(column_name)
        except KeyError:
            return False
        return pa.types.is_string(field.type) or pa.types.is_large_string(field.type)

    @staticmethod
    def _encode_provenance(value: list[str], store_as_string: bool) -> list[str] | str:
        cleaned = [str(v).strip() for v in value if str(v).strip()]
        if store_as_string:
            return json.dumps(cleaned, ensure_ascii=False)
        return cleaned

    @staticmethod
    def _coerce_provenance_list(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(v).strip() for v in value if str(v).strip()]
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return [text]
            if isinstance(parsed, list):
                return [str(v).strip() for v in parsed if str(v).strip()]
            return [str(parsed).strip()] if str(parsed).strip() else []
        return []

    def _decode_provenance_fields(self, row: dict[str, Any]) -> dict[str, Any]:
        decoded = dict(row)
        decoded["source_message_ids"] = self._coerce_provenance_list(
            decoded.get("source_message_ids")
        )
        decoded["source_turn_ids"] = self._coerce_provenance_list(decoded.get("source_turn_ids"))
        decoded["visibility"] = self._normalize_visibility(decoded.get("visibility"))
        return decoded

    @staticmethod
    def _normalize_visibility(value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"private", "shared", "global"}:
            return text
        return "private"

    @staticmethod
    def _memory_visible_to_agent(row: dict[str, Any] | None, agent_id: str | None) -> bool:
        if row is None:
            return False
        if agent_id is None:
            return True
        row_agent_id = str(row.get("agent_id") or "")
        visibility = MemoryGraphStore._normalize_visibility(row.get("visibility"))
        return visibility == "global" or row_agent_id == agent_id

    @staticmethod
    def _edge_visible_to_agent(row: dict[str, Any] | None, agent_id: str | None) -> bool:
        if row is None:
            return False
        if agent_id is None:
            return True
        row_agent_id = str(row.get("agent_id") or "")
        visibility = MemoryGraphStore._normalize_visibility(row.get("visibility"))
        return visibility == "global" or row_agent_id == agent_id

    @staticmethod
    def _distance_to_similarity(distance: float) -> float:
        """Convert a distance metric to a bounded similarity score in [0, 1]."""
        safe_distance = max(0.0, distance)
        if safe_distance <= 1.0:
            return 1.0 - safe_distance
        return 1.0 / (1.0 + safe_distance)

    def _attach_similarity_scores(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach a normalized similarity score to hybrid search rows."""
        if not results:
            return []

        relevance_scores = [
            max(float(row.get("_relevance_score", 0.0) or 0.0), 0.0)
            for row in results
            if row.get("_relevance_score") is not None
        ]
        max_relevance = max(relevance_scores) if relevance_scores else 0.0

        scored_results: list[dict[str, Any]] = []
        for row in results:
            similarity_score = 0.0
            if row.get("_distance") is not None:
                similarity_score = self._distance_to_similarity(float(row.get("_distance") or 0.0))
            elif row.get("_relevance_score") is not None:
                raw_relevance = max(float(row.get("_relevance_score") or 0.0), 0.0)
                similarity_score = (raw_relevance / max_relevance) if max_relevance > 0 else 0.0

            scored_row = dict(row)
            scored_row["similarity_score"] = max(0.0, min(1.0, similarity_score))
            scored_results.append(scored_row)

        return scored_results

    async def save(
        self,
        content: str,
        memory_type: str = "fact",
        importance: float = 0.5,
        source: str = "conversation",
        source_session: str | None = None,
        context_tag: str | None = None,
        source_message_ids: list[str] | None = None,
        source_turn_ids: list[str] | None = None,
        extraction_run_id: str | None = None,
        peer_key: str | None = None,
        agent_id: str | None = None,
        visibility: str = "global",
        entities: list[str] | None = None,
        associations: list[dict[str, Any]] | None = None,
    ) -> str:
        await self._ensure_initialized()

        memory_id = str(uuid.uuid4())
        now = int(time.time() * 1000)
        vector = await self._embedding.embed_one(content)
        message_ids_as_string = await self._column_is_string("source_message_ids")
        turn_ids_as_string = await self._column_is_string("source_turn_ids")

        record = MemoryRecord(
            id=memory_id,
            content=content,
            vector=vector,
            memory_type=memory_type,
            importance=max(0.0, min(1.0, importance)),
            source=source,
            source_session=source_session,
            context_tag=context_tag,
            source_message_ids=[],
            source_turn_ids=[],
            extraction_run_id=extraction_run_id,
            peer_key=peer_key,
            agent_id=agent_id,
            visibility=self._normalize_visibility(visibility),
            entities=entities or [],
            created_at_ms=now,
            updated_at_ms=now,
        )
        payload = record.model_dump()
        payload["source_message_ids"] = self._encode_provenance(
            list(source_message_ids or []),
            store_as_string=message_ids_as_string,
        )
        payload["source_turn_ids"] = self._encode_provenance(
            list(source_turn_ids or []),
            store_as_string=turn_ids_as_string,
        )
        await self._memories.add([payload])

        if associations:
            for assoc in associations:
                target_id = assoc.get("target_id")
                if not target_id:
                    continue
                await self.associate(
                    source_id=memory_id,
                    target_id=target_id,
                    relation_type=assoc.get("relation_type", "related_to"),
                    weight=float(assoc.get("weight", 1.0)),
                    provenance=assoc.get("provenance"),
                    agent_id=agent_id,
                    visibility=self._normalize_visibility(visibility),
                )

        return memory_id

    async def update(
        self,
        memory_id: str,
        content: str | None = None,
        importance: float | None = None,
        memory_type: str | None = None,
        source_message_ids: list[str] | None = None,
        source_turn_ids: list[str] | None = None,
        extraction_run_id: str | None = None,
    ) -> bool:
        await self._ensure_initialized()

        existing = await self.get(memory_id)
        if not existing:
            return False

        updates: dict[str, Any] = {
            "updated_at_ms": int(time.time() * 1000),
            "version": int(existing.get("version", 1)) + 1,
        }
        if content is not None:
            updates["content"] = content
            updates["vector"] = await self._embedding.embed_one(content)
        if importance is not None:
            updates["importance"] = max(0.0, min(1.0, importance))
        if memory_type is not None:
            updates["memory_type"] = memory_type
        if source_message_ids is not None:
            prior = self._coerce_provenance_list(existing.get("source_message_ids"))
            merged = list(dict.fromkeys(prior + [str(v) for v in source_message_ids if str(v).strip()]))
            updates["source_message_ids"] = self._encode_provenance(
                merged,
                store_as_string=await self._column_is_string("source_message_ids"),
            )
        if source_turn_ids is not None:
            prior = self._coerce_provenance_list(existing.get("source_turn_ids"))
            merged = list(dict.fromkeys(prior + [str(v) for v in source_turn_ids if str(v).strip()]))
            updates["source_turn_ids"] = self._encode_provenance(
                merged,
                store_as_string=await self._column_is_string("source_turn_ids"),
            )
        if extraction_run_id is not None:
            updates["extraction_run_id"] = str(extraction_run_id)

        await self._memories.update(updates=updates, where=f"id = '{_quote(memory_id)}'")
        return True

    async def forget(self, memory_id: str, reason: str | None = None) -> bool:
        await self._ensure_initialized()

        existing = await self.get(memory_id)
        if not existing:
            return False

        await self._memories.update(
            updates={
                "forgotten": 1,
                "updated_at_ms": int(time.time() * 1000),
                "version": int(existing.get("version", 1)) + 1,
            },
            where=f"id = '{_quote(memory_id)}'",
        )
        return True

    async def get(self, memory_id: str) -> dict[str, Any] | None:
        await self._ensure_initialized()

        query = self._scan(self._memories)
        results = await query.where(f"id = '{_quote(memory_id)}'").limit(1).to_list()
        return self._decode_provenance_fields(results[0]) if results else None

    async def hybrid_search(
        self,
        query: str,
        max_results: int = 10,
        memory_type: str | None = None,
        peer_key: str | None = None,
        agent_id: str | None = None,
        min_score: float = 0.3,
    ) -> list[dict[str, Any]]:
        if max_results <= 0:
            return []
        await self._ensure_initialized()

        import time as _time
        from loguru import logger as _logger

        from lancedb.rerankers import RRFReranker

        _t0 = _time.monotonic()
        query_vector = await self._embedding.embed_one(query)
        _t1 = _time.monotonic()
        _logger.info("hybrid_search: embed_one took {:.2f}s", _t1 - _t0)

        filters = ["forgotten = 0"]
        if memory_type:
            filters.append(f"memory_type = '{_quote(memory_type)}'")
        if agent_id is not None:
            filters.append(
                f"(agent_id = '{_quote(agent_id)}' OR visibility = 'global')"
            )
        elif peer_key is not None:
            filters.append(f"peer_key = '{_quote(peer_key)}'")
        where_clause = " AND ".join(filters)

        vector_query = await self._search(self._memories, query_vector, query_type="vector")
        _t2 = _time.monotonic()
        results = await (
            vector_query.nearest_to_text(query, columns="content")
            .where(where_clause)
            .rerank(RRFReranker())
            .limit(max_results)
            .to_list()
        )
        _t3 = _time.monotonic()
        _logger.info("hybrid_search: vector+fts+rerank took {:.2f}s", _t3 - _t2)

        scored_results = self._attach_similarity_scores(results)
        score_threshold = max(0.0, float(min_score))
        return [
            self._decode_provenance_fields(row)
            for row in scored_results
            if float(row.get("similarity_score", 0.0) or 0.0) >= score_threshold
        ]

    async def vector_search(
        self,
        query: str,
        max_results: int = 10,
        memory_type: str | None = None,
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if max_results <= 0:
            return []
        await self._ensure_initialized()

        query_vector = await self._embedding.embed_one(query)
        vector_query = await self._search(self._memories, query_vector, query_type="vector")
        filters = ["forgotten = 0"]
        if memory_type:
            filters.append(f"memory_type = '{_quote(memory_type)}'")
        if agent_id is not None:
            filters.append(
                f"(agent_id = '{_quote(agent_id)}' OR visibility = 'global')"
            )
        elif peer_key is not None:
            filters.append(f"peer_key = '{_quote(peer_key)}'")
        rows = await vector_query.where(" AND ".join(filters)).limit(max_results).to_list()
        return [self._decode_provenance_fields(row) for row in rows]

    async def keyword_search(
        self,
        query: str,
        max_results: int = 10,
        memory_type: str | None = None,
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if max_results <= 0:
            return []
        await self._ensure_initialized()

        fts_query = await self._search(self._memories, query, query_type="fts")
        filters = ["forgotten = 0"]
        if memory_type:
            filters.append(f"memory_type = '{_quote(memory_type)}'")
        if agent_id is not None:
            filters.append(
                f"(agent_id = '{_quote(agent_id)}' OR visibility = 'global')"
            )
        elif peer_key is not None:
            filters.append(f"peer_key = '{_quote(peer_key)}'")
        rows = await fts_query.where(" AND ".join(filters)).limit(max_results).to_list()
        return [self._decode_provenance_fields(row) for row in rows]

    async def recall(
        self,
        query: str | None = None,
        mode: str = "hybrid",
        memory_type: str | None = None,
        peer_key: str | None = None,
        agent_id: str | None = None,
        max_results: int = 10,
        graph_depth: int = 1,
    ) -> list[dict[str, Any]]:
        await self._ensure_initialized()

        if mode == "hybrid" and query:
            results = await self.hybrid_search(
                query=query,
                max_results=max_results,
                memory_type=memory_type,
                peer_key=peer_key,
                agent_id=agent_id,
            )
        elif mode == "vector" and query:
            results = await self.vector_search(
                query=query,
                max_results=max_results,
                memory_type=memory_type,
                peer_key=peer_key,
                agent_id=agent_id,
            )
        elif mode == "keyword" and query:
            results = await self.keyword_search(
                query=query,
                max_results=max_results,
                memory_type=memory_type,
                peer_key=peer_key,
                agent_id=agent_id,
            )
        elif mode in {"recent", "important"}:
            base_query = self._scan(self._memories)
            limit = max(max_results * 5, 50)
            where_parts = ["forgotten = 0"]
            if memory_type:
                where_parts.append(f"memory_type = '{_quote(memory_type)}'")
            if agent_id is not None:
                where_parts.append(
                    f"(agent_id = '{_quote(agent_id)}' OR visibility = 'global')"
                )
            elif peer_key is not None:
                where_parts.append(f"peer_key = '{_quote(peer_key)}'")
            rows = await base_query.where(" AND ".join(where_parts)).limit(limit).to_list()
            if mode == "recent":
                rows.sort(key=lambda r: r.get("created_at_ms", 0), reverse=True)
            else:
                rows.sort(key=lambda r: r.get("importance", 0.0), reverse=True)
            results = [self._decode_provenance_fields(row) for row in rows[:max_results]]
        else:
            results = []

        if not results:
            return []

        deduped = {row["id"]: row for row in results if row.get("id")}

        if graph_depth > 0:
            import time as _time
            from loguru import logger as _glogger
            _gt0 = _time.monotonic()
            seed_ids = [row["id"] for row in results[:5] if row.get("id")]
            graph_results = await self._expand_graph(
                seed_ids,
                depth=graph_depth,
                peer_key=peer_key,
                agent_id=agent_id,
            )
            _glogger.info(
                "recall: graph_expand took {:.2f}s ({} seeds -> {} results)",
                _time.monotonic() - _gt0, len(seed_ids), len(graph_results),
            )
            for row in graph_results:
                row_id = row.get("id")
                if row_id and row_id not in deduped:
                    deduped[row_id] = row

        all_results = list(deduped.values())
        # Fire-and-forget access recording to avoid blocking retrieval
        import asyncio as _asyncio
        _access_ids = [row["id"] for row in all_results if row.get("id")]
        if _access_ids:
            _asyncio.create_task(self._record_access_bg(_access_ids))
        return all_results

    async def associate(
        self,
        source_id: str,
        target_id: str,
        relation_type: str = "related_to",
        weight: float = 1.0,
        provenance: str | None = None,
        agent_id: str | None = None,
        visibility: str = "global",
    ) -> str:
        await self._ensure_initialized()

        edge_id = str(uuid.uuid4())
        edge = AssociationEdge(
            id=edge_id,
            source_id=source_id,
            target_id=target_id,
            relation_type=relation_type,
            weight=max(0.0, min(1.0, weight)),
            provenance=provenance,
            agent_id=agent_id,
            visibility=self._normalize_visibility(visibility),
            created_at_ms=int(time.time() * 1000),
        )
        await self._associations.add([edge.model_dump()])
        return edge_id

    async def get_neighbors(
        self,
        memory_id: str,
        depth: int = 1,
        relation_types: list[str] | None = None,
        max_nodes: int = 50,
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        await self._ensure_initialized()

        visited: set[str] = set()
        node_map: dict[str, dict[str, Any]] = {}
        edge_map: dict[str, dict[str, Any]] = {}
        queue = [memory_id]

        relation_filter = ""
        if relation_types:
            types_str = ", ".join(f"'{_quote(t)}'" for t in relation_types)
            relation_filter = f" AND relation_type IN ({types_str})"

        for _ in range(max(0, depth) + 1):
            if not queue or len(node_map) >= max_nodes:
                break

            next_queue: list[str] = []
            for mid in queue:
                if mid in visited:
                    continue
                visited.add(mid)

                mem = await self.get(mid)
                if agent_id is not None:
                    if not self._memory_visible_to_agent(mem, agent_id):
                        mem = None
                elif peer_key is not None and mem and mem.get("peer_key") != peer_key:
                    mem = None
                if mem and mid not in node_map:
                    node_map[mid] = mem
                if mem is None:
                    continue

                out_query = self._scan(self._associations)
                out_edges = await out_query.where(
                    f"source_id = '{_quote(mid)}'{relation_filter}"
                ).limit(max_nodes).to_list()

                in_query = self._scan(self._associations)
                in_edges = await in_query.where(
                    f"target_id = '{_quote(mid)}'{relation_filter}"
                ).limit(max_nodes).to_list()

                for edge in out_edges + in_edges:
                    sid = edge.get("source_id")
                    tid = edge.get("target_id")
                    if agent_id is not None:
                        if not self._edge_visible_to_agent(edge, agent_id):
                            continue
                        if sid is None or tid is None:
                            continue
                        sid_mem = mem if sid == mid else await self.get(sid)
                        tid_mem = mem if tid == mid else await self.get(tid)
                        if (
                            not self._memory_visible_to_agent(sid_mem, agent_id)
                            or not self._memory_visible_to_agent(tid_mem, agent_id)
                        ):
                            continue
                    elif peer_key is not None:
                        if sid is None or tid is None:
                            continue
                        sid_mem = mem if sid == mid else await self.get(sid)
                        tid_mem = mem if tid == mid else await self.get(tid)
                        if (
                            sid_mem is None
                            or tid_mem is None
                            or sid_mem.get("peer_key") != peer_key
                            or tid_mem.get("peer_key") != peer_key
                        ):
                            continue

                    edge_id = edge.get("id")
                    if edge_id and edge_id not in edge_map:
                        edge_map[edge_id] = {
                            **edge,
                            "visibility": self._normalize_visibility(edge.get("visibility")),
                        }

                    if sid and sid not in visited:
                        next_queue.append(sid)
                    if tid and tid not in visited:
                        next_queue.append(tid)

                if len(node_map) >= max_nodes:
                    break

            queue = next_queue

        return {"nodes": list(node_map.values()), "edges": list(edge_map.values())}

    async def _expand_graph(
        self,
        seed_ids: list[str],
        depth: int = 1,
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> list[dict[str, Any]]:
        rows: dict[str, dict[str, Any]] = {}
        for sid in seed_ids:
            neighbors = await self.get_neighbors(
                sid,
                depth=depth,
                max_nodes=10,
                peer_key=peer_key,
                agent_id=agent_id,
            )
            for row in neighbors["nodes"]:
                row_id = row.get("id")
                if row_id and row_id not in rows:
                    rows[row_id] = row
        return list(rows.values())

    async def _record_access_bg(self, memory_ids: list[str]) -> None:
        """Background task to record access without blocking retrieval."""
        try:
            await self.record_access(memory_ids)
        except Exception as e:
            from loguru import logger as _logger
            _logger.warning("Background record_access failed: {}", e)

    async def record_access(self, memory_ids: list[str]) -> None:
        await self._ensure_initialized()

        now = int(time.time() * 1000)
        for mid in memory_ids:
            mem = await self.get(mid)
            if not mem:
                continue
            await self._memories.update(
                updates={
                    "access_count": int(mem.get("access_count", 0)) + 1,
                    "last_accessed_at_ms": now,
                },
                where=f"id = '{_quote(mid)}'",
            )

    async def stats(self) -> dict[str, Any]:
        await self._ensure_initialized()

        mem_query = self._scan(self._memories)
        all_mems = await mem_query.limit(200_000).to_list()
        edge_query = self._scan(self._associations)
        all_edges = await edge_query.limit(200_000).to_list()

        active_mems = [m for m in all_mems if int(m.get("forgotten", 0)) == 0]
        type_counts = Counter(m.get("memory_type", "unknown") for m in active_mems)

        return {
            "total_memories": len(active_mems),
            "total_edges": len(all_edges),
            "by_type": dict(type_counts),
            "forgotten": len(all_mems) - len(active_mems),
        }
