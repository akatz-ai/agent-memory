from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from agent_memory.prompts import INGESTION_PROMPT
from agent_memory.protocols import LLMProvider
from agent_memory.store import MemoryGraphStore


class MemoryIngestionAgent:
    def __init__(
        self,
        store: MemoryGraphStore,
        llm: LLMProvider,
        model: str,
        chunk_size_chars: int = 3500,
        chunk_overlap_chars: int = 300,
        dedup_threshold: float = 0.15,
        chunk_size_words: int | None = None,
    ):
        self.store = store
        self.llm = llm
        self.model = model
        if chunk_size_words is not None:
            # Backward compatibility for callers still passing word-based size.
            chunk_size_chars = int(chunk_size_words) * 6
        self.chunk_size_chars = max(1, int(chunk_size_chars))
        self.chunk_overlap_chars = max(0, int(chunk_overlap_chars))
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            self.chunk_overlap_chars = max(0, self.chunk_size_chars - 1)
        self.dedup_threshold = dedup_threshold

    async def ingest_file(
        self,
        file_path: Path,
        source: str = "ingestion",
        peer_key: str | None = None,
        agent_id: str | None = None,
        visibility: str = "private",
    ) -> dict[str, int]:
        content = file_path.read_text(encoding="utf-8")
        chunks = self._chunk_markdown(content)
        extraction_run_id = str(uuid.uuid4())
        source_turn_ids = [f"ingest:{file_path.name}"]

        total_added = 0
        all_ids: list[str] = []

        for chunk_index, chunk in enumerate(chunks):
            response = await self.llm.complete(
                messages=[
                    {"role": "system", "content": INGESTION_PROMPT},
                    {"role": "user", "content": chunk},
                ],
                model=self.model,
                temperature=0.0,
                max_tokens=2000,
            )

            extracted = self._parse_response(
                response,
                source_message_ids=[f"{file_path.name}#chunk-{chunk_index}"],
                source_turn_ids=source_turn_ids,
                extraction_run_id=extraction_run_id,
            )
            for mem in extracted:
                action = await self._deduplicate(
                    mem,
                    peer_key=peer_key,
                    agent_id=agent_id,
                )
                if action == "skip":
                    continue

                if action.startswith("update:"):
                    existing_id = action.split(":", 1)[1]
                    await self.store.update(
                        existing_id,
                        content=mem["content"],
                        importance=mem.get("importance", 0.5),
                        memory_type=mem.get("memory_type", "fact"),
                        source_message_ids=self._normalize_strings(mem.get("source_message_ids")),
                        source_turn_ids=self._normalize_strings(mem.get("source_turn_ids")),
                        extraction_run_id=self._coerce_optional_str(mem.get("extraction_run_id")),
                    )
                    all_ids.append(existing_id)
                    continue

                memory_id = await self.store.save(
                    content=mem["content"],
                    memory_type=mem.get("memory_type", "fact"),
                    importance=mem.get("importance", 0.5),
                    source=source,
                    source_message_ids=self._normalize_strings(mem.get("source_message_ids")),
                    source_turn_ids=self._normalize_strings(mem.get("source_turn_ids")),
                    extraction_run_id=self._coerce_optional_str(mem.get("extraction_run_id")),
                    peer_key=peer_key,
                    agent_id=agent_id,
                    visibility=visibility,
                    entities=mem.get("entities", []),
                )
                all_ids.append(memory_id)
                total_added += 1

        total_edges = await self._link_by_entities(
            all_ids,
            agent_id=agent_id,
            visibility=visibility,
        )
        return {
            "chunks_processed": len(chunks),
            "memories_added": total_added,
            "edges_created": total_edges,
        }

    async def ingest_directory(
        self,
        dir_path: Path,
        glob_pattern: str = "*.md",
        source: str = "ingestion",
        peer_key: str | None = None,
        agent_id: str | None = None,
        visibility: str = "private",
    ) -> dict[str, int]:
        totals = {
            "files_processed": 0,
            "chunks_processed": 0,
            "memories_added": 0,
            "edges_created": 0,
        }

        for file_path in sorted(dir_path.glob(glob_pattern)):
            result = await self.ingest_file(
                file_path=file_path,
                source=source,
                peer_key=peer_key,
                agent_id=agent_id,
                visibility=visibility,
            )
            totals["files_processed"] += 1
            totals["chunks_processed"] += result["chunks_processed"]
            totals["memories_added"] += result["memories_added"]
            totals["edges_created"] += result["edges_created"]

        return totals

    def _chunk_markdown(self, content: str) -> list[str]:
        text = content.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            return []

        lines = text.splitlines(keepends=True)
        header_pattern = re.compile(r"^\s{0,3}#{1,6}\s+\S")
        section_headers: list[str | None] = []
        current_header: str | None = None
        for line in lines:
            stripped = line.strip()
            if header_pattern.match(stripped):
                current_header = stripped
            section_headers.append(current_header)

        chunks: list[str] = []
        start = 0
        total_lines = len(lines)

        while start < total_lines:
            end = start
            char_count = 0
            while end < total_lines:
                line_len = len(lines[end])
                if end > start and char_count + line_len > self.chunk_size_chars:
                    break
                char_count += line_len
                end += 1

            chunk_lines = lines[start:end]
            chunk = "".join(chunk_lines).strip()
            if chunk:
                first_non_empty = ""
                for line in chunk_lines:
                    stripped = line.strip()
                    if stripped:
                        first_non_empty = stripped
                        break

                if not header_pattern.match(first_non_empty):
                    header = section_headers[start]
                    if header and not chunk.startswith(header):
                        chunk = f"{header}\n\n{chunk}"

                chunks.append(chunk)

            if end >= total_lines:
                break

            if self.chunk_overlap_chars == 0:
                start = end
                continue

            overlap_start = end
            overlap_chars = 0
            while overlap_start > start and overlap_chars < self.chunk_overlap_chars:
                overlap_start -= 1
                overlap_chars += len(lines[overlap_start])

            start = overlap_start if overlap_start > start else end

        return chunks

    async def _deduplicate(
        self,
        candidate: dict[str, Any],
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> str:
        if self.dedup_threshold < 0:
            return "new"

        content = str(candidate.get("content", "")).strip()
        if not content:
            return "skip"

        results = await self.store.vector_search(
            content,
            max_results=3,
            peer_key=peer_key,
            agent_id=agent_id,
        )
        if not results:
            return "new"

        top = results[0]
        distance = float(top.get("_distance", 1.0))
        if distance < self.dedup_threshold:
            top_id = str(top.get("id", "")).strip()
            if not top_id:
                return "new"

            existing = await self.store.get(top_id)
            existing_content = str(existing.get("content", "")).strip() if existing else ""
            if len(existing_content) > len(content):
                return "new"
            return f"update:{top_id}"
        return "new"

    async def _link_by_entities(
        self,
        memory_ids: list[str],
        agent_id: str | None = None,
        visibility: str = "private",
    ) -> int:
        mems: list[dict[str, Any]] = []
        for memory_id in memory_ids:
            mem = await self.store.get(memory_id)
            if mem:
                mems.append(mem)

        edges = 0
        seen_pairs: set[tuple[str, str]] = set()

        for i, m1 in enumerate(mems):
            e1 = set(self._normalize_entities(m1.get("entities", [])))
            if not e1:
                continue
            for m2 in mems[i + 1 :]:
                e2 = set(self._normalize_entities(m2.get("entities", [])))
                shared = e1 & e2
                if not shared:
                    continue

                pair = tuple(sorted((m1["id"], m2["id"])))
                if pair in seen_pairs:
                    continue
                seen_pairs.add(pair)

                await self.store.associate(
                    m1["id"],
                    m2["id"],
                    relation_type="related_to",
                    weight=min(1.0, len(shared) * 0.3),
                    provenance="entity_overlap",
                    agent_id=agent_id,
                    visibility=visibility,
                )
                edges += 1

        return edges

    def _parse_response(
        self,
        response: str,
        *,
        source_message_ids: list[str] | None = None,
        source_turn_ids: list[str] | None = None,
        extraction_run_id: str | None = None,
    ) -> list[dict[str, Any]]:
        parsed = self._parse_json_array(response)
        resolved_message_ids = list(source_message_ids or [])
        resolved_turn_ids = list(source_turn_ids or [])
        resolved_run_id = extraction_run_id or str(uuid.uuid4())
        output: list[dict[str, Any]] = []
        valid_types = {
            "fact",
            "preference",
            "decision",
            "identity",
            "event",
            "observation",
            "goal",
            "todo",
        }
        procedural_types = {"fact", "event", "decision"}

        for item in parsed:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue

            if self._is_prompt_contamination(content):
                continue

            memory_type = str(item.get("memory_type", "fact")).strip().lower() or "fact"
            if memory_type not in valid_types:
                memory_type = "fact"

            importance = self._coerce_importance(item.get("importance", 0.5))
            word_count = len(re.findall(r"\b\w+\b", content))
            if word_count < 4 and not (memory_type == "identity" and importance >= 0.8):
                continue

            entities = self._normalize_entities(item.get("entities", []))
            if memory_type in procedural_types and not entities:
                importance = max(0.0, importance - 0.2)

            output.append(
                {
                    "content": content,
                    "memory_type": memory_type,
                    "importance": importance,
                    "entities": entities,
                    "source_message_ids": list(resolved_message_ids),
                    "source_turn_ids": list(resolved_turn_ids),
                    "extraction_run_id": resolved_run_id,
                }
            )

        return output

    def _is_prompt_contamination(self, content: str) -> bool:
        lowered = content.lower()
        if (
            "i am a memory" in lowered
            or "i am an ingestion" in lowered
            or "memory ingestion agent" in lowered
        ):
            return True
        if "parse text into structured" in lowered or "extract memories from" in lowered:
            return True
        if re.match(
            r"^\s*this is a\s+(system|prompt|instruction|template|memory ingestion)",
            lowered,
        ):
            return True
        return False

    def _parse_json_array(self, raw: str) -> list[Any]:
        text = raw.strip()

        fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", text, flags=re.DOTALL)
        if fenced:
            text = fenced.group(1)

        start = text.find("[")
        end = text.rfind("]")
        if start >= 0 and end > start:
            text = text[start : end + 1]

        try:
            data = json.loads(text)
            return data if isinstance(data, list) else []
        except json.JSONDecodeError:
            return []

    def _normalize_entities(self, entities: Any) -> list[str]:
        if not isinstance(entities, list):
            return []
        out: list[str] = []
        for entity in entities:
            value = str(entity).strip()
            if value:
                out.append(value)
        return out

    def _coerce_importance(self, value: Any) -> float:
        try:
            importance = float(value)
        except (TypeError, ValueError):
            importance = 0.5
        return max(0.0, min(1.0, importance))

    def _normalize_strings(self, values: Any) -> list[str]:
        if not isinstance(values, list):
            return []
        out: list[str] = []
        for value in values:
            text = str(value).strip()
            if text:
                out.append(text)
        return out

    def _coerce_optional_str(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None
