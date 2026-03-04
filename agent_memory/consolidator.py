from __future__ import annotations

import json
import re
import uuid
from typing import Any, TypedDict

from loguru import logger

from agent_memory.content import content_to_text
from agent_memory.prompts import EXTRACTION_PROMPT
from agent_memory.protocols import LLMProvider
from agent_memory.store import MemoryGraphStore


class MemoryConsolidator:
    _JSON_ONLY_RETRY_PROMPT = (
        "Your previous response was invalid. Return ONLY a raw JSON array of memory objects. "
        "No prose. No markdown fences. No transcript echo. If nothing is worth extracting, return []."
    )

    def __init__(
        self,
        store: MemoryGraphStore,
        llm: LLMProvider,
        model: str,
        dedup_threshold: float = 0.3,
        extraction_max_tokens: int = 4096,
    ):
        self.store = store
        self.llm = llm
        self.model = model
        self.dedup_threshold = dedup_threshold
        self.extraction_max_tokens = max(256, int(extraction_max_tokens))

    async def extract_from_messages(
        self,
        messages: list[dict[str, Any]],
        peer_key: str | None = None,
    ) -> "ExtractionResult":
        source_message_ids, source_turn_ids = self._collect_provenance(messages)
        extraction_run_id = str(uuid.uuid4())
        extraction_messages = self.build_extraction_messages(messages)
        transcript = str(extraction_messages[-1].get("content", "")) if extraction_messages else ""
        max_tokens = self.get_extraction_max_tokens(messages)
        logger.debug(
            "Extraction: {} messages, transcript={} chars (~{} tokens), model={}, peer={}",
            len(messages),
            len(transcript),
            len(transcript) // 4,
            self.model,
            peer_key,
        )
        response = await self.llm.complete(
            messages=extraction_messages,
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        logger.debug(
            "Extraction LLM response ({} chars): {}",
            len(response),
            response[:500] if response else "(empty)",
        )
        result = self._parse_extraction_response(
            response,
            source_message_ids=source_message_ids,
            source_turn_ids=source_turn_ids,
            extraction_run_id=extraction_run_id,
        )
        if not result["ok"]:
            logger.warning(
                "Extraction parse failed, retrying once with strict JSON-only follow-up: {}",
                result.get("error"),
            )
            retry_messages = [
                *extraction_messages,
                {"role": "assistant", "content": response},
                {"role": "user", "content": self._JSON_ONLY_RETRY_PROMPT},
            ]
            retry_response = await self.llm.complete(
                messages=retry_messages,
                model=self.model,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            retry_result = self._parse_extraction_response(
                retry_response,
                source_message_ids=source_message_ids,
                source_turn_ids=source_turn_ids,
                extraction_run_id=extraction_run_id,
            )
            if retry_result["ok"]:
                logger.info("Extraction retry succeeded for {} messages", len(messages))
            else:
                logger.warning(
                    "Extraction retry failed: {}",
                    retry_result.get("error"),
                )
            result = retry_result
            response = retry_response

        # Attach debug telemetry for compaction dashboard visibility
        result["_raw_response"] = response
        result["_transcript_chars"] = len(transcript)
        if result["ok"]:
            logger.info(
                "Extraction succeeded: {} items extracted from {} messages",
                len(result["items"]),
                len(messages),
            )
        else:
            logger.warning(
                "Extraction failed: {} | raw response (first 300 chars): {}",
                result.get("error", "unknown"),
                repr(response[:300]) if response else "(empty)",
            )
        return result

    def build_extraction_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Build extraction prompt messages for transcript processing."""
        transcript = self.format_transcript(messages)
        return [
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": transcript},
        ]

    def format_transcript(self, messages: list[dict[str, Any]]) -> str:
        """Format chat messages into a plain text transcript."""
        lines = []
        for msg in messages:
            role = msg.get("role", "unknown")
            content = content_to_text(msg.get("content", ""))
            lines.append(f"[{role}]: {content}")
        return "\n".join(lines)

    def get_extraction_max_tokens(self, messages: list[dict[str, Any]] | None = None) -> int:
        """Resolve extraction output budget, scaled by message count and capped."""
        message_count = len(messages or [])
        scaled = 768 + (message_count * 48)
        minimum = min(self.extraction_max_tokens, 512)
        return max(minimum, min(self.extraction_max_tokens, scaled))

    async def consolidate_session(
        self,
        messages: list[dict[str, Any]],
        peer_key: str | None = None,
        source_session: str | None = None,
        agent_id: str | None = None,
        visibility: str = "private",
    ) -> dict[str, int]:
        extraction = await self.extract_from_messages(messages=messages, peer_key=peer_key)
        if not extraction["ok"]:
            return {"added": 0, "updated": 0, "edges_created": 0}
        return await self.index_extracted(
            extracted=extraction["items"],
            peer_key=peer_key,
            source_session=source_session,
            agent_id=agent_id,
            visibility=visibility,
        )

    async def index_extracted(
        self,
        extracted: list[dict[str, Any]],
        peer_key: str | None = None,
        source_session: str | None = None,
        agent_id: str | None = None,
        visibility: str = "private",
        source: str = "consolidation",
    ) -> dict[str, int]:
        added = 0
        updated = 0
        new_or_updated_ids: list[str] = []

        for candidate in extracted:
            content = candidate.get("content", "").strip()
            if not content:
                continue

            action = await self._deduplicate(candidate, peer_key=peer_key, agent_id=agent_id)
            if action == "skip":
                continue

            if action.startswith("update:"):
                existing_id = action.split(":", 1)[1]
                ok = await self.store.update(
                    existing_id,
                    content=content,
                    importance=self._coerce_importance(candidate.get("importance", 0.5)),
                    memory_type=candidate.get("memory_type", "fact"),
                    source_message_ids=self._normalize_strings(candidate.get("source_message_ids")),
                    source_turn_ids=self._normalize_strings(candidate.get("source_turn_ids")),
                    extraction_run_id=self._coerce_optional_str(candidate.get("extraction_run_id")),
                )
                if ok:
                    updated += 1
                    new_or_updated_ids.append(existing_id)
            else:
                memory_id = await self.store.save(
                    content=content,
                    memory_type=candidate.get("memory_type", "fact"),
                    importance=self._coerce_importance(candidate.get("importance", 0.5)),
                    source=source,
                    source_session=source_session,
                    context_tag=self._coerce_context_tag(candidate.get("context_tag")),
                    source_message_ids=self._normalize_strings(candidate.get("source_message_ids")),
                    source_turn_ids=self._normalize_strings(candidate.get("source_turn_ids")),
                    extraction_run_id=self._coerce_optional_str(candidate.get("extraction_run_id")),
                    peer_key=peer_key,
                    agent_id=agent_id,
                    visibility=visibility,
                    entities=self._normalize_entities(candidate.get("entities", [])),
                )
                added += 1
                new_or_updated_ids.append(memory_id)

        edges_created = await self._create_entity_edges(
            new_or_updated_ids,
            agent_id=agent_id,
            visibility=visibility,
        )
        return {"added": added, "updated": updated, "edges_created": edges_created}

    async def _deduplicate(
        self,
        candidate: dict[str, Any],
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> str:
        content = candidate.get("content", "").strip()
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
            return f"update:{top['id']}"
        return "new"

    async def _create_entity_edges(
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
                    source_id=m1["id"],
                    target_id=m2["id"],
                    relation_type="related_to",
                    weight=min(1.0, len(shared) * 0.3),
                    provenance="entity_overlap",
                    agent_id=agent_id,
                    visibility=visibility,
                )
                edges += 1

        return edges

    def _format_transcript(self, messages: list[dict[str, Any]]) -> str:
        """Backwards-compatible alias for format_transcript()."""
        return self.format_transcript(messages)

    def _parse_extraction_response(
        self,
        response: str,
        *,
        source_message_ids: list[str] | None = None,
        source_turn_ids: list[str] | None = None,
        extraction_run_id: str | None = None,
    ) -> "ExtractionResult":
        parsed = self._parse_json_array(response)
        if not parsed["ok"]:
            return {"ok": False, "items": [], "error": parsed["error"]}
        resolved_message_ids = list(source_message_ids or [])
        resolved_turn_ids = list(source_turn_ids or [])
        resolved_run_id = extraction_run_id or str(uuid.uuid4())
        output: list[dict[str, Any]] = []
        for item in parsed["items"]:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            output.append(
                {
                    "content": content,
                    "entry_type": self._coerce_entry_type(item.get("entry_type", item.get("memory_type"))),
                    "memory_type": self._coerce_memory_type(
                        item.get("memory_type", item.get("entry_type", "fact"))
                    ),
                    "importance": self._coerce_importance(item.get("importance", 0.5)),
                    "context_tag": self._coerce_context_tag(item.get("context_tag")),
                    "entities": self._normalize_entities(item.get("entities", [])),
                    "source_message_ids": list(resolved_message_ids),
                    "source_turn_ids": list(resolved_turn_ids),
                    "extraction_run_id": resolved_run_id,
                }
            )
        return {"ok": True, "items": output, "error": None}

    def _collect_provenance(self, messages: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        source_message_ids: list[str] = []
        source_turn_ids: list[str] = []
        seen_message_ids: set[str] = set()
        seen_turn_ids: set[str] = set()
        turn_counter = 0

        for idx, msg in enumerate(messages):
            if str(msg.get("role") or "").lower() == "user":
                turn_counter += 1
            turn_id = self._coerce_optional_str(msg.get("turn_id")) or f"turn-{max(turn_counter, 1)}"
            if turn_id not in seen_turn_ids:
                source_turn_ids.append(turn_id)
                seen_turn_ids.add(turn_id)

            message_id = (
                self._coerce_optional_str(msg.get("message_id"))
                or self._coerce_optional_str(msg.get("id"))
                or f"msg-{idx}"
            )
            if message_id not in seen_message_ids:
                source_message_ids.append(message_id)
                seen_message_ids.add(message_id)

        return source_message_ids, source_turn_ids

    def _parse_json_array(self, raw: str) -> "JsonArrayParseResult":
        raw_text = (raw or "").strip()
        if not raw_text:
            return {"ok": False, "items": [], "error": "empty response"}

        decoder = json.JSONDecoder()
        candidates: list[str] = [raw_text]
        fenced_blocks = re.findall(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text, flags=re.IGNORECASE)
        candidates.extend(block.strip() for block in fenced_blocks if block.strip())

        errors: list[str] = []
        seen: set[str] = set()
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)

            direct = self._decode_json_array(candidate)
            if direct is not None:
                return {"ok": True, "items": direct, "error": None}

            scanned = self._scan_for_json_array(candidate, decoder)
            if scanned is not None:
                return {"ok": True, "items": scanned, "error": None}
            errors.append(f"no array found in candidate({len(candidate)} chars)")

        logger.warning(
            "JSON array parse failed | raw ({} chars): {} | errors: {}",
            len(raw_text),
            repr(raw_text[:200]),
            "; ".join(errors) if errors else "none",
        )
        return {"ok": False, "items": [], "error": "could not decode JSON array from response"}

    def _decode_json_array(self, text: str) -> list[Any] | None:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return None
        if not self._is_valid_extraction_array(parsed):
            return None
        return parsed

    def _scan_for_json_array(self, text: str, decoder: json.JSONDecoder) -> list[Any] | None:
        for idx, char in enumerate(text):
            if char != "[":
                continue
            try:
                parsed, _ = decoder.raw_decode(text[idx:])
            except json.JSONDecodeError:
                continue
            if self._is_valid_extraction_array(parsed):
                return parsed
        return None

    def _is_valid_extraction_array(self, value: Any) -> bool:
        if not isinstance(value, list):
            return False
        if not value:
            return True
        return all(isinstance(item, dict) for item in value)

    def _normalize_entities(self, entities: Any) -> list[str]:
        if not isinstance(entities, list):
            return []
        out: list[str] = []
        for entity in entities:
            text = str(entity).strip()
            if text:
                out.append(text)
        return out

    def _normalize_strings(self, values: Any) -> list[str]:
        if not isinstance(values, list):
            return []
        out: list[str] = []
        for value in values:
            text = str(value).strip()
            if text:
                out.append(text)
        return out

    def _coerce_importance(self, value: Any) -> float:
        try:
            importance = float(value)
        except (TypeError, ValueError):
            importance = 0.5
        return max(0.0, min(1.0, importance))

    def _coerce_memory_type(self, value: Any) -> str:
        text = str(value or "fact").strip().lower()
        return text or "fact"

    def _coerce_entry_type(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"fact", "decision", "event", "goal"}:
            return text
        mapped = {
            "preference": "fact",
            "identity": "fact",
            "observation": "event",
            "todo": "goal",
        }
        return mapped.get(text, "fact")

    def _coerce_context_tag(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    def _coerce_optional_str(self, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None


class JsonArrayParseResult(TypedDict):
    ok: bool
    items: list[Any]
    error: str | None


class ExtractionResult(TypedDict):
    ok: bool
    items: list[dict[str, Any]]
    error: str | None
