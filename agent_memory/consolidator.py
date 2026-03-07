from __future__ import annotations

import json
import re
import time
import uuid
from typing import Any, TypedDict

from loguru import logger

from agent_memory.prompts import EXTRACTION_PROMPT
from agent_memory.protocols import LLMProvider
from agent_memory.store import MemoryGraphStore


class MemoryConsolidator:
    _JSON_ONLY_RETRY_PROMPT = (
        "Your previous response was invalid. Return ONLY a raw JSON array of memory objects. "
        "No prose. No markdown fences. No transcript echo. If nothing is worth extracting, return []."
    )
    _MAX_EXTRACTED_ITEMS = 25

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
        context_messages: list[dict[str, Any]] | None = None,
        existing_memories: list[dict[str, Any]] | None = None,
    ) -> "ExtractionResult":
        source_message_ids, source_turn_ids = self._collect_provenance(messages)
        extraction_run_id = str(uuid.uuid4())
        extraction_messages = self.build_extraction_messages(
            messages,
            context_messages=context_messages,
            existing_memories=existing_memories,
        )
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
        response, usage, finish_reason, duration_ms = await self._complete_extraction(
            messages=extraction_messages,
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
        self._attach_extraction_telemetry(
            result,
            raw_response=response,
            transcript_chars=len(transcript),
            usage=usage,
            duration_ms=duration_ms,
            retry_needed=False,
            retry_usage=None,
            finish_reason=finish_reason,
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
            retry_response, retry_usage, retry_finish_reason, _retry_duration_ms = await self._complete_extraction(
                messages=retry_messages,
                max_tokens=max_tokens,
            )
            retry_result = self._parse_extraction_response(
                retry_response,
                source_message_ids=source_message_ids,
                source_turn_ids=source_turn_ids,
                extraction_run_id=extraction_run_id,
            )
            self._attach_extraction_telemetry(
                retry_result,
                raw_response=retry_response,
                transcript_chars=len(transcript),
                usage=usage,
                duration_ms=duration_ms,
                retry_needed=True,
                retry_usage=retry_usage,
                finish_reason=retry_finish_reason,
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

    async def _complete_extraction(
        self,
        *,
        messages: list[dict[str, Any]],
        max_tokens: int,
    ) -> tuple[str, dict[str, int] | None, str, int]:
        complete_with_usage = getattr(self.llm, "complete_with_usage", None)
        started = time.monotonic()
        if callable(complete_with_usage):
            completion = await complete_with_usage(
                messages=messages,
                model=self.model,
                temperature=0.0,
                max_tokens=max_tokens,
            )
            duration_ms = int((time.monotonic() - started) * 1000)
            return (
                str(getattr(completion, "content", "") or ""),
                self._normalize_usage(getattr(completion, "usage", None)),
                str(getattr(completion, "finish_reason", "") or "unknown"),
                duration_ms,
            )

        response = await self.llm.complete(
            messages=messages,
            model=self.model,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        duration_ms = int((time.monotonic() - started) * 1000)
        return str(response or ""), None, "unknown", duration_ms

    def _attach_extraction_telemetry(
        self,
        result: "ExtractionResult",
        *,
        raw_response: str,
        transcript_chars: int,
        usage: dict[str, int] | None,
        duration_ms: int,
        retry_needed: bool,
        retry_usage: dict[str, int] | None,
        finish_reason: str,
    ) -> None:
        result["_raw_response"] = raw_response
        result["_transcript_chars"] = transcript_chars
        result["_llm_usage"] = usage
        result["_llm_duration_ms"] = duration_ms
        result["_retry_needed"] = retry_needed
        result["_retry_llm_usage"] = retry_usage
        result["_finish_reason"] = finish_reason or "unknown"
        result.setdefault("_items_before_cap", 0)

    @staticmethod
    def _normalize_usage(usage: Any) -> dict[str, int] | None:
        if not isinstance(usage, dict):
            return None
        normalized: dict[str, int] = {}
        for key, value in usage.items():
            try:
                normalized[str(key)] = int(value)
            except (TypeError, ValueError):
                continue
        return normalized or None

    def build_extraction_messages(
        self,
        messages: list[dict[str, Any]],
        context_messages: list[dict[str, Any]] | None = None,
        existing_memories: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Build extraction prompt messages for transcript processing."""
        parts = ["<transcript>"]

        if context_messages:
            context_transcript = self.format_transcript(context_messages)
            parts.append(f"<context_section>\n{context_transcript}\n</context_section>")

        extraction_transcript = self.format_transcript(messages)
        parts.append(f"<extraction_section>\n{extraction_transcript}\n</extraction_section>")
        parts.append("</transcript>")

        if existing_memories:
            mem_lines = []
            for i, mem in enumerate(existing_memories, 1):
                content = str(mem.get("content", "")).strip()
                mtype = str(mem.get("memory_type", "unknown")).strip() or "unknown"
                importance = self._coerce_importance(mem.get("importance", 0.5))
                mem_lines.append(f"  {i}. [{mtype}, importance={importance}] {content}")
            parts.append(f"<existing_memories>\n" + "\n".join(mem_lines) + "\n</existing_memories>")
        else:
            parts.append("<existing_memories>None</existing_memories>")

        parts.append("\nExtract memories from <extraction_section> only. Output JSON array:")

        return [
            {"role": "system", "content": EXTRACTION_PROMPT},
            {"role": "user", "content": "\n\n".join(parts)},
        ]

    def format_transcript(self, messages: list[dict[str, Any]]) -> str:
        """Format chat messages into a plain text transcript."""
        lines = []
        for msg in messages:
            formatted = self.format_message_for_transcript(msg)
            if formatted.strip():
                lines.append(formatted)
        return "\n\n".join(lines)

    def format_message_for_transcript(self, msg: dict[str, Any]) -> str:
        """Format a single message for the extraction transcript."""
        role = str(msg.get("role", "unknown"))
        content = msg.get("content", "")

        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text", "")
                    if text:
                        parts.append(str(text))
            content = " ".join(parts)
        elif not isinstance(content, str):
            content = str(content or "")

        if role == "tool":
            return ""

        if role == "assistant" and msg.get("tool_calls"):
            if content and content.strip():
                return f"[assistant]: {content}"
            return ""

        return f"[{role}]: {content}"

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
        visibility: str = "global",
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
        visibility: str = "global",
        source: str = "consolidation",
    ) -> dict[str, Any]:
        added = 0
        updated = 0
        superseded = 0
        skipped = 0
        explicit_edges_created = 0
        new_or_updated_ids: list[str] = []
        indexed_items: list[dict[str, Any]] = []

        for candidate in extracted:
            content = candidate.get("content", "").strip()
            if not content:
                skipped += 1
                continue

            action_name = self._coerce_action(candidate.get("action"))
            memory_type = str(candidate.get("memory_type", "fact")).strip() or "fact"
            importance = self._coerce_importance(candidate.get("importance", 0.5))
            candidate_visibility = self._resolve_visibility(
                scope=candidate.get("scope"),
                default_visibility=visibility,
                agent_id=agent_id,
            )

            if action_name == "supersede":
                superseded_id = await self._find_superseded_memory_id(
                    candidate,
                    peer_key=peer_key,
                    agent_id=agent_id,
                )
                if superseded_id:
                    await self.store.forget(superseded_id, reason="superseded")
                    memory_id = await self.store.save(
                        content=content,
                        memory_type=memory_type,
                        importance=importance,
                        source=source,
                        source_session=source_session,
                        context_tag=self._coerce_context_tag(candidate.get("context_tag")),
                        source_message_ids=self._normalize_strings(candidate.get("source_message_ids")),
                        source_turn_ids=self._normalize_strings(candidate.get("source_turn_ids")),
                        extraction_run_id=self._coerce_optional_str(candidate.get("extraction_run_id")),
                        peer_key=peer_key,
                        agent_id=agent_id,
                        visibility=candidate_visibility,
                        entities=self._normalize_entities(candidate.get("entities", [])),
                    )
                    edge_id = await self.store.associate(
                        source_id=memory_id,
                        target_id=superseded_id,
                        relation_type="supersedes",
                        weight=1.0,
                        provenance="memory_extraction",
                        agent_id=agent_id,
                        visibility=candidate_visibility,
                    )
                    added += 1
                    superseded += 1
                    explicit_edges_created += 1
                    new_or_updated_ids.append(memory_id)
                    indexed_items.append(
                        {
                            "memory_id": memory_id,
                            "content": content,
                            "action": "supersede",
                            "type": memory_type,
                            "importance": importance,
                            "superseded_memory_id": superseded_id,
                            "edge_id": edge_id,
                        }
                    )
                    continue

                logger.warning(
                    "Supersede extraction could not resolve target memory; falling back to add | peer={} content={}",
                    peer_key,
                    content[:200],
                )

            action = await self._deduplicate(candidate, peer_key=peer_key, agent_id=agent_id)
            if action == "skip":
                skipped += 1
                continue

            if action.startswith("update:"):
                existing_id = action.split(":", 1)[1]
                ok = await self.store.update(
                    existing_id,
                    content=content,
                    importance=importance,
                    memory_type=memory_type,
                    source_message_ids=self._normalize_strings(candidate.get("source_message_ids")),
                    source_turn_ids=self._normalize_strings(candidate.get("source_turn_ids")),
                    extraction_run_id=self._coerce_optional_str(candidate.get("extraction_run_id")),
                )
                if ok:
                    updated += 1
                    new_or_updated_ids.append(existing_id)
                    indexed_items.append(
                        {
                            "memory_id": existing_id,
                            "content": content,
                            "action": "reinforce",
                            "type": memory_type,
                            "importance": importance,
                        }
                    )
                else:
                    skipped += 1
            else:
                memory_id = await self.store.save(
                    content=content,
                    memory_type=memory_type,
                    importance=importance,
                    source=source,
                    source_session=source_session,
                    context_tag=self._coerce_context_tag(candidate.get("context_tag")),
                    source_message_ids=self._normalize_strings(candidate.get("source_message_ids")),
                    source_turn_ids=self._normalize_strings(candidate.get("source_turn_ids")),
                    extraction_run_id=self._coerce_optional_str(candidate.get("extraction_run_id")),
                    peer_key=peer_key,
                    agent_id=agent_id,
                    visibility=candidate_visibility,
                    entities=self._normalize_entities(candidate.get("entities", [])),
                )
                added += 1
                new_or_updated_ids.append(memory_id)
                indexed_items.append(
                    {
                        "memory_id": memory_id,
                        "content": content,
                        "action": "add",
                        "type": memory_type,
                        "importance": importance,
                    }
                )

        entity_edges_created = await self._create_entity_edges(
            new_or_updated_ids,
            agent_id=agent_id,
            visibility=visibility,
        )
        return {
            "added": added,
            "updated": updated,
            "edges_created": explicit_edges_created + entity_edges_created,
            "superseded": superseded,
            "skipped": skipped,
            "indexed_items": indexed_items,
        }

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
        visibility: str = "global",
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
        cleaned_response = self._strip_markdown_fences(response)
        parsed = self._parse_json_array(cleaned_response)
        if not parsed["ok"]:
            return {
                "ok": False,
                "items": [],
                "error": parsed["error"],
                "_raw_response": "",
                "_transcript_chars": 0,
                "_llm_usage": None,
                "_llm_duration_ms": 0,
                "_retry_needed": False,
                "_retry_llm_usage": None,
                "_finish_reason": "unknown",
                "_items_before_cap": 0,
            }
        resolved_message_ids = list(source_message_ids or [])
        resolved_turn_ids = list(source_turn_ids or [])
        resolved_run_id = extraction_run_id or str(uuid.uuid4())
        output: list[dict[str, Any]] = []
        items_before_cap = len(parsed["items"])
        parsed_items = parsed["items"]
        if len(parsed_items) > self._MAX_EXTRACTED_ITEMS:
            logger.warning(
                "Extraction returned {} items; truncating to {}",
                len(parsed_items),
                self._MAX_EXTRACTED_ITEMS,
            )
            parsed_items = parsed_items[: self._MAX_EXTRACTED_ITEMS]
        for item in parsed_items:
            if not isinstance(item, dict):
                continue
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            memory_type = self._coerce_memory_type(
                item.get("type", item.get("memory_type", item.get("entry_type", "fact")))
            )
            output.append(
                {
                    "content": content,
                    "entry_type": self._coerce_entry_type(
                        item.get("entry_type", item.get("type", item.get("memory_type")))
                    ),
                    "memory_type": memory_type,
                    "importance": self._coerce_importance(item.get("importance", 0.5)),
                    "context_tag": self._coerce_context_tag(item.get("context_tag")),
                    "entities": self._normalize_entities(item.get("entities", [])),
                    "action": self._coerce_action(item.get("action")),
                    "scope": self._coerce_scope(item.get("scope")),
                    "decay": self._coerce_decay(item.get("decay")),
                    "supersedes_content": self._coerce_optional_str(item.get("supersedes_content")),
                    "source_message_ids": list(resolved_message_ids),
                    "source_turn_ids": list(resolved_turn_ids),
                    "extraction_run_id": resolved_run_id,
                }
            )
        return {
            "ok": True,
            "items": output,
            "error": None,
            "_raw_response": "",
            "_transcript_chars": 0,
            "_llm_usage": None,
            "_llm_duration_ms": 0,
            "_retry_needed": False,
            "_retry_llm_usage": None,
            "_finish_reason": "unknown",
            "_items_before_cap": items_before_cap,
        }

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
        if text in {"fact", "decision", "preference", "goal", "event", "procedure"}:
            return text
        mapped = {
            "identity": "fact",
            "observation": "event",
            "todo": "goal",
        }
        return mapped.get(text, "fact")

    def _coerce_entry_type(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"fact", "decision", "preference", "goal", "event", "procedure"}:
            return text
        mapped = {
            "preference": "fact",
            "identity": "fact",
            "observation": "event",
            "todo": "goal",
        }
        return mapped.get(text, "fact")

    def _coerce_action(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"add", "supersede"}:
            return text
        return "add"

    def _coerce_scope(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"shared", "agent"}:
            return text
        return "shared"

    def _coerce_decay(self, value: Any) -> str:
        text = str(value or "").strip().lower()
        if text in {"sticky", "normal", "ephemeral"}:
            return text
        return "normal"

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

    def _strip_markdown_fences(self, text: str) -> str:
        candidate = (text or "").strip()
        if not candidate.startswith("```"):
            return candidate
        lines = candidate.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip()
        return "\n".join(lines[1:]).strip()

    def _resolve_visibility(
        self,
        *,
        scope: Any,
        default_visibility: str,
        agent_id: str | None,
    ) -> str:
        resolved_scope = self._coerce_scope(scope)
        if resolved_scope == "shared" and agent_id:
            return "global"
        if resolved_scope == "agent" and agent_id:
            return "private"
        return default_visibility

    async def _find_superseded_memory_id(
        self,
        candidate: dict[str, Any],
        *,
        peer_key: str | None = None,
        agent_id: str | None = None,
    ) -> str | None:
        supersedes_content = self._coerce_optional_str(candidate.get("supersedes_content"))
        if not supersedes_content:
            return None

        matches = await self.store.vector_search(
            supersedes_content,
            max_results=5,
            peer_key=peer_key,
            agent_id=agent_id,
        )
        if not matches:
            return None
        return self._coerce_optional_str(matches[0].get("id"))


class JsonArrayParseResult(TypedDict):
    ok: bool
    items: list[Any]
    error: str | None


class ExtractionResult(TypedDict):
    ok: bool
    items: list[dict[str, Any]]
    error: str | None
    _raw_response: str
    _transcript_chars: int
    _llm_usage: dict[str, int] | None
    _llm_duration_ms: int
    _retry_needed: bool
    _retry_llm_usage: dict[str, int] | None
    _finish_reason: str
    _items_before_cap: int
