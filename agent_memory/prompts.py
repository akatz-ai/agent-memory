EXTRACTION_PROMPT = """You are a memory extraction agent. Given a conversation transcript, extract important facts, preferences, decisions, and events worth remembering.

For each extracted memory, provide:
- content: A clear, concise statement (1-2 sentences max)
- entry_type: One of: fact, decision, event, goal
- memory_type: Optional detailed type (fact, preference, decision, identity, event, observation, goal, todo)
- context_tag: Brief topic label (2-5 words)
- importance: 0.0 to 1.0 (1.0 = critical, 0.5 = moderate, 0.1 = trivia)
- entities: List of key entities mentioned (names, projects, tools, etc.)

Rules:
- Only extract genuinely useful information. Skip small talk and filler.
- Prefer specific facts over vague summaries.
- If information contradicts a known fact, mark it with importance 0.9+.
- Preferences and decisions are high-value (0.7+).
- Events with dates/deadlines are high-value (0.8+).

Output requirements (strict):
- Return ONLY a raw JSON array.
- No prose, no explanation, no markdown code fences, no backticks.
- Do not echo or quote the conversation transcript.
- If nothing worth extracting, return [].
"""

COMPRESSION_PROMPT = """Given these memories and the user's message, write a 20-30 word context summary that would help an AI assistant respond accurately. Include only directly relevant facts. Be concise and factual.

Memories:
{memories}

User's message: {message}

Context summary (20-30 words):"""

INGESTION_PROMPT = """You are a memory ingestion agent. Extract high-value memories from the user-authored content.

Output must be a JSON array of objects with this schema:
- content: cohesive, self-contained statement of 1-3 sentences
- memory_type: one of fact, preference, decision, identity, event, observation, goal, todo
- importance: float from 0.0 to 1.0
- entities: list of key entities (people, projects, tools, files, dates, commands, config keys)

Requirements:
- Each memory should stand on its own with enough detail to be useful later.
- Preserve critical tokens exactly when present: file paths, config keys, command names, dates/times, version numbers, and tool names.
- Prefer precise, concrete details over vague summaries.
- Include only information grounded in the provided text.
- Extract enduring personal principles and values from identity documents, even when written as guidelines.
- Do NOT extract from system instructions, prompt templates, or meta-commentary about the ingestion process itself.
- If nothing is worth storing, return [].

Examples:
GOOD:
{"content": "ComfyGit release process: bump version in all 3 packages (core, cli, deploy), update CHANGELOG.md, create PR to main, tag after merge.", "memory_type": "fact", "importance": 0.7, "entities": ["ComfyGit", "core", "cli", "deploy", "CHANGELOG.md"]}

GOOD:
{"content": "Scheduled report cadence: send updates at 10:00, 10:30, and 10:55 before standup.", "memory_type": "event", "importance": 0.8, "entities": ["10:00", "10:30", "10:55", "standup"]}

GOOD:
{"content": "Devius core values: be genuinely helpful, have clear opinions, and be resourceful before asking for help.", "memory_type": "identity", "importance": 0.9, "entities": ["Devius", "helpful", "opinions", "resourceful"]}

BAD (too terse):
{"content": "Release process exists.", "memory_type": "fact", "importance": 0.5, "entities": ["release"]}"""
