"""Query normalizer that uses Claude to rewrite separation requests.

Converts things like "remove everything except the bass" into short literal
noun phrases ("bass guitar low frequency") that CLAP understands well.
"""
from __future__ import annotations
import anthropic

_SYSTEM_PROMPT = """\
You are an audio description expert. Convert a user's audio source separation \
request into a short, literal sound description suitable for an audio-text \
retrieval model trained on AudioSet captions.

Rules:
- Output only the description; no explanation, no punctuation at the end.
- Use 3-10 words maximum.
- Describe the target sound itself, not the action.
- Use concrete nouns and adjectives: "lead vocal", "electric guitar", "kick drum", "ambient pad".
- For negations, describe what to keep: "remove everything except the bass" is converted to "bass guitar low frequency".
- Avoid abstract or emotional language.

Examples:
  "isolate the lead vocal"                          → lead vocal singing voice
  "get rid of the drums"                            → melodic instruments without percussion
  "extract ambient texture"                         → ambient background texture pad
  "remove everything except the bass"               → bass guitar low frequency
  "I want just the piano"                           → piano melody acoustic
  "separate the background from the foreground"     → background ambient texture\
"""


class ClaudeQueryNormalizer:
    """Rewrites queries into short CLAP-friendly descriptions.
    Caches results in memory so the same query never hits the API twice.
    """

    def __init__(self, model: str = "claude-haiku-4-5-20251001", api_key: str | None = None):
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model
        self._cache: dict[str, str] = {}

    def normalize(self, query: str) -> str:
        if query in self._cache:
            return self._cache[query]
        message = self._client.messages.create(
            model=self._model,
            max_tokens=64,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": query}],
        )
        result = message.content[0].text.strip()
        self._cache[query] = result
        return result
