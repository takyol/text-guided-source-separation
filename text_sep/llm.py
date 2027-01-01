"""One call to Claude or Gemini with a structured (pydantic) reply.

The model name picks the provider: names starting with "gemini" use the
Gemini API (GEMINI_API_KEY), all others the Claude API (ANTHROPIC_API_KEY).
"""
from __future__ import annotations


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def make_client(model: str):
    if is_gemini(model):
        from google import genai
        return genai.Client()
    import anthropic
    return anthropic.Anthropic()


def ask(client, model: str, system: str, content: str, schema):
    """The reply as a schema instance, or None (with a warning) when none came back."""
    try:
        if is_gemini(model):
            reply = client.interactions.create(
                model=model,
                system_instruction=system,
                input=content,
                response_format={"type": "text", "mime_type": "application/json",
                                 "schema": schema.model_json_schema()},
            )
            if not reply.output_text:
                print("warning: no reply")
                return None
            return schema.model_validate_json(reply.output_text)
        reply = client.beta.messages.parse(
            model=model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"effort": "medium"},
            system=system,
            messages=[{"role": "user", "content": content}],
            output_format=schema,
        )
    except Exception as e:  # API errors, and replies that don't match the schema
        print(f"warning: no reply: {e}")
        return None
    if reply.stop_reason == "refusal" or reply.parsed_output is None:
        print("warning: no reply")
        return None
    return reply.parsed_output
