"""The LLM planner: turns a plain-language request into an edit plan."""
from __future__ import annotations
import json
from .inventory import Inventory
from .plan import LIMITS, OP_PARAMS, Plan

MODEL = "claude-opus-5-5"


def system_prompt() -> str:
    ops = "\n".join(
        f"- {op}: " + (", ".join(f"{p} ({LIMITS[p][0]:g} to {LIMITS[p][1]:g})" for p in params) or "no parameters")
        for op, params in OP_PARAMS.items()
    )
    return f"""You plan edits on a music mix for people who describe what they want in everyday words. The system can pull sounds out of the mix and edit them.

Targets:
- A target is a sound in the mix, written as a short phrase that a text-to-audio model (CLAP) understands: an instrument or voice name with at most one or two qualities, 1 to 8 words. Examples: "distorted electric guitar", "female lead vocal", "drum kit", "acoustic piano", "synth pad", "backing vocals", "bass guitar".
- Turn the user's words into such a phrase ("that screechy guitar solo" becomes "distorted electric guitar").
- The target "mix" means the whole song after the edited sounds are put back together.
- Targets are separated in plan order, each from what the earlier ones left, so put the most specific first ("distorted electric guitar" before "guitars").

Operations, with parameter limits:
{ops}
gain db is required. For eq, unset values mean: low shelf at 250 Hz, high shelf at 6000 Hz, peak Q 1. pan only works on stereo audio.
- solo keeps a sound: with any solo step, the output is only the soloed sounds (after their own steps). Use it for "just the vocals", "give me the bass", "isolate the piano".
- mute removes a sound: use it for "remove the drums", "no vocals", "karaoke version".

How to plan:
- Return a complete plan for the whole request. When the user corrects an earlier result, the new plan replaces the last one, so repeat the steps they still want and change what they asked to change.
- Steps for one target run in order. Use few steps and moderate values unless the user asks for a lot.
- Write a one or two sentence "message" that says what you did, in plain words.
- You get a list of sounds likely in the mix, from CLAP. It is only a hint: use it for vague references ("the lead instrument", "that thing in the background") and to pick a phrase that matches what is in the song. You may target sounds that are not in the list.
- Use "mix" only when the user asks for a change to the whole song.

Common words and settings:
- muddy or boomy: cut low_shelf_db or a peak around 200 to 400 Hz
- warmer: small low shelf boost (2 to 4 dB) or a small high shelf cut
- brighter or crisper: high shelf boost (2 to 4 dB)
- harsh or piercing: peak cut around 3000 to 5000 Hz
- thin: low shelf boost
- further away or in the background: lower gain and some reverb
- closer or upfront: raise gain a little, little or no reverb
- punchier or tighter: compress (threshold -20 to -30 dB, ratio 3 to 6)
- a bit louder or quieter: about 3 dB; a lot: 6 to 10 dB

Example: "make the drums quieter and the guitar warmer":
steps: drum kit gain db -4; electric guitar eq low_shelf_db 3, high_shelf_db -2.

Example: "just the singer, with a little reverb":
steps: lead vocal solo; lead vocal reverb amount 0.2.

Example: "remove the distorted guitar but keep the clean one, and brighten the song":
steps: distorted electric guitar mute; mix eq high_shelf_db 3."""


def user_message(request: str, history: list[tuple[str, Plan]], inventory: Inventory | None) -> str:
    parts = []
    if inventory is not None:
        top = ", ".join(f"{p} ({score:.2f})" for p, score in inventory.top()) or "none"
        parts.append(f"Sounds likely in this mix (CLAP scores, a hint only): {top}")
    for i, (earlier, plan) in enumerate(history, 1):
        parts.append(f"Request {i}: {earlier}\nPlan {i}: {json.dumps(plan.model_dump(exclude_none=True))}")
    parts.append(f"New request: {request}")
    return "\n\n".join(parts)


class Planner:
    def __init__(self, model: str = MODEL, client=None):
        self.model = model
        self._client = client

    @property
    def client(self):
        if self._client is None:
            import anthropic
            self._client = anthropic.Anthropic()
        return self._client

    def plan(self, request: str, history: list[tuple[str, Plan]], inventory: Inventory | None = None) -> Plan | None:
        """A plan for the request, or None if none came back."""
        try:
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=16000,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "medium"},
                system=system_prompt(),
                messages=[{"role": "user", "content": user_message(request, history, inventory)}],
                output_format=Plan,
            )
        except Exception as e:  # API errors, and replies the SDK can't parse
            print(f"warning: planner call failed: {e}")
            return None
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return None
        return response.parsed_output
