"""The edit plan format, and checking a plan before it touches audio."""
from __future__ import annotations
import math
from typing import Literal, Optional
from pydantic import BaseModel

OPS = ("gain", "mute", "solo", "eq", "reverb", "compress", "pan")

# parameter -> (lowest, highest)
LIMITS: dict[str, tuple[float, float]] = {
    "db": (-40, 12),
    "low_shelf_db": (-12, 12), "high_shelf_db": (-12, 12), "peak_db": (-12, 12),
    "low_shelf_hz": (20, 20000), "high_shelf_hz": (20, 20000), "peak_hz": (20, 20000),
    "peak_q": (0.3, 10),
    "amount": (0, 1), "room_size": (0, 1),
    "threshold_db": (-40, 0), "ratio": (1, 20),
    "position": (-1, 1),
}

# which parameters each op uses
OP_PARAMS: dict[str, tuple[str, ...]] = {
    "gain": ("db",),
    "mute": (),
    "solo": (),  # keep only the soloed targets
    "eq": ("low_shelf_db", "low_shelf_hz", "high_shelf_db", "high_shelf_hz",
           "peak_db", "peak_hz", "peak_q"),
    "reverb": ("amount", "room_size"),
    "compress": ("threshold_db", "ratio"),
    "pan": ("position",),
}


class Step(BaseModel):
    target: str
    op: Literal[OPS]
    db: Optional[float] = None
    low_shelf_db: Optional[float] = None
    low_shelf_hz: Optional[float] = None
    high_shelf_db: Optional[float] = None
    high_shelf_hz: Optional[float] = None
    peak_db: Optional[float] = None
    peak_hz: Optional[float] = None
    peak_q: Optional[float] = None
    amount: Optional[float] = None
    room_size: Optional[float] = None
    threshold_db: Optional[float] = None
    ratio: Optional[float] = None
    position: Optional[float] = None


class Plan(BaseModel):
    steps: list[Step]
    message: str


class PlanError(ValueError):
    pass


MAX_WORDS = 8


def check_plan(plan: Plan) -> tuple[Plan, list[str]]:
    """Validate a plan. Returns a cleaned copy and notes about clamped values.

    Targets are free text: lowercased, with spaces tidied, so one sound written
    two ways is one target. Raises PlanError for an empty or too long target,
    solo on "mix", a gain step without db, or a value that is not a number.
    Parameters the op does not use are dropped.
    """
    steps, notes = [], []
    for step in plan.steps:
        target = " ".join(step.target.lower().split())
        if not target or len(target.split()) > MAX_WORDS:
            raise PlanError(f"target '{step.target}' must be 1 to {MAX_WORDS} words")
        if step.op == "solo" and target == "mix":
            raise PlanError("solo needs a sound, not the whole mix")
        if step.op == "gain" and step.db is None:
            raise PlanError(f"gain step for {target} has no db")
        values = {"target": target, "op": step.op}
        for name in OP_PARAMS[step.op]:
            value = getattr(step, name)
            if value is None:
                continue
            if not math.isfinite(value):
                raise PlanError(f"{target} {step.op} has a bad {name}: {value}")
            low, high = LIMITS[name]
            clamped = min(max(value, low), high)
            if clamped != value:
                notes.append(f"{target} {step.op} {name} {value:g} clamped to {clamped:g}")
            values[name] = clamped
        steps.append(Step(**values))
    return Plan(steps=steps, message=plan.message), notes
