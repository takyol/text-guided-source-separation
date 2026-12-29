"""Runs a checked plan: separate stems, edit them, remix, edit the mix."""
from __future__ import annotations
from typing import Callable
import torch
from . import ops
from .plan import OP_PARAMS, Plan, Step


def apply_step(x: torch.Tensor, sr: int, step: Step) -> torch.Tensor:
    if step.op == "solo":  # changes what is kept, not the sound
        return x
    kwargs = {n: getattr(step, n) for n in OP_PARAMS[step.op] if getattr(step, n) is not None}
    if step.op in ("gain", "mute", "pan"):
        return getattr(ops, step.op)(x, **kwargs)
    return getattr(ops, step.op)(x, sr, **kwargs)


def run_plan(
    mix: torch.Tensor,
    sr: int,
    plan: Plan,
    separate: Callable[[str, torch.Tensor], torch.Tensor],
    cache: dict[tuple[str, ...], torch.Tensor],
) -> tuple[torch.Tensor, list[str]]:
    """Returns the edited audio and notes for the user.

    separate(text, audio) gives the sound described by text, from audio.
    Targets are separated one after another, each from what the earlier ones
    left, so overlapping targets never share sound. A stem depends on the
    targets before it, so the cache key is the targets up to and including it.
    With a solo step the output is only the soloed stems; otherwise
    out = sum(edited stems) + what is left.
    """
    targets = list(dict.fromkeys(s.target for s in plan.steps if s.target != "mix"))
    residual, stems = mix, {}
    for i, target in enumerate(targets):
        key = tuple(targets[: i + 1])
        if key not in cache:
            cache[key] = separate(target, residual)
        stems[target] = cache[key]
        residual = residual - stems[target]

    edited = {}
    for target, stem in stems.items():
        for step in plan.steps:
            if step.target == target:
                stem = apply_step(stem, sr, step)
        edited[target] = stem
    soloed = {s.target for s in plan.steps if s.op == "solo"}
    if soloed:
        out = sum(edited[t] for t in targets if t in soloed)
    elif targets:
        out = sum(edited.values()) + residual
    else:
        out = mix

    for step in plan.steps:
        if step.target == "mix":
            out = apply_step(out, sr, step)

    notes = []
    peak = out.abs().max().item()
    if peak > 1.0:
        out = out * (0.99 / peak)
        notes.append("output was scaled down to avoid clipping")
    return out, notes
