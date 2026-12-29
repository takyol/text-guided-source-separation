#!/usr/bin/env python3
"""Edit a song with plain-language requests.

Usage:
    python edit.py --audio mix.wav --checkpoint model.pt --out-dir runs/song1
    python edit.py --audio mix.wav --checkpoint model.pt --out-dir runs/song1 --request "quieter drums"
    python edit.py --replay runs/song1/session.json [--version N]   # no API needed

In the interactive prompt, anything you type is a request or a correction:
edits ("light reverb on the vocals", "brighter mix") or getting sounds out
("just the bass", "remove the drums").
Commands: :accept :undo :version N :show :inventory :stems :quit
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from text_sep.edit.plan import PlanError
from text_sep.edit.session import Session
from text_sep.utils.audio_io import save_audio

HELP = "Commands: :accept :undo :version N :show :inventory :stems :quit. Anything else is a request."


def handle(line: str, session: Session, planner) -> tuple[str, bool]:
    """Run one line of input. Returns the text to print and whether to exit."""
    line = line.strip()
    current = f"v{session.current}" if session.current else "no version yet"
    if not line:
        return HELP, False
    if line == ":quit":
        session.quit()
        return "Stopped without accepting.", True
    if line == ":accept":
        if not session.current:
            return "Nothing to accept yet.", False
        session.accept()
        return f"Accepted v{session.current}: {session.versions[session.current - 1].output}", True
    if line == ":undo":
        return (f"Current version is v{session.current}." if session.undo()
                else f"Can't go back; on {current}."), False
    if line.startswith(":version"):
        arg = line.split()[1] if len(line.split()) > 1 else ""
        if arg.isdigit() and session.set_version(int(arg)):
            return f"Current version is v{session.current}.", False
        return f"No version '{arg}'; there are {len(session.versions)}. Still on {current}.", False
    if line == ":show":
        if not session.current:
            return "No plan yet.", False
        return json.dumps(session.versions[session.current - 1].plan.model_dump(exclude_none=True), indent=1), False
    if line == ":inventory":
        if session.inventory is None:
            return "No instrument check for this session.", False
        return "\n".join(f"{p:32s} {score:.2f}" for p, score in session.inventory.top()), False
    if line == ":stems":
        plan = session.versions[session.current - 1].plan if session.current else None
        targets = list(dict.fromkeys(s.target for s in plan.steps if s.target != "mix")) if plan else []
        if not targets:
            return "No sounds separated in this version.", False
        paths = []
        for i, target in enumerate(targets):  # the cache key is the targets up to this one
            path = session.out_dir / f"stem_{target.replace(' ', '_')}.wav"
            save_audio(session.cache[tuple(targets[: i + 1])], path, session.sr)
            paths.append(str(path))
        return "Wrote " + ", ".join(paths), False
    if line.startswith(":"):
        return HELP, False

    plan = planner.plan(line, session.history(), session.inventory)
    if plan is None:
        return f"No plan came back; still on {current}.", False
    try:
        version = session.add(line, plan)
    except PlanError as e:
        return f"The plan was not usable ({e}); still on {current}.", False
    except Exception as e:  # e.g. out of memory while separating
        return f"The edit failed ({e}); still on {current}.", False
    text = f"v{session.current}: {plan.message}  -> {version.output}"
    if version.notes:
        text += "\n  note: " + "\n  note: ".join(version.notes)
    return text, False


def model_vocabulary(model) -> list[str]:
    """Phrases for the inventory: the checkpoint's vocabulary, or its label phrases."""
    from text_sep.labels import LABELS
    return list(model.vocabulary) or [LABELS[l] for l in model.labels if l in LABELS]


def _separator(pipeline):
    return lambda text, audio: pipeline.separate(audio, text)


def replay(args) -> None:
    from text_sep.edit.executor import run_plan
    from text_sep.edit.session import check_hashes, replay_plan
    from text_sep.model.checkpoint import load_checkpoint
    from text_sep.model.pipeline import SeparationPipeline
    from text_sep.text.clap_encoder import CLAPTextEncoder
    from text_sep.utils.audio_io import load_audio

    data = json.loads(args.replay.read_text())
    check_hashes(data)
    n, plan = replay_plan(data, args.version)
    model = load_checkpoint(data["checkpoint"]["path"], args.device)
    pipeline = SeparationPipeline(model, CLAPTextEncoder(args.clap_ckpt, args.device),
                                  device=args.device, shifts=0)
    mix, sr = load_audio(data["input"]["path"], model.samplerate)
    out, notes = run_plan(mix, sr, plan, _separator(pipeline), {})
    path = args.replay.parent / f"replay_v{n}.wav"
    save_audio(out, path, sr)
    print(f"Replayed v{n} -> {path}")
    for note in notes:
        print(f"  note: {note}")


def main():
    parser = argparse.ArgumentParser(description="Edit a song with plain-language requests")
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--request", help="run one request and exit")
    parser.add_argument("--replay", type=Path, help="session.json to replay (no API)")
    parser.add_argument("--version", type=int, help="version to replay")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default="claude-opus-5-5", help="Claude model for planning")
    parser.add_argument("--clap-ckpt", type=Path)
    args = parser.parse_args()

    if args.replay:
        from text_sep.edit.session import ReplayError
        try:
            return replay(args)
        except (ReplayError, PlanError) as e:
            raise SystemExit(f"Can't replay: {e}")
    if not (args.audio and args.checkpoint and args.out_dir):
        parser.error("--audio, --checkpoint and --out-dir are required (or use --replay)")
    if (args.out_dir / "session.json").exists():
        raise SystemExit(f"{args.out_dir} already has a session; pick another --out-dir.")

    from text_sep.edit.inventory import compute_inventory
    from text_sep.edit.planner import Planner
    from text_sep.model.checkpoint import load_checkpoint
    from text_sep.model.pipeline import SeparationPipeline
    from text_sep.text.clap_encoder import CLAPTextEncoder
    from text_sep.utils.audio_io import load_audio

    model = load_checkpoint(args.checkpoint, args.device)
    encoder = CLAPTextEncoder(args.clap_ckpt, args.device)
    pipeline = SeparationPipeline(model, encoder, device=args.device, shifts=0)
    mix, sr = load_audio(args.audio, model.samplerate)
    print("Checking which instruments are in the mix ...")
    inventory = compute_inventory(mix, sr, encoder, model_vocabulary(model))
    print("Likely sounds: " + ", ".join(p for p, _ in inventory.top()))
    session = Session(args.audio, args.checkpoint, args.out_dir, mix, sr, _separator(pipeline), inventory)
    planner = Planner(model=args.model)

    if args.request:
        text, _ = handle(args.request, session, planner)
        print(text)
        return
    print(HELP)
    while True:
        try:
            line = input("> ")
        except (EOFError, KeyboardInterrupt):
            session.quit()
            print()
            break
        text, done = handle(line, session, planner)
        print("  " + text.replace("\n", "\n  "))
        if done:
            break


if __name__ == "__main__":
    main()
