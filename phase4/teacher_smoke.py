from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TEACHER_VERSION = "guitar-teacher-qwen-v0.1"

DECISIONS = ["keep", "sustain", "repluck", "merge", "reject"]
ROLES = ["bass", "chord_tone", "melody", "double_stop", "harmonic_partial", "noise", "uncertain"]
ARTICULATIONS = ["pluck", "strum", "sustain", "legato", "mute", "none"]
REASONS = [
    "attack_supported",
    "presence_supported",
    "same_pitch_no_new_attack",
    "harmonic_or_octave_partial",
    "duplicate_pitch_class",
    "implausible_voicing",
    "voice_leading",
    "tempo_consistent",
    "tempo_inconsistent",
    "fretboard_plausibility",
    "low_evidence",
    "other",
]

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["teacher_version", "window_id", "gesture", "events", "summary", "confidence"],
    "properties": {
        "teacher_version": {"type": "string"},
        "window_id": {"type": "string"},
        "gesture": {
            "type": "string",
            "enum": ["lead", "chordal", "arpeggio", "mixed", "repeated_note", "uncertain"],
        },
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "event_id",
                    "decision",
                    "role",
                    "articulation",
                    "target_event_id",
                    "recommended_duration_seconds",
                    "confidence",
                    "reason_code",
                ],
                "properties": {
                    "event_id": {"type": "integer"},
                    "decision": {"type": "string", "enum": DECISIONS},
                    "role": {"type": "string", "enum": ROLES},
                    "articulation": {"type": "string", "enum": ARTICULATIONS},
                    "target_event_id": {"type": ["integer", "null"]},
                    "recommended_duration_seconds": {"type": ["number", "null"], "minimum": 0},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "reason_code": {"type": "string", "enum": REASONS},
                },
            },
        },
        "summary": {"type": "string", "maxLength": 700},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

SYSTEM_PROMPT = """You are the teacher model for a guitar-transcription distillation system.
You are NOT doing generic pitch detection. You are interpreting already-detected candidate events as a professional guitarist, arranger, and transcription editor.

Your task is to infer the simplest physically playable and musically coherent guitar performance that could explain the candidate evidence.

Rules:
1. Treat attack-supported evidence as evidence for a new articulation, but not proof that every simultaneous pitch is real.
2. A repeated identical MIDI pitch very shortly after a previous event WITHOUT a new attack should normally be sustain/merge, not another pluck.
3. A repeated identical pitch WITH attack support may be a genuine re-pluck.
4. Octave or same-pitch-class duplication is not automatically wrong: real guitar chords often double roots/fifths. Keep it only when the voicing, attack evidence, bass/melody function, and fretboard layout make musical sense.
5. Prefer coherent bass + harmony + melody over preserving every spectral partial.
6. Penalize implausible fretboard jumps, needless string changes, dense chromatic clutter, and organ-like sustained overlap.
7. Chord/rhythm notes usually decay before the next stroke. Lead notes may sustain or connect legato.
8. Do not blindly trust the provided role_hint; it is the current heuristic decoder's guess and may be wrong.
9. Do not invent pitches not present in the candidate list. Every input event must receive exactly one output decision.
10. target_event_id is required for merge/sustain when there is a clear earlier event being continued; otherwise use null.

Return only JSON matching the supplied schema. Do not include chain-of-thought or prose outside the JSON.
"""


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 1200) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:2000]}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach Ollama at {url}: {exc}") from exc


def resolve_model(host: str, requested: str) -> tuple[str, list[str]]:
    tags = http_json(f"{host}/api/tags", timeout=30)
    names = [str(item.get("name", "")) for item in tags.get("models", []) if item.get("name")]
    lower = {name.lower(): name for name in names}
    if requested.lower() in lower:
        return lower[requested.lower()], names

    base, _, size = requested.lower().partition(":")
    matches = [name for name in names if base in name.lower() and (not size or size in name.lower())]
    if len(matches) == 1:
        return matches[0], names

    raise RuntimeError(
        f"Requested Ollama teacher model '{requested}' was not found. Available models: {', '.join(names) or '(none)'}"
    )


def synthetic_packet() -> dict[str, Any]:
    return {
        "window_id": "controlled-retrigger-harmonic-v1",
        "source": "synthetic-regression",
        "instrument": "guitar",
        "window": {"start": 0.0, "end": 1.2},
        "tempo": {"bpm": 100.0, "pulse_bpm": 100.0, "pulse_seconds": 0.6, "confidence": 1.0},
        "guitar_ear": {"available": True, "mean_presence": 0.95},
        "notes": [
            {"id": 1, "start": 0.00, "end": 0.55, "midi": 52, "string": 4, "fret": 2, "support": "attack", "chord_id": 1, "confidence": 0.92, "role_hint": "bass"},
            {"id": 2, "start": 0.01, "end": 0.20, "midi": 64, "string": 1, "fret": 0, "support": "presence", "chord_id": 1, "confidence": 0.54, "role_hint": "chord"},
            {"id": 3, "start": 0.12, "end": 0.52, "midi": 52, "string": 4, "fret": 2, "support": "presence", "chord_id": 2, "confidence": 0.81, "role_hint": "chord"},
            {"id": 4, "start": 0.60, "end": 1.05, "midi": 52, "string": 4, "fret": 2, "support": "attack", "chord_id": 3, "confidence": 0.89, "role_hint": "bass"},
            {"id": 5, "start": 0.61, "end": 1.00, "midi": 59, "string": 2, "fret": 0, "support": "attack", "chord_id": 3, "confidence": 0.86, "role_hint": "chord"},
        ],
        "teacher_test_note": "Event 3 is the same physical pitch/string 120 ms after event 1 with no new attack; it should normally continue event 1. Event 4 has a new attack on the same pitch and may be a real re-pluck. Event 2 is an octave candidate with weak/no attack and should be judged conservatively rather than blindly retained.",
    }


def build_user_prompt(packet: dict[str, Any]) -> str:
    schema_text = json.dumps(OUTPUT_SCHEMA, separators=(",", ":"))
    packet_text = json.dumps(packet, separators=(",", ":"))
    return (
        "Analyze the following guitar-performance candidate window. "
        "Label EVERY input note id exactly once. Use the evidence and guitar-performance rules, not the existing role_hint.\n\n"
        f"OUTPUT JSON SCHEMA:\n{schema_text}\n\n"
        f"INPUT WINDOW:\n{packet_text}"
    )


def validate_teacher_output(packet: dict[str, Any], result: dict[str, Any]) -> None:
    input_ids = [int(note["id"]) for note in packet["notes"]]
    events = result.get("events")
    if not isinstance(events, list):
        raise RuntimeError("Teacher output has no events array")
    output_ids = [int(item["event_id"]) for item in events]
    if len(output_ids) != len(set(output_ids)):
        raise RuntimeError(f"Teacher output contains duplicate event ids: {output_ids}")
    if set(output_ids) != set(input_ids):
        raise RuntimeError(f"Teacher did not label every candidate exactly once. input={input_ids} output={output_ids}")
    for item in events:
        if item.get("decision") not in DECISIONS:
            raise RuntimeError(f"Invalid decision for event {item.get('event_id')}: {item.get('decision')}")
        confidence = float(item.get("confidence", -1))
        if not (0 <= confidence <= 1):
            raise RuntimeError(f"Invalid confidence for event {item.get('event_id')}: {confidence}")


def controlled_expectations(result: dict[str, Any]) -> dict[str, Any]:
    by_id = {int(item["event_id"]): item for item in result["events"]}
    e3 = by_id[3]
    e4 = by_id[4]
    checks = {
        "same_pitch_no_attack_not_repluck": e3["decision"] in {"sustain", "merge", "reject"},
        "new_attack_can_rearticulate": e4["decision"] in {"keep", "repluck"},
        "teacher_not_keep_everything": any(item["decision"] in {"sustain", "merge", "reject"} for item in result["events"]),
    }
    if not all(checks.values()):
        raise RuntimeError(f"Controlled musical expectations failed: {checks}; output={json.dumps(result)}")
    return checks


def call_teacher(host: str, model: str, packet: dict[str, Any], keep_alive: str | int) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(packet)},
        ],
        "stream": False,
        "format": OUTPUT_SCHEMA,
        "think": "high",
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.1,
            "seed": 42,
            "num_ctx": 32768,
        },
    }
    started = time.time()
    response = http_json(f"{host}/api/chat", payload=payload, timeout=1200)
    elapsed = time.time() - started
    content = response.get("message", {}).get("content", "")
    if not content:
        raise RuntimeError(f"Ollama returned no message.content: {json.dumps(response)[:2000]}")
    try:
        teacher = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Teacher returned invalid JSON despite structured output: {content[:3000]}") from exc

    teacher["teacher_version"] = TEACHER_VERSION
    teacher["window_id"] = packet["window_id"]
    validate_teacher_output(packet, teacher)

    metrics = {
        "elapsed_seconds": round(elapsed, 3),
        "total_duration_ns": response.get("total_duration"),
        "load_duration_ns": response.get("load_duration"),
        "prompt_eval_count": response.get("prompt_eval_count"),
        "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
        "eval_count": response.get("eval_count"),
        "eval_duration_ns": response.get("eval_duration"),
        "done_reason": response.get("done_reason"),
    }
    return teacher, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 local Ollama guitar-teacher smoke test")
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"))
    parser.add_argument("--model", default=os.environ.get("OLLAMA_TEACHER_MODEL", "qwen3.8:27b"))
    args = parser.parse_args()

    fixture_path = Path(args.fixture)
    packet = json.loads(fixture_path.read_text(encoding="utf-8"))
    validate_ids = [int(item["id"]) for item in packet.get("notes", [])]
    if not validate_ids or len(validate_ids) != len(set(validate_ids)):
        raise RuntimeError("Fixture must contain unique note ids")

    model, available_models = resolve_model(args.host, args.model)
    print(f"PHASE4_TEACHER_MODEL={model}")
    print("OLLAMA_MODELS=" + ", ".join(available_models))

    controlled = synthetic_packet()
    controlled_result, controlled_metrics = call_teacher(args.host, model, controlled, keep_alive="10m")
    controlled_checks = controlled_expectations(controlled_result)
    print("CONTROLLED_TEACHER_CHECKS=" + json.dumps(controlled_checks, sort_keys=True))

    real_result, real_metrics = call_teacher(args.host, model, packet, keep_alive=0)
    counts: dict[str, int] = {decision: 0 for decision in DECISIONS}
    roles: dict[str, int] = {}
    for item in real_result["events"]:
        counts[item["decision"]] += 1
        roles[item["role"]] = roles.get(item["role"], 0) + 1
    print("REAL_WINDOW_DECISIONS=" + json.dumps(counts, sort_keys=True))
    print("REAL_WINDOW_ROLES=" + json.dumps(roles, sort_keys=True))

    artifact = {
        "phase": "phase4-guitar-teacher-distillation",
        "teacher_version": TEACHER_VERSION,
        "model": model,
        "ollama_host": args.host,
        "context_tokens": 32768,
        "temperature": 0.1,
        "controlled": {
            "input": controlled,
            "output": controlled_result,
            "checks": controlled_checks,
            "metrics": controlled_metrics,
        },
        "real_window": {
            "input": packet,
            "output": real_result,
            "decision_counts": counts,
            "role_counts": roles,
            "metrics": real_metrics,
        },
        "note": "Ollama thinking/reasoning text is intentionally not persisted; only structured teacher labels and usage metrics are saved.",
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"PHASE4_TEACHER_SMOKE_OK output={out}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"PHASE4_TEACHER_SMOKE_FAILED: {exc}", file=sys.stderr)
        raise
