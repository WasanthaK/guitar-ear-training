from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import teacher_smoke as base

TEACHER_VERSION = "guitar-teacher-qwen-v0.2-chunked"
MAX_TARGET_EVENTS = 12
CONTEXT_EVENTS = 4


def build_prompt(packet: dict[str, Any]) -> str:
    compact = json.dumps(packet, separators=(",", ":"))
    return (
        "Interpret this guitar-performance evidence as a professional guitarist and transcription editor. "
        "Return one decision for EVERY event in packet.notes, exactly once. "
        "packet.context_before and packet.context_after are musical context only: DO NOT emit decisions for them. "
        "Use context events when deciding sustain/merge, voice leading, chord function, articulation, and fretboard plausibility. "
        "Do not invent pitches. Return only JSON matching the supplied schema.\n\n"
        f"INPUT WINDOW:\n{compact}"
    )


def call_once(
    host: str,
    model: str,
    packet: dict[str, Any],
    *,
    keep_alive: str | int,
    think: str,
    num_predict: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": base.SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(packet)},
        ],
        "stream": False,
        "format": base.OUTPUT_SCHEMA,
        "think": think,
        "keep_alive": keep_alive,
        "options": {
            "temperature": 0.1,
            "seed": 42,
            "num_ctx": 32768,
            "num_predict": num_predict,
        },
    }
    started = time.time()
    response = base.http_json(f"{host}/api/chat", payload=payload, timeout=1200)
    elapsed = time.time() - started
    content = response.get("message", {}).get("content", "")
    done_reason = response.get("done_reason")
    if not content:
        raise RuntimeError(f"Ollama returned no message.content; done_reason={done_reason}")
    try:
        teacher = json.loads(content)
    except json.JSONDecodeError as exc:
        tail = content[-500:].replace("\n", " ")
        raise RuntimeError(
            f"invalid structured JSON; done_reason={done_reason}; chars={len(content)}; tail={tail}"
        ) from exc

    teacher["teacher_version"] = TEACHER_VERSION
    teacher["window_id"] = packet["window_id"]
    base.validate_teacher_output(packet, teacher)
    metrics = {
        "elapsed_seconds": round(elapsed, 3),
        "total_duration_ns": response.get("total_duration"),
        "load_duration_ns": response.get("load_duration"),
        "prompt_eval_count": response.get("prompt_eval_count"),
        "prompt_eval_duration_ns": response.get("prompt_eval_duration"),
        "eval_count": response.get("eval_count"),
        "eval_duration_ns": response.get("eval_duration"),
        "done_reason": done_reason,
        "response_chars": len(content),
        "think": think,
        "num_predict": num_predict,
    }
    return teacher, metrics


def call_teacher_robust(
    host: str,
    model: str,
    packet: dict[str, Any],
    *,
    keep_alive: str | int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    attempts = [
        ("medium", 8192),
        ("low", 12288),
    ]
    errors: list[str] = []
    for index, (think, num_predict) in enumerate(attempts, start=1):
        try:
            teacher, metrics = call_once(
                host,
                model,
                packet,
                keep_alive=keep_alive,
                think=think,
                num_predict=num_predict,
            )
            metrics["attempt"] = index
            if metrics.get("done_reason") == "length":
                raise RuntimeError(
                    f"generation ended by length despite valid JSON; eval_count={metrics.get('eval_count')}"
                )
            return teacher, metrics
        except Exception as exc:
            errors.append(f"attempt {index} ({think}, num_predict={num_predict}): {exc}")
            if index == len(attempts):
                raise RuntimeError("teacher chunk failed after retry: " + " | ".join(errors)) from exc
            print(f"TEACHER_RETRY window={packet.get('window_id')} reason={exc}")
    raise AssertionError("unreachable")


def chunk_ranges(notes: list[dict[str, Any]], max_events: int = MAX_TARGET_EVENTS) -> list[tuple[int, int]]:
    if not notes:
        return []
    ranges: list[tuple[int, int]] = []
    start = 0
    n = len(notes)
    while start < n:
        hard_end = min(n, start + max_events)
        end = hard_end
        if hard_end < n:
            # Prefer ending after a complete chord/onset group rather than splitting one.
            chord = notes[hard_end - 1].get("chord_id")
            while end < n and notes[end].get("chord_id") == chord:
                end += 1
            # Avoid a pathological oversized group; if it happens, fall back to hard limit.
            if end - start > max_events + 6:
                end = hard_end
        ranges.append((start, end))
        start = end
    return ranges


def make_chunk_packet(packet: dict[str, Any], start: int, end: int, index: int, total: int) -> dict[str, Any]:
    notes = packet["notes"]
    chunk = {key: value for key, value in packet.items() if key != "notes"}
    chunk["window_id"] = f"{packet['window_id']}-chunk-{index + 1}-of-{total}"
    chunk["parent_window_id"] = packet["window_id"]
    chunk["chunk_index"] = index
    chunk["chunk_count"] = total
    chunk["notes"] = notes[start:end]
    chunk["context_before"] = notes[max(0, start - CONTEXT_EVENTS):start]
    chunk["context_after"] = notes[end:min(len(notes), end + CONTEXT_EVENTS)]
    return chunk


def run_chunked_teacher(host: str, model: str, packet: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    notes = packet["notes"]
    ranges = chunk_ranges(notes)
    all_events: list[dict[str, Any]] = []
    chunk_outputs: list[dict[str, Any]] = []
    gestures: list[str] = []
    confidences: list[float] = []

    for idx, (start, end) in enumerate(ranges):
        chunk = make_chunk_packet(packet, start, end, idx, len(ranges))
        keep_alive: str | int = 0 if idx == len(ranges) - 1 else "10m"
        print(
            f"REAL_CHUNK {idx + 1}/{len(ranges)} "
            f"events={len(chunk['notes'])} ids={chunk['notes'][0]['id']}..{chunk['notes'][-1]['id']}"
        )
        output, metrics = call_teacher_robust(host, model, chunk, keep_alive=keep_alive)
        all_events.extend(output["events"])
        gestures.append(str(output.get("gesture", "uncertain")))
        confidences.append(float(output.get("confidence", 0)))
        chunk_outputs.append({
            "window_id": chunk["window_id"],
            "target_event_ids": [int(item["id"]) for item in chunk["notes"]],
            "gesture": output.get("gesture"),
            "summary": output.get("summary"),
            "confidence": output.get("confidence"),
            "metrics": metrics,
        })
        print(
            f"REAL_CHUNK_OK {idx + 1}/{len(ranges)} gesture={output.get('gesture')} "
            f"confidence={output.get('confidence')} eval_count={metrics.get('eval_count')}"
        )

    order = {int(note["id"]): i for i, note in enumerate(notes)}
    all_events.sort(key=lambda item: order[int(item["event_id"])])
    merged = {
        "teacher_version": TEACHER_VERSION,
        "window_id": packet["window_id"],
        "gesture": gestures[0] if gestures and len(set(gestures)) == 1 else "mixed",
        "events": all_events,
        "summary": "Chunked teacher interpretation; chunk gestures=" + ",".join(gestures),
        "confidence": round(sum(confidences) / max(1, len(confidences)), 4),
    }
    base.validate_teacher_output(packet, merged)
    metrics = {
        "chunked": True,
        "chunk_count": len(ranges),
        "max_target_events": MAX_TARGET_EVENTS,
        "context_events_each_side": CONTEXT_EVENTS,
        "chunks": chunk_outputs,
    }
    return merged, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 4 chunked local Ollama guitar-teacher smoke test")
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--host", default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/"))
    parser.add_argument("--model", default=os.environ.get("OLLAMA_TEACHER_MODEL", "qwen3.8:27b"))
    args = parser.parse_args()

    fixture_path = Path(args.fixture)
    packet = json.loads(fixture_path.read_text(encoding="utf-8"))
    ids = [int(item["id"]) for item in packet.get("notes", [])]
    if not ids or len(ids) != len(set(ids)):
        raise RuntimeError("Fixture must contain unique note ids")

    model, available_models = base.resolve_model(args.host, args.model)
    print(f"PHASE4_TEACHER_MODEL={model}")
    print("OLLAMA_MODELS=" + ", ".join(available_models))

    controlled = base.synthetic_packet()
    controlled_result, controlled_metrics = call_teacher_robust(
        args.host, model, controlled, keep_alive="10m"
    )
    controlled_checks = base.controlled_expectations(controlled_result)
    print("CONTROLLED_TEACHER_CHECKS=" + json.dumps(controlled_checks, sort_keys=True))

    real_result, real_metrics = run_chunked_teacher(args.host, model, packet)
    counts: dict[str, int] = {decision: 0 for decision in base.DECISIONS}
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
        "note": "Teacher outputs are chunked for dense windows. Ollama reasoning text is intentionally not persisted; only structured labels and usage metrics are saved.",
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
