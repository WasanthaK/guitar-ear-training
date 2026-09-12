from __future__ import annotations

import json
from pathlib import Path

import httpx

MANIFEST = Path(r"C:\guitar-ear-data\phase2d-combined.jsonl")
PAIR_ID = "29e356e6f340"
OUT = Path("results/product-http-e2e.json")


def select_positive_audio() -> Path:
    rows = [
        json.loads(line)
        for line in MANIFEST.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pair = [
        row
        for row in rows
        if row.get("pair_id") == PAIR_ID and row.get("split") == "test"
    ]
    positive = next(row for row in pair if row.get("guitar_present") is True)
    audio = Path(positive["audio"])
    if not audio.is_file():
        raise FileNotFoundError(f"Held-out audio missing: {audio}")
    return audio


def build_tab(notes: list[dict]) -> str:
    lines = ["e|", "B|", "G|", "D|", "A|", "E|"]
    for note in notes[:24]:
        string_no = int(note["guitar"]["string"])
        fret = str(int(note["guitar"]["fret"]))
        token = (fret + "--")[:3]
        for index in range(6):
            lines[index] += token if index == string_no - 1 else "---"
    return "\n".join(lines)


def main() -> None:
    audio = select_positive_audio()
    print("E2E_AUDIO", audio)

    with audio.open("rb") as handle:
        response = httpx.post(
            "http://127.0.0.1:8765/transcribe",
            files={"audio": (audio.name, handle, "audio/wav")},
            data={
                "instrument": "guitar",
                "mode": "arrange",
                "title": "Guitar Ear HTTP E2E",
                "youtube_video_id": f"heldout-{PAIR_ID}",
                "youtube_url": "",
                "start_seconds": "0",
                "requested_duration_seconds": "3",
            },
            timeout=180.0,
        )

    print("HTTP_STATUS", response.status_code)
    response.raise_for_status()
    payload = response.json()

    assert payload["engine"] == "guitar-ear-v0.2d+basic-pitch-ensemble-v2-python", payload.get("engine")
    notes = payload.get("notes") or []
    assert notes, "Expected playable guitar notes from held-out positive sample"

    for note in notes:
        guitar = note.get("guitar") or {}
        assert 1 <= int(guitar.get("string", 0)) <= 6, note
        assert 0 <= int(guitar.get("fret", -1)) <= 20, note

    tab = build_tab(notes)
    print("TAB_PREVIEW\n" + tab)

    summary = {
        "http_status": response.status_code,
        "engine": payload.get("engine"),
        "note_count": len(notes),
        "guitar_ear": (payload.get("summary") or {}).get("guitarEar"),
        "guitar_ear_gate": (payload.get("summary") or {}).get("guitarEarGate"),
        "tab_preview": tab,
        "first_notes": notes[:8],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        "E2E_RESULT",
        json.dumps(
            {k: v for k, v in summary.items() if k not in {"first_notes", "tab_preview"}},
            default=str,
        ),
    )


if __name__ == "__main__":
    main()
