# Phase 4 Qwen teacher: two implementations

Both are kept after the S2-02 merge. Neither has been deleted.

## A. phase4/ (from main)
- `phase4/teacher_smoke.py` (301 lines, v0.1): Ollama client with enum-constrained schema (decisions keep/sustain/repluck/merge/reject, roles, articulations, reasons).
- `phase4/teacher_smoke_v2.py` (283 lines, v0.2-chunked): imports `teacher_smoke`; chunks events (max 12 targets, 4 context events each side) and returns one decision per event.
- `phase4/run_teacher_local.ps1`: local launcher (model `qwen3.8:27b`, output under `C:\guitar-ear-data\phase4`).
- `phase4/fixtures/guitar_only_30_34.json`: real-style input fixture.

## B. guitar_ear/ (from phase2e-rhythm)
- `guitar_ear/qwen_teacher.py` (29 lines): single-shot Ollama `/api/chat` call. It picks a qwen (preferably 27b) model and sends `phase4_smoke_evidence.json` with `phase4_teacher_schema.json` as the format. It writes `phase4_qwen_smoke_result.json`.
- `guitar_ear/phase4_smoke_evidence.json`: one synthetic 1.2 s window.
- `guitar_ear/phase4_teacher_schema.json`: gesture/events/window_confidence/assessment schema.
- `.github/workflows/phase4-qwen-teacher-pilot.yml`: runs B on the self-hosted runner (now manual-only).

## Overlap
Both call Ollama with a JSON-schema-constrained Qwen prompt to judge candidate notes. They use different schemas (A: per-event decision/role/articulation/reason; B: gesture plus per-candidate decision/confidence/reason) and different inputs (A: fixture, chunked; B: one tiny synthetic window).

## Recommendation
Keep A (`phase4/`) as the canonical teacher. It is chunked, has a real fixture, and was iterated on last. Treat B as a throwaway smoke test. Before removing B, check whether its `gesture` / `window_confidence` fields are wanted, and fold them into A's schema if so. The B workflow could then run `phase4/teacher_smoke_v2.py`. This is a recommendation only.
