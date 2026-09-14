from __future__ import annotations
import json, os, urllib.request
from pathlib import Path

BASE=os.environ.get("OLLAMA_BASE_URL","http://127.0.0.1:11434").rstrip("/")
SYSTEM="""You are a teacher for guitar transcription. Act as an expert guitarist and transcription editor. Decide whether each candidate is a real played note, a duplicate partial, over-segmentation, sustain, or a genuine repluck. Use attack support, duration, tempo, pitch relationships, guitar playability and voice leading. Never invent notes. Return JSON only."""

def call(path,payload=None,timeout=600):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(BASE+path,data=data,headers={"Content-Type":"application/json"},method="GET" if data is None else "POST")
    with urllib.request.urlopen(req,timeout=timeout) as r:
        return json.loads(r.read().decode())

models=[str(x.get("name") or x.get("model") or "") for x in call("/api/tags").get("models",[])]
qwen=[m for m in models if "qwen" in m.lower() and "27b" in m.lower()]
if not qwen:
    qwen=[m for m in models if "qwen" in m.lower()]
if not qwen:
    raise SystemExit("No Qwen model found: "+repr(models))
model=qwen[0]
evidence=json.loads(Path("guitar_ear/phase4_smoke_evidence.json").read_text())
schema=json.loads(Path("guitar_ear/phase4_teacher_schema.json").read_text())
payload={"model":model,"stream":False,"format":schema,"options":{"temperature":0.1,"num_ctx":32768},"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":"Infer the most plausible guitar performance from this evidence:\n"+json.dumps(evidence)}]}
result=call("/api/chat",payload)
content=(result.get("message") or {}).get("content") or ""
parsed=json.loads(content)
out={"model":model,"teacher":parsed,"eval_count":result.get("eval_count"),"total_duration_ns":result.get("total_duration")}
Path("phase4_qwen_smoke_result.json").write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
