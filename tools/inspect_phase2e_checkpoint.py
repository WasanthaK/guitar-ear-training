import hashlib
import json
import sys
from pathlib import Path

import torch


def safe(value, depth=0):
    if depth > 5:
        return "<max-depth>"
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        excluded = {"model_state", "optimizer_state", "state_dict", "optimizer"}
        return {
            str(key): safe(item, depth + 1)
            for key, item in value.items()
            if str(key) not in excluded
        }
    if isinstance(value, (list, tuple)):
        return [safe(item, depth + 1) for item in value[:200]]
    return f"<{type(value).__module__}.{type(value).__name__}>"


checkpoint_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])

digest = hashlib.sha256()
with checkpoint_path.open("rb") as handle:
    for block in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(block)

payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
state = None
state_key = None
if isinstance(payload, dict):
    for candidate in ("model_state", "state_dict", "model"):
        if isinstance(payload.get(candidate), dict):
            state = payload[candidate]
            state_key = candidate
            break
    if state is None and payload and all(hasattr(item, "shape") for item in payload.values()):
        state = payload
        state_key = "<root>"

tensors = []
parameter_count = 0
if state:
    for name, tensor in state.items():
        if hasattr(tensor, "shape"):
            count = int(tensor.numel())
            parameter_count += count
            tensors.append(
                {
                    "name": str(name),
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                    "numel": count,
                }
            )

report = {
    "schema": "phase2e-checkpoint-inspection-v1",
    "path": str(checkpoint_path),
    "bytes": checkpoint_path.stat().st_size,
    "sha256": digest.hexdigest(),
    "torch_version": torch.__version__,
    "payload_type": f"{type(payload).__module__}.{type(payload).__name__}",
    "top_level_keys": sorted(map(str, payload.keys())) if isinstance(payload, dict) else [],
    "state_dict_key": state_key,
    "tensor_count": len(tensors),
    "parameter_count": parameter_count,
    "tensors": tensors,
    "metadata": safe(payload) if isinstance(payload, dict) else None,
}
output_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
