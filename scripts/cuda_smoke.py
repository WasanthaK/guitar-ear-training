import time
import torch

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

device = torch.device("cuda:0")
torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

# Deliberately small: safe even if another process is retaining most VRAM.
n = 2048
a = torch.randn((n, n), device=device, dtype=torch.float16)
b = torch.randn((n, n), device=device, dtype=torch.float16)

for _ in range(5):
    c = a @ b
torch.cuda.synchronize()

start = time.perf_counter()
for _ in range(50):
    c = a @ b
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
checksum = float(c[0, 0].item())

print(f"GPU={torch.cuda.get_device_name(0)}")
print(f"CUDA={torch.version.cuda}")
print(f"PyTorch={torch.__version__}")
print(f"elapsed_seconds={elapsed:.4f}")
print(f"peak_allocated_MiB={peak_mb:.1f}")
print(f"checksum={checksum:.6f}")
print("CUDA_SMOKE_OK=true")
