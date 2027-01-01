import json
import time

import torch
import torch.nn.functional as F

if not torch.version.hip or not torch.cuda.is_available():
    raise SystemExit("ROCm PyTorch and an accessible AMD GPU are required")

start = time.perf_counter()
gpu = torch.device("cuda")
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    matrix = torch.randn(128, 128, device=gpu, dtype=dtype)
    assert torch.isfinite(matrix @ matrix).all(), f"matrix multiplication failed in {dtype}"
    tokens = torch.randn(1, 4, 128, 64, device=gpu, dtype=dtype)
    attended = F.scaled_dot_product_attention(tokens, tokens, tokens, scale=1 / 64)
    assert torch.isfinite(attended).all(), f"attention failed in {dtype}"

points = torch.randn(1, 64, 3, device=gpu)
distances = torch.cdist(points, points).square()
nearest = torch.topk(distances, 4, largest=False).indices
assert nearest.shape == (1, 64, 4), "nearest-neighbor search failed"
assert torch.isfinite(torch.gather(distances, 2, nearest)).all(), "gather failed"
torch.cuda.synchronize()

print(json.dumps({
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "gpu": torch.cuda.get_device_name(),
    "architecture": torch.cuda.get_device_properties(0).gcnArchName,
    "seconds": time.perf_counter() - start,
    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
}, indent=2))
