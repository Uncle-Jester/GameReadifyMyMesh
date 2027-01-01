"""Fail-fast ROCm operation probe, not just device detection."""
import json
import time
import torch
import torch.nn.functional as F

if not torch.version.hip or not torch.cuda.is_available():
    raise SystemExit('ROCm PyTorch and an accessible AMD GPU are required')
start = time.perf_counter()
device = torch.device('cuda')
for dtype in (torch.float32, torch.bfloat16, torch.float16):
    x = torch.randn(128, 128, device=device, dtype=dtype)
    assert torch.isfinite(x @ x).all()
    q = torch.randn(1, 4, 128, 64, device=device, dtype=dtype)
    out = F.scaled_dot_product_attention(q, q, q, scale=1/64)
    assert torch.isfinite(out).all()
points = torch.randn(1, 64, 3, device=device)
dist = torch.cdist(points, points).square()
indices = torch.topk(dist, 4, largest=False).indices
assert indices.shape == (1, 64, 4)
assert torch.isfinite(torch.gather(dist, 2, indices)).all()
torch.cuda.synchronize()
print(json.dumps({'torch': torch.__version__, 'hip': torch.version.hip,
                  'gpu': torch.cuda.get_device_name(),
                  'architecture': torch.cuda.get_device_properties(0).gcnArchName,
                  'seconds': time.perf_counter()-start,
                  'peak_vram_bytes': torch.cuda.max_memory_allocated()}, indent=2))
