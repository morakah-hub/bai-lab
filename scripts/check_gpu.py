"""Is the GPU working, and how much faster is it than the CPU?"""
import time

import torch

print(f"PyTorch {torch.__version__}")
if not torch.cuda.is_available():
    print("CUDA: NOT available. Everything will run on the CPU (still works, just slower).")
    print("If this is the PC: check the NVIDIA driver with `nvidia-smi`, and that the CUDA build of PyTorch was installed.")
else:
    print(f"CUDA: yes, {torch.cuda.get_device_name(0)}, "
          f"{torch.cuda.get_device_properties(0).total_memory / 2**30:.1f} GB")
for dev in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
    a = torch.randn(2048, 2048, device=dev)
    for _ in range(3):
        a @ a
    if dev == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(20):
        a @ a
    if dev == "cuda":
        torch.cuda.synchronize()
    print(f"  {dev}: {20 * 2 * 2048**3 / (time.time() - t) / 1e9:,.0f} GFLOP/s")
