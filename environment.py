import torch, subprocess, platform, json, shutil, sys, psutil, time
from importlib import metadata
t=time.perf_counter()
torch.manual_seed(19)
gpu = torch.cuda.get_device_properties(0)
results = {}
for dtype in (torch.float64,torch.float32,torch.float16,torch.bfloat16):
    a=torch.randn(64,64,device='cuda',dtype=dtype,requires_grad=True)
    y=(a@a.T).float().mean()
    y.backward()
    results[str(dtype)] = bool(y.isfinite() & a.grad.isfinite().all())
print(json.dumps(dict(python=sys.version,os=platform.platform(),packages={p:metadata.version(p) for p in ['torch','numpy','tokenizers','matplotlib','psutil','pytest']},ram=psutil.virtual_memory().total,free=shutil.disk_usage('.').free, cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(), gpu=gpu.name,vram=gpu.total_memory,sm=torch.cuda.get_device_capability(),driver_limits=subprocess.check_output(['nvidia-smi','--query-gpu=driver_version,power.limit,memory.free,clocks.max.sm','--format=csv']).decode(),finite_gemm_backward=results,seconds=time.perf_counter()-t),indent=2))
