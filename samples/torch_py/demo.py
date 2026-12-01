# Python sample for Image & Tensor Watch: torch tensors of various shapes, dtypes, layouts and devices.
import numpy as np
import torch


def pattern(n, c, y, x):
    return n * 1000000 + c * 10000 + y * 100 + x


chw = torch.tensor([[[pattern(0, c, y, x) for x in range(64)] for y in range(48)] for c in range(8)], dtype=torch.float32)
nchw = torch.stack([chw[:4, :24, :32] + n * 1000000 for n in range(2)])
hwc_u8 = torch.tensor([[[(y * 3 + x + c * 50) & 255 for c in range(3)] for x in range(60)] for y in range(40)], dtype=torch.uint8)
perm = chw.permute(1, 2, 0)          # non-contiguous view
small = chw / 1000
bf16 = small.to(torch.bfloat16)
half16 = small.to(torch.float16)
labels = (torch.arange(32 * 32) % 7).reshape(32, 32)
mask = (torch.arange(32).reshape(32, 1) + torch.arange(32).reshape(1, 32)) % 2 == 1
scalar = torch.tensor(3.5)
weight = torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4))
big = torch.rand(64, 256, 256)
gpu = chw.cuda() if torch.cuda.is_available() else None
empty = torch.zeros(0, 4)
cplx = torch.zeros(2, 2, dtype=torch.complex64)
arr = np.arange(12, dtype=np.int32).reshape(3, 4)
x = 1  # BREAK
print(x)
