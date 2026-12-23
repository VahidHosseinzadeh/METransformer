"""The beam lift on CUDA against CPU: the same paths on the first 1,000 test sequences, and timing.

    python -m scripts.beam_device_check      # from the repo root (imports the packages)
"""
import time

import torch

from metransformer.lift import MotionLift
from moving_mnist.data import TEST_SEED, fixed_set, make_dataset

x, _ = fixed_set(make_dataset("data", False, 25, 15, random=False, seed=TEST_SEED), 1000)
ctx = x[:, :15]
lift = MotionLift(2, "beam")
t0 = time.time()
U_cpu = lift(ctx)[2]
t1 = time.time()
lift_gpu = MotionLift(2, "beam").cuda()
U_gpu = lift_gpu(ctx.cuda())[2]
torch.cuda.synchronize()
t2 = time.time()
U_gpu = lift_gpu(ctx.cuda())[2]
torch.cuda.synchronize()
t3 = time.time()
same = (U_cpu == U_gpu.cpu()).flatten(1).all(1)
print(f"beam paths CPU vs CUDA: {int(same.sum())}/{len(same)} sequences identical; "
      f"CPU {t1 - t0:.1f}s, CUDA {t2 - t1:.1f}s (first call), {t3 - t2:.2f}s (second)")
