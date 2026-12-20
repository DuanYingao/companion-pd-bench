"""2-process NCCL send/recv between GPU0 and GPU1 - the same primitive the PD KV transfer uses.
Run with the vLLM venv python (it has torch+NCCL):

  /tmp/vllm-venv/bin/python tools/nccl_p2p_test.py            # default env
  NCCL_P2P_DISABLE=1 /tmp/vllm-venv/bin/python tools/nccl_p2p_test.py   # force staging through host memory

Reports GB/s. KV for a 1024-token prompt of Qwen2.5-1.5B is ~29 MB -> divide by the measured bandwidth.
"""
import os
import time

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def worker(rank, size_mb, iters):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, device_id=torch.device(f"cuda:{rank}"))
    x = torch.ones(size_mb * 1024 * 1024 // 2, dtype=torch.float16, device=f"cuda:{rank}")
    for it in range(iters + 3):
        torch.cuda.synchronize()
        if it == 3:
            t0 = time.perf_counter()
        if rank == 0:
            dist.send(x, dst=1)
        else:
            dist.recv(x, src=0)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    if rank == 1:
        print(f"{size_mb} MB x {iters}: {size_mb * iters / 1024 / dt:.2f} GB/s  ({dt / iters * 1000:.2f} ms per transfer)")
    dist.destroy_process_group()


if __name__ == "__main__":
    assert torch.cuda.device_count() >= 2, "need 2 GPUs"
    print("P2P access 0->1:", torch.cuda.can_device_access_peer(0, 1))
    for mb in (32, 256):
        mp.spawn(worker, args=(mb, 20), nprocs=2, join=True)
