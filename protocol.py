"""
nano-protocol: networking primitives.

Pure plumbing — `init_process_group`, point-to-point send/recv between
adjacent pipeline stages, and all-reduce within a stage.  Everything that
researchers tune (model, compression rate, PowerSGD rank, optimizer) lives
in `train.py`.

Process layout
--------------
World is `num_stages * replicas`.  Ranks are arranged stage-major:

    stage 0:  ranks [0,             1,            ..., R-1]
    stage 1:  ranks [R,             R+1,          ..., 2R-1]
    stage 2:  ranks [2R,            2R+1,         ..., 3R-1]

Pipeline communication: rank `s*R + r` talks to rank `(s+1)*R + r` (same
replica index, adjacent stage).  Data-parallel all-reduce within a stage
covers all R replicas of that stage.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist


@dataclass
class Cfg:
    rank: int
    world_size: int
    num_stages: int
    replicas: int
    stage: int
    replica: int
    device: torch.device
    dp_group: Optional[dist.ProcessGroup]  # None when replicas == 1
    prev_rank: Optional[int]                # None for head
    next_rank: Optional[int]                # None for tail

    @property
    def is_head(self) -> bool: return self.stage == 0
    @property
    def is_tail(self) -> bool: return self.stage == self.num_stages - 1


def init(num_stages: int) -> Cfg:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    assert world_size % num_stages == 0, (
        f"world_size {world_size} must be divisible by num_stages {num_stages}"
    )
    replicas = world_size // num_stages
    stage = rank // replicas
    replica = rank % replicas

    if torch.cuda.is_available():
        backend = "nccl"
        torch.cuda.set_device(rank % torch.cuda.device_count())
        device = torch.device("cuda", rank % torch.cuda.device_count())
    else:
        backend = "gloo"
        device = torch.device("cpu")

    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    # One DP group per stage.  Every rank must call new_group for every group
    # in the same order — that's why we loop over all stages here.
    dp_group: Optional[dist.ProcessGroup] = None
    for s in range(num_stages):
        ranks = list(range(s * replicas, (s + 1) * replicas))
        g = dist.new_group(ranks=ranks) if replicas > 1 else None
        if s == stage:
            dp_group = g

    prev_rank = None if stage == 0 else (stage - 1) * replicas + replica
    next_rank = None if stage == num_stages - 1 else (stage + 1) * replicas + replica

    return Cfg(
        rank=rank,
        world_size=world_size,
        num_stages=num_stages,
        replicas=replicas,
        stage=stage,
        replica=replica,
        device=device,
        dp_group=dp_group,
        prev_rank=prev_rank,
        next_rank=next_rank,
    )


def shutdown() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def send(t: torch.Tensor, dst: int) -> None:
    dist.send(t.contiguous(), dst=dst)


def recv(shape, dtype: torch.dtype, src: int, device: torch.device) -> torch.Tensor:
    t = torch.empty(shape, dtype=dtype, device=device)
    dist.recv(t, src=src)
    return t


def all_reduce_mean(t: torch.Tensor, group: Optional[dist.ProcessGroup]) -> None:
    """In-place mean across the given process group.  No-op if group is None."""
    if group is None:
        return
    dist.all_reduce(t, op=dist.ReduceOp.AVG, group=group)
