"""
nano-protocol: a tiny implementation of Pluralis "Protocol Learning" for
hackable research.

Three peers (= three torchrun ranks) form one pipeline:
    rank 0  ->  HEAD   (token embed + first layers)
    rank 1  ->  BODY   (middle layers)
    rank 2  ->  TAIL   (last layers + lm_head + cross-entropy loss)

Activations between stages are **compressed** before being sent over the
wire via a fixed random projection `rcv` (the "subspace" trick from
node0).  When extra ranks per stage exist (data-parallel within a stage),
gradients are all-reduced with **PowerSGD** low-rank compression.

Everything a researcher would tune is in this single file: model dims,
compression rate, PowerSGD rank, layer split across stages, optimizer
hyperparameters.  The networking plumbing is in `protocol.py`.

Launch (Mac, CPU, 3 simulated peers):
    torchrun --nproc_per_node=3 --standalone train.py

Launch (3-GPU box, same command, NCCL is auto-selected):
    torchrun --nproc_per_node=3 --standalone train.py

Launch with data-parallel within each stage (6 ranks = 3 stages x 2 reps):
    torchrun --nproc_per_node=6 --standalone train.py --replicas 2

Smoke-test mode (random tokens, no data prep needed):
    torchrun --nproc_per_node=3 --standalone train.py --smoke
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import protocol

# ---------------------------------------------------------------------------
# Hyperparameters (edit freely)
# ---------------------------------------------------------------------------

VOCAB_SIZE        = 8192          # matches autoresearch BPE
HIDDEN_DIM        = 768
N_HEADS           = 6
N_LAYERS          = 8
MAX_SEQ_LEN       = 2048
LAYERS_PER_STAGE  = [3, 3, 2]     # head, body, tail (must sum to N_LAYERS)

# Subspace activation compression.  COMPRESSION_RATE = HIDDEN_DIM / sent_dim.
# `rcv` is a fixed random orthonormal projection shared by all stages
# (deterministic, seeded).  Setting COMPRESSION_RATE = 1 disables compression.
COMPRESSION_RATE  = 8

# PowerSGD low-rank gradient compression for within-stage data-parallel
# all-reduce.  Set 0 to disable.  Only matters when replicas > 1.
POWERSGD_RANK     = 16

# Training
BATCH_SIZE        = 4
SEQ_LEN           = 512           # shorter than MAX_SEQ_LEN for nano runs
LR                = 3e-4
WEIGHT_DECAY      = 0.1
BETAS             = (0.9, 0.95)
WARMUP_STEPS      = 50
TOTAL_STEPS       = 500
GRAD_CLIP         = 1.0
LOG_EVERY         = 10

# Reproducibility for the shared `rcv` projection.  All stages must agree.
RCV_SEED          = 1337


# ---------------------------------------------------------------------------
# Small Llama building blocks (RoPE + RMSNorm, no GQA / softcap / etc.)
# ---------------------------------------------------------------------------

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return norm.type_as(x) * self.weight


def precompute_freqs_cis(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2)[: head_dim // 2].float() / head_dim))
    t = torch.arange(max_seq_len)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)  # complex64, (T, head_dim/2)


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor):
    # xq, xk: (B, T, H, D). freqs_cis: (T, D/2) complex.
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    fc = freqs_cis[: xq_.shape[1]].view(1, xq_.shape[1], 1, xq_.shape[-1])
    xq_out = torch.view_as_real(xq_ * fc).flatten(3)
    xk_out = torch.view_as_real(xk_ * fc).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim)
        q, k = apply_rotary_emb(q, k, freqs_cis)
        q = q.transpose(1, 2)  # (B, H, T, D)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class FeedForward(nn.Module):
    def __init__(self, dim: int, ffn_mult: float = 8 / 3, multiple_of: int = 64):
        super().__init__()
        hidden = int(ffn_mult * dim)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.attn = Attention(dim, n_heads)
        self.ffn = FeedForward(dim)
        self.attn_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)

    def forward(self, x, freqs_cis):
        x = x + self.attn(self.attn_norm(x), freqs_cis)
        x = x + self.ffn(self.ffn_norm(x))
        return x


# ---------------------------------------------------------------------------
# Subspace compression — the core "Protocol Learning" trick
#
# A fixed random orthonormal matrix `rcv` of shape (HIDDEN_DIM, COMPRESSED_DIM)
# is shared by all stages (built deterministically from RCV_SEED).  Activations
# of shape (B, T, HIDDEN_DIM) are compressed to (B, T, COMPRESSED_DIM) before
# `protocol.send` and decompressed on receipt.  Gradients are projected back
# the same way during the backward pass — autograd handles it automatically.
# ---------------------------------------------------------------------------

def build_rcv(hidden_dim: int, compression_rate: int, device: torch.device) -> Optional[torch.Tensor]:
    if compression_rate <= 1:
        return None
    compressed_dim = hidden_dim // compression_rate
    g = torch.Generator().manual_seed(RCV_SEED)
    raw = torch.randn(hidden_dim, compressed_dim, generator=g)
    q, _ = torch.linalg.qr(raw)  # orthonormal, (hidden_dim, compressed_dim)
    return q.to(device)


def compress(h: torch.Tensor, rcv: Optional[torch.Tensor]) -> torch.Tensor:
    if rcv is None:
        return h
    # (B, T, H) @ (H, C) -> (B, T, C)
    return h @ rcv


def decompress(c: torch.Tensor, rcv: Optional[torch.Tensor]) -> torch.Tensor:
    if rcv is None:
        return c
    # (B, T, C) @ (C, H) -> (B, T, H)
    return c @ rcv.t()


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

class HeadStage(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.tok_emb = nn.Embedding(VOCAB_SIZE, HIDDEN_DIM)
        self.blocks = nn.ModuleList([Block(HIDDEN_DIM, N_HEADS) for _ in range(n_layers)])
        self.register_buffer("freqs_cis", precompute_freqs_cis(HIDDEN_DIM // N_HEADS, MAX_SEQ_LEN))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        x = self.tok_emb(tokens)
        for blk in self.blocks:
            x = blk(x, self.freqs_cis)
        return x


class BodyStage(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(HIDDEN_DIM, N_HEADS) for _ in range(n_layers)])
        self.register_buffer("freqs_cis", precompute_freqs_cis(HIDDEN_DIM // N_HEADS, MAX_SEQ_LEN))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, self.freqs_cis)
        return x


class TailStage(nn.Module):
    def __init__(self, n_layers: int):
        super().__init__()
        self.blocks = nn.ModuleList([Block(HIDDEN_DIM, N_HEADS) for _ in range(n_layers)])
        self.norm = RMSNorm(HIDDEN_DIM)
        self.lm_head = nn.Linear(HIDDEN_DIM, VOCAB_SIZE, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(HIDDEN_DIM // N_HEADS, MAX_SEQ_LEN))

    def forward(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            x = blk(x, self.freqs_cis)
        logits = self.lm_head(self.norm(x))
        return F.cross_entropy(logits.view(-1, VOCAB_SIZE), targets.view(-1))


def build_stage(stage_idx: int) -> nn.Module:
    n_layers = LAYERS_PER_STAGE[stage_idx]
    if stage_idx == 0:
        return HeadStage(n_layers)
    if stage_idx == len(LAYERS_PER_STAGE) - 1:
        return TailStage(n_layers)
    return BodyStage(n_layers)


# ---------------------------------------------------------------------------
# PowerSGD low-rank gradient compression
#
# For each parameter P with grad G of shape (m, n), maintain an error buffer
# E (m, n) and a right factor Q (n, r).  At each step:
#     E += G                                       # accumulate
#     P_new = E @ Q                                # left factor (m, r)
#     all_reduce_mean(P_new)                       # one allreduce
#     P_new = qr_orthogonalize(P_new)
#     Q     = E.T @ P_new                          # right factor (n, r)
#     all_reduce_mean(Q)                           # second allreduce
#     G_approx = P_new @ Q.T
#     E -= G_approx                                # error feedback
#     G  = G_approx                                # the consensus low-rank grad
#
# Comm volume per step: 2 * r * (m + n) instead of m * n.  Bandwidth savings
# scale with min(m, n) / r — large at typical model dims.
# ---------------------------------------------------------------------------

class PowerSGD:
    def __init__(self, params, rank: int, group, device: torch.device):
        self.rank = rank
        self.group = group
        self.errors: dict = {}
        self.qs: dict = {}
        self.params = []
        for p in params:
            if not p.requires_grad:
                continue
            self.params.append(p)
            if p.ndim < 2 or rank <= 0:
                continue
            m = p.numel() // p.shape[-1]
            n = p.shape[-1]
            if rank * (m + n) >= m * n:
                continue
            self.errors[p] = torch.zeros(m, n, device=device, dtype=p.dtype)
            g = torch.Generator(device=device).manual_seed(RCV_SEED + id(p) % 100000)
            self.qs[p] = torch.randn(n, rank, device=device, dtype=p.dtype, generator=g)

    @torch.no_grad()
    def step(self) -> None:
        if self.group is None:
            return
        # Phase 1: compute and all-reduce P (left factors).
        ps: dict = {}
        for p in self.params:
            if p.grad is None:
                continue
            if p not in self.errors:
                protocol.all_reduce_mean(p.grad, self.group)
                continue
            err = self.errors[p]
            err.add_(p.grad.view_as(err))
            P = err @ self.qs[p]
            protocol.all_reduce_mean(P, self.group)
            P, _ = torch.linalg.qr(P)
            ps[p] = P
        # Phase 2: compute Q from updated P, all-reduce Q, write back grad.
        for p in self.params:
            if p not in self.errors or p.grad is None:
                continue
            err = self.errors[p]
            P = ps[p]
            Q = err.t() @ P
            protocol.all_reduce_mean(Q, self.group)
            new_g = (P @ Q.t())
            err.sub_(new_g)
            p.grad.copy_(new_g.view_as(p.grad))
            self.qs[p] = Q


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def make_random_loader(batch_size: int, seq_len: int, device: torch.device, seed: int):
    """Synthetic-token loader for smoke testing.  Identical sequence on every
    rank — that's how we keep head and tail in sync without sending labels
    over the wire."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    while True:
        x = torch.randint(0, VOCAB_SIZE, (batch_size, seq_len + 1), generator=g, dtype=torch.long)
        x = x.to(device)
        yield x[:, :-1].contiguous(), x[:, 1:].contiguous()


def make_climbmix_loader(batch_size: int, seq_len: int, device: torch.device, seed: int):
    """Real-data loader (same pipeline as autoresearch).  Requires
    `python prepare.py` to have been run first."""
    import prepare  # local module
    tokenizer = prepare.Tokenizer.from_directory()
    inner = prepare.make_dataloader(tokenizer, batch_size, seq_len, "train", device=device, seed=seed)
    while True:
        x, y, _ = next(inner)
        yield x, y


def make_shakespeare_loader(batch_size: int, seq_len: int, device: torch.device, seed: int):
    """Tiny tinyshakespeare loader: char-level (vocab=256, fits in our 8192).
    Downloads ~1MB once to ~/.cache/nano-protocol/.  Useful when HF is
    unreachable or you want a smoke test with real learnable signal."""
    import urllib.request
    cache = os.path.expanduser("~/.cache/nano-protocol")
    os.makedirs(cache, exist_ok=True)
    path = os.path.join(cache, "tinyshakespeare.txt")
    if not os.path.exists(path):
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "rb") as f:
        data = f.read()
    tokens = torch.tensor(list(data), dtype=torch.long)  # bytes 0..255 -> token ids
    n_train = int(0.9 * len(tokens))
    train = tokens[:n_train]
    g = torch.Generator().manual_seed(seed)
    while True:
        ix = torch.randint(0, len(train) - seq_len - 1, (batch_size,), generator=g)
        x = torch.stack([train[i:i + seq_len] for i in ix]).to(device)
        y = torch.stack([train[i + 1:i + seq_len + 1] for i in ix]).to(device)
        yield x, y


# ---------------------------------------------------------------------------
# Pipeline forward / backward
#
# We use a synchronous 1F1B-style schedule, one micro-batch per step.  Each
# stage runs forward, sends compressed activations, waits for the gradient
# from downstream, and runs backward.  Compression / decompression sits
# inside the autograd graph so the gradient projection is automatic.
# ---------------------------------------------------------------------------

def step_head(model: HeadStage, batch_x: torch.Tensor, cfg: protocol.Cfg, rcv) -> None:
    h = model(batch_x)                          # (B, T, H), in autograd graph
    c = compress(h, rcv)                        # (B, T, C)
    protocol.send(c.detach(), dst=cfg.next_rank)
    grad_c = protocol.recv(c.shape, c.dtype, src=cfg.next_rank, device=cfg.device)
    torch.autograd.backward(c, grad_tensors=grad_c)


def step_body(model: BodyStage, cfg: protocol.Cfg, rcv, comp_dim: int, B: int, T: int, dtype: torch.dtype) -> None:
    c_in = protocol.recv((B, T, comp_dim), dtype, src=cfg.prev_rank, device=cfg.device)
    c_in.requires_grad_(True)
    h_in = decompress(c_in, rcv)
    h_out = model(h_in)
    c_out = compress(h_out, rcv)
    protocol.send(c_out.detach(), dst=cfg.next_rank)
    grad_c_out = protocol.recv(c_out.shape, c_out.dtype, src=cfg.next_rank, device=cfg.device)
    torch.autograd.backward(c_out, grad_tensors=grad_c_out)
    protocol.send(c_in.grad.detach(), dst=cfg.prev_rank)


def step_tail(model: TailStage, batch_y: torch.Tensor, cfg: protocol.Cfg, rcv, comp_dim: int, B: int, T: int, dtype: torch.dtype) -> torch.Tensor:
    c_in = protocol.recv((B, T, comp_dim), dtype, src=cfg.prev_rank, device=cfg.device)
    c_in.requires_grad_(True)
    h_in = decompress(c_in, rcv)
    loss = model(h_in, batch_y)
    loss.backward()
    protocol.send(c_in.grad.detach(), dst=cfg.prev_rank)
    return loss.detach()


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def lr_at(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return LR * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return LR * 0.5 * (1.0 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", choices=["climbmix", "shakespeare", "smoke"], default="climbmix",
                        help="climbmix=real (needs prepare.py), shakespeare=tiny char-level (auto-downloads), smoke=random tokens.")
    parser.add_argument("--smoke", action="store_true",
                        help="Alias for --data smoke.")
    parser.add_argument("--steps", type=int, default=None, help="Override TOTAL_STEPS.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override BATCH_SIZE.")
    parser.add_argument("--seq-len", type=int, default=None, help="Override SEQ_LEN.")
    parser.add_argument("--warmup", type=int, default=None, help="Override WARMUP_STEPS.")
    args = parser.parse_args()
    if args.smoke:
        args.data = "smoke"

    assert sum(LAYERS_PER_STAGE) == N_LAYERS, "LAYERS_PER_STAGE must sum to N_LAYERS"
    cfg = protocol.init(num_stages=len(LAYERS_PER_STAGE))

    # Same model seed across replicas of the same stage so PowerSGD has
    # something to converge on; different across stages (head != body != tail).
    torch.manual_seed(42 + cfg.stage)

    model = build_stage(cfg.stage).to(cfg.device)
    rcv = build_rcv(HIDDEN_DIM, COMPRESSION_RATE, cfg.device)
    comp_dim = HIDDEN_DIM // COMPRESSION_RATE if rcv is not None else HIDDEN_DIM

    batch_size = args.batch_size if args.batch_size is not None else BATCH_SIZE
    seq_len = args.seq_len if args.seq_len is not None else SEQ_LEN
    warmup_steps = args.warmup if args.warmup is not None else WARMUP_STEPS

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WEIGHT_DECAY)
    psgd = PowerSGD(model.parameters(), POWERSGD_RANK, cfg.dp_group, cfg.device) if cfg.replicas > 1 else None

    # All ranks share the same data seed so head's input and tail's targets line up.
    if args.data == "smoke":
        loader = make_random_loader(batch_size, seq_len, cfg.device, seed=0)
    elif args.data == "shakespeare":
        loader = make_shakespeare_loader(batch_size, seq_len, cfg.device, seed=0)
    else:
        loader = make_climbmix_loader(batch_size, seq_len, cfg.device, seed=0)

    total_steps = args.steps if args.steps is not None else TOTAL_STEPS
    n_params = sum(p.numel() for p in model.parameters())
    if cfg.rank == 0:
        print(f"[rank {cfg.rank}] stage {cfg.stage} ({type(model).__name__}) "
              f"layers={LAYERS_PER_STAGE[cfg.stage]} params={n_params/1e6:.1f}M "
              f"replicas/stage={cfg.replicas} compression={COMPRESSION_RATE}x "
              f"powersgd_rank={POWERSGD_RANK if psgd else 0} steps={total_steps}")

    t0 = time.time()
    for step in range(total_steps):
        x, y = next(loader)
        cur_lr = lr_at(step, warmup_steps, total_steps)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        loss = None
        if cfg.is_head:
            step_head(model, x, cfg, rcv)
        elif cfg.is_tail:
            loss = step_tail(model, y, cfg, rcv, comp_dim, batch_size, seq_len, torch.float32)
        else:
            step_body(model, cfg, rcv, comp_dim, batch_size, seq_len, torch.float32)

        if psgd is not None:
            psgd.step()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if cfg.is_tail and (step % LOG_EVERY == 0 or step == total_steps - 1):
            dt = time.time() - t0
            print(f"step {step:5d} | loss {loss.item():.4f} | lr {cur_lr:.2e} | {dt:.1f}s", flush=True)

    protocol.shutdown()


if __name__ == "__main__":
    main()
