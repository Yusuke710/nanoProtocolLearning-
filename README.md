# nano-protocol

The smallest readable implementation of [Pluralis Research's Protocol
Learning](https://github.com/PluralisResearch/node0) — three peers in a
pipeline, compressed activations between them, PowerSGD compressed
gradients within each stage.  Built in the spirit of nanoGPT: edit one
file (`train.py`) to change the recipe.

## Files

| File          | Role |
| ------------- | ---- |
| `train.py`    | Model, subspace activation compression, PowerSGD, training loop, all hyperparameters.  This is the file a research agent edits. |
| `protocol.py` | Networking plumbing: `init_process_group`, point-to-point send/recv, all-reduce.  ~100 lines, stable. |
| `prepare.py`  | One-time data prep, lifted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch): download `climbmix-400b-shuffle` parquet shards (no HF token) and train an 8192-vocab BPE. |

## Install

```bash
pip install torch requests pyarrow tiktoken rustbpe
```

`rustbpe` is only needed for `prepare.py`; smoke tests work without it.

## Smoke test (Mac, no data download)

```bash
torchrun --nproc_per_node=3 --standalone train.py --smoke --steps 20
```

Three CPU processes form a 3-stage pipeline of a ~50M-param Llama-style model.
Random tokens, just to verify that activations and gradients flow correctly
across stages.

## Real training

```bash
python prepare.py --num-shards 2                       # ~60MB download
torchrun --nproc_per_node=3 --standalone train.py
```

## Multi-GPU box

Same command — `protocol.py` auto-selects NCCL when CUDA is available and
maps each rank to its own GPU:

```bash
torchrun --nproc_per_node=3 --standalone train.py
```

## Adding data-parallel within each stage

```bash
# 6 ranks = 3 stages * 2 replicas per stage.  PowerSGD all-reduces gradients
# inside each stage's 2-rank group.
torchrun --nproc_per_node=6 --standalone train.py
```

In this case set `LAYERS_PER_STAGE` to keep `len(LAYERS_PER_STAGE) * replicas == nproc_per_node`.

## What "Protocol Learning" actually is, in code

1. **Subspace activation compression** (`train.py`, `compress`/`decompress`).
   A fixed orthonormal projection `rcv` of shape `(HIDDEN_DIM, HIDDEN_DIM/COMPRESSION_RATE)`,
   shared by every stage via a deterministic seed.  Stage `s` sends
   `h @ rcv`, stage `s+1` reconstructs `h' = c @ rcv.T`.  Backward is symmetric
   and handled by autograd — gradients are projected by the same matrix on
   the way back.

2. **PowerSGD gradient compression** (`train.py`, `class PowerSGD`).
   For each compressible weight gradient `G ∈ ℝ^{m×n}`, factor it as
   `G ≈ P Qᵀ` with `P ∈ ℝ^{m×r}`, `Q ∈ ℝ^{n×r}` (r small, e.g. 16).
   Two all-reduces per step on the small factors instead of one giant
   all-reduce on `G`.  Error feedback (`E += G - G_approx`) prevents the
   low rank from biasing convergence.

3. **Pipeline plumbing** (`protocol.py`).
   `dist.send` / `dist.recv` for cross-stage activation passing,
   `dist.all_reduce` for within-stage gradient averaging.  Backend is
   `gloo` on Mac/CPU, `nccl` on CUDA.

## Knobs (top of `train.py`)

```python
HIDDEN_DIM        = 768          # model width (matches autoresearch)
N_LAYERS          = 8            # total transformer blocks
LAYERS_PER_STAGE  = [3, 3, 2]    # how blocks are split across the 3 stages
COMPRESSION_RATE  = 8            # 1 = no compression, 8 = send 1/8 the bytes
POWERSGD_RANK     = 16           # 0 = no PowerSGD, vanilla all-reduce instead
```

Tweak any of these to study the convergence/bandwidth tradeoff.
