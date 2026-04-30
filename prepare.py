"""
One-time data preparation, lifted from karpathy/autoresearch.

    python prepare.py                  # 10 train shards + 1 val shard + BPE
    python prepare.py --num-shards 2   # smallest viable run

Downloads parquet shards from the public mirror of Karpathy's `climbmix-400b-shuffle`
on HuggingFace (no token required) and trains an 8192-vocab BPE tokenizer with
`rustbpe`.  Outputs cached in `~/.cache/nano-protocol/`.

Differences from autoresearch's prepare.py:
- Cache dir renamed.
- `make_dataloader` takes a `device` argument so it works on CPU / MPS / CUDA.
- `evaluate_bpb` removed (not needed for the protocol demo).
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
import time
from multiprocessing import Pool

import torch

CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "nano-protocol")
DATA_DIR = os.path.join(CACHE_DIR, "data")
TOKENIZER_DIR = os.path.join(CACHE_DIR, "tokenizer")
BASE_URL = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main"
MAX_SHARD = 6542
VAL_SHARD = MAX_SHARD
VAL_FILENAME = f"shard_{VAL_SHARD:05d}.parquet"
VOCAB_SIZE = 8192

SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
SPECIAL_TOKENS = [f"<|reserved_{i}|>" for i in range(4)]
BOS_TOKEN = "<|reserved_0|>"


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def _download_one(index: int) -> bool:
    import requests
    filename = f"shard_{index:05d}.parquet"
    filepath = os.path.join(DATA_DIR, filename)
    if os.path.exists(filepath):
        return True
    url = f"{BASE_URL}/{filename}"
    for attempt in range(1, 6):
        try:
            r = requests.get(url, stream=True, timeout=30)
            r.raise_for_status()
            tmp = filepath + ".tmp"
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.rename(tmp, filepath)
            print(f"  downloaded {filename}")
            return True
        except Exception as e:
            print(f"  attempt {attempt}/5 failed for {filename}: {e}")
            for path in [filepath + ".tmp", filepath]:
                if os.path.exists(path):
                    try: os.remove(path)
                    except OSError: pass
            if attempt < 5:
                time.sleep(2 ** attempt)
    return False


def download_data(num_shards: int, workers: int = 8) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    ids = list(range(min(num_shards, MAX_SHARD)))
    if VAL_SHARD not in ids:
        ids.append(VAL_SHARD)
    existing = sum(1 for i in ids if os.path.exists(os.path.join(DATA_DIR, f"shard_{i:05d}.parquet")))
    if existing == len(ids):
        print(f"data: {len(ids)} shards already in {DATA_DIR}")
        return
    print(f"data: downloading {len(ids) - existing} shards ({existing} cached)")
    with Pool(processes=max(1, min(workers, len(ids) - existing))) as pool:
        results = pool.map(_download_one, ids)
    print(f"data: {sum(results)}/{len(ids)} ready in {DATA_DIR}")


# ---------------------------------------------------------------------------
# Tokenizer training
# ---------------------------------------------------------------------------

def _list_parquet():
    files = sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".parquet") and not f.endswith(".tmp"))
    return [os.path.join(DATA_DIR, f) for f in files]


def _train_text_iter(max_chars: int = 1_000_000_000, doc_cap: int = 10_000):
    import pyarrow.parquet as pq
    paths = [p for p in _list_parquet() if not p.endswith(VAL_FILENAME)]
    nchars = 0
    for fp in paths:
        pf = pq.ParquetFile(fp)
        for rg_idx in range(pf.num_row_groups):
            rg = pf.read_row_group(rg_idx)
            for text in rg.column("text").to_pylist():
                doc = text[:doc_cap] if len(text) > doc_cap else text
                nchars += len(doc)
                yield doc
                if nchars >= max_chars:
                    return


def train_tokenizer() -> None:
    import rustbpe
    import tiktoken
    pkl = os.path.join(TOKENIZER_DIR, "tokenizer.pkl")
    if os.path.exists(pkl):
        print(f"tokenizer: already trained at {TOKENIZER_DIR}")
        return
    os.makedirs(TOKENIZER_DIR, exist_ok=True)
    if len(_list_parquet()) < 2:
        print("tokenizer: need >= 2 shards.  Run prepare.py with more shards.")
        sys.exit(1)
    print("tokenizer: training BPE...")
    t0 = time.time()
    tok = rustbpe.Tokenizer()
    tok.train_from_iterator(_train_text_iter(), VOCAB_SIZE - len(SPECIAL_TOKENS), pattern=SPLIT_PATTERN)
    pattern = tok.get_pattern()
    mergeable = {bytes(k): v for k, v in tok.get_mergeable_ranks()}
    offset = len(mergeable)
    specials = {n: offset + i for i, n in enumerate(SPECIAL_TOKENS)}
    enc = tiktoken.Encoding(name="rustbpe", pat_str=pattern, mergeable_ranks=mergeable, special_tokens=specials)
    with open(pkl, "wb") as f:
        pickle.dump(enc, f)
    print(f"tokenizer: trained in {time.time() - t0:.1f}s, vocab={enc.n_vocab}, saved to {pkl}")


# ---------------------------------------------------------------------------
# Runtime objects (imported by train.py)
# ---------------------------------------------------------------------------

class Tokenizer:
    def __init__(self, enc):
        self.enc = enc
        self.bos_token_id = enc.encode_single_token(BOS_TOKEN)

    @classmethod
    def from_directory(cls, tokenizer_dir: str = TOKENIZER_DIR):
        with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
            return cls(pickle.load(f))

    def get_bos_token_id(self) -> int: return self.bos_token_id
    def get_vocab_size(self) -> int: return self.enc.n_vocab

    def encode(self, text, prepend=None, num_threads: int = 8):
        if prepend is not None:
            prep = prepend if isinstance(prepend, int) else self.enc.encode_single_token(prepend)
        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None: ids.insert(0, prep)
            return ids
        ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
        if prepend is not None:
            for row in ids: row.insert(0, prep)
        return ids


def _doc_batches(split: str, batch: int = 128):
    import pyarrow.parquet as pq
    paths = _list_parquet()
    assert paths, "No parquet files; run prepare.py first."
    val = os.path.join(DATA_DIR, VAL_FILENAME)
    paths = [p for p in paths if p != val] if split == "train" else [val]
    assert paths, f"No {split} shards."
    while True:
        for fp in paths:
            pf = pq.ParquetFile(fp)
            for rg_idx in range(pf.num_row_groups):
                rg = pf.read_row_group(rg_idx)
                docs = rg.column("text").to_pylist()
                for i in range(0, len(docs), batch):
                    yield docs[i:i + batch]


def make_dataloader(tokenizer: Tokenizer, B: int, T: int, split: str,
                    device: torch.device, seed: int = 0, buffer_size: int = 256):
    """BOS-aligned best-fit packing dataloader.  Yields (inputs, targets, epoch).

    Identical pseudo-determinism on every rank (same seed -> same packing
    order) so we don't need to send labels over the pipeline.
    """
    cap = T + 1
    bos = tokenizer.get_bos_token_id()
    batches = _doc_batches(split)
    buf: list = []
    epoch = 1

    row_buffer = torch.empty((B, cap), dtype=torch.long)
    while True:
        for r in range(B):
            pos = 0
            while pos < cap:
                while len(buf) < buffer_size:
                    docs = next(batches)
                    buf.extend(tokenizer.encode(docs, prepend=bos))
                remaining = cap - pos
                best_idx, best_len = -1, 0
                for i, d in enumerate(buf):
                    dl = len(d)
                    if dl <= remaining and dl > best_len:
                        best_idx, best_len = i, dl
                if best_idx >= 0:
                    d = buf.pop(best_idx)
                    row_buffer[r, pos:pos + len(d)] = torch.tensor(d, dtype=torch.long)
                    pos += len(d)
                else:
                    short = min(range(len(buf)), key=lambda i: len(buf[i]))
                    d = buf.pop(short)
                    row_buffer[r, pos:pos + remaining] = torch.tensor(d[:remaining], dtype=torch.long)
                    pos += remaining
        x = row_buffer[:, :-1].contiguous().to(device)
        y = row_buffer[:, 1:].contiguous().to(device)
        yield x, y, epoch


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--download-workers", type=int, default=8)
    args = parser.parse_args()

    print(f"cache: {CACHE_DIR}")
    download_data(args.num_shards, args.download_workers)
    train_tokenizer()
    print("done.")
