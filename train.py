"""
Train the small GPT on data/corpus.txt.

Steps:
  1. train (or load a cached) byte-level BPE tokenizer,
  2. encode the corpus once and mem-map it as a uint16 token array,
  3. train with AdamW + cosine LR decay, reporting train/val loss,
  4. save a checkpoint (model weights + config) and the tokenizer.

Run:  uv run python train.py
Fast smoke test:  uv run python train.py --max-iters 50 --eval-interval 25
"""

from __future__ import annotations

import argparse
import math
import os
import time

import numpy as np
import torch

from bpe import BPETokenizer
from model import GPT, GPTConfig

ART = "artifacts"


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_tokens(corpus_path: str, vocab_size: int) -> tuple[np.ndarray, BPETokenizer]:
    tok_path = os.path.join(ART, "tokenizer.json")
    tokens_path = os.path.join(ART, f"tokens_v{vocab_size}.npy")

    text = open(corpus_path, encoding="utf-8").read()

    if os.path.exists(tok_path) and os.path.exists(tokens_path):
        tok = BPETokenizer.load(tok_path)
        if tok.vocab_size == vocab_size:
            print(f"[data] using cached tokenizer + tokens ({tokens_path})")
            return np.load(tokens_path), tok

    print(f"[data] training BPE tokenizer to vocab_size={vocab_size} ...")
    t0 = time.time()
    tok = BPETokenizer.train(text, vocab_size=vocab_size, special_tokens=["<|endoftext|>"])
    print(f"[data]   trained in {time.time() - t0:.1f}s, vocab={tok.vocab_size}")
    tok.save(tok_path)

    print("[data] encoding corpus ...")
    t0 = time.time()
    ids = np.array(tok.encode(text), dtype=np.uint16)
    print(f"[data]   {len(ids):,} tokens in {time.time() - t0:.1f}s "
          f"(compression {len(text) / len(ids):.2f} chars/token)")
    np.save(tokens_path, ids)
    return ids, tok


def get_batch(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i:i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, batch_size, device, iters=50):
    model.eval()
    out = {}
    for split, data in (("train", train_data), ("val", val_data)):
        losses = torch.zeros(iters)
        for k in range(iters):
            xb, yb = get_batch(data, cfg.block_size, batch_size, device)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def lr_at(it, max_iters, lr, warmup=100, min_lr_ratio=0.1):
    if it < warmup:
        return lr * (it + 1) / warmup
    if it > max_iters:
        return lr * min_lr_ratio
    ratio = (it - warmup) / max(1, max_iters - warmup)
    coeff = 0.5 * (1 + math.cos(math.pi * ratio))  # 1 -> 0
    return lr * (min_lr_ratio + (1 - min_lr_ratio) * coeff)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=192)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-iters", type=int, default=4000)
    ap.add_argument("--eval-interval", type=int, default=250)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    os.makedirs(ART, exist_ok=True)
    print(f"[init] device={device}")

    ids, tok = build_tokens(args.corpus, args.vocab_size)
    n = len(ids)
    split = int(0.9 * n)
    train_data, val_data = ids[:split], ids[split:]
    print(f"[data] train={len(train_data):,}  val={len(val_data):,} tokens")

    cfg = GPTConfig(
        vocab_size=tok.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = GPT(cfg).to(device)
    print(f"[init] model params: {model.num_params() / 1e6:.2f}M")

    optim = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95)
    )

    t0 = time.time()
    best_val = float("inf")
    for it in range(args.max_iters + 1):
        for g in optim.param_groups:
            g["lr"] = lr_at(it, args.max_iters, args.lr)

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss(model, train_data, val_data, cfg, args.batch_size, device)
            dt = time.time() - t0
            print(f"[iter {it:5d}] train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"lr {optim.param_groups[0]['lr']:.1e}  ({dt:.0f}s)")
            if losses["val"] < best_val:
                best_val = losses["val"]
                torch.save(
                    {"model": model.state_dict(), "config": cfg.__dict__,
                     "val_loss": best_val, "iter": it},
                    os.path.join(ART, "model.pt"),
                )

        if it == args.max_iters:
            break

        xb, yb = get_batch(train_data, cfg.block_size, args.batch_size, device)
        _, loss = model(xb, yb)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    print(f"[done] best val loss {best_val:.3f}  -> {ART}/model.pt")

    # quick generation sanity check
    model.eval()
    start = torch.tensor([tok.encode("\n")], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=240, temperature=0.8)[0].tolist()
    print("\n----- sample -----")
    print(tok.decode(out))
    print("------------------")


if __name__ == "__main__":
    main()
