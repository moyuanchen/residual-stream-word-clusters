"""
bpe-microgpt.py — a small GPT you can read in one sitting, with its own
byte-level BPE tokenizer, trained on a handful of public-domain books.

In the spirit of Karpathy's microgpt: one file, narrated top to bottom, nothing
hidden. The only real dependency is torch (the original microgpt does autograd by
hand in pure Python; here we let torch do the calculus so we can afford a
word-level model on real prose).

Why it exists: a friend ran t-SNE on a char model's *embedding table* and saw no
structure. The interesting structure isn't there — it's in the **residual
stream**, the running vector each Transformer block reads from and writes to.
This file trains the model; `plots/plot.py` reads the residual stream back out
and shows that

  - the embedding table already groups words by *identity / category* (it's
    word2vec-like once tokens are whole words), while
  - the residual stream additionally carries *context* — the same word gets a
    different vector per occurrence, split by sense.

Run:  python bpe-microgpt.py        # trains, writes models/model.pt + tokenizer
Then: python plots/plot.py          # draws the cluster plots

Importing this file (as plot.py does) only defines the classes — training runs
under __main__.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass

import regex as re
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data", "gutenberg.txt")
MODELS = os.path.join(HERE, "models")


# ============================================================================ #
# Let there be a Tokenizer: byte-level BPE                                      #
# ---------------------------------------------------------------------------- #
# We start from the 256 raw bytes and repeatedly glue together the most         #
# frequent adjacent pair. A regex first chops text into "pretokens" (words,     #
# numbers, punctuation, whitespace) so a merge can never cross from "dog" into  #
# ".". Whole frequent words end up as single tokens, which is what makes        #
# "word clusters" a meaningful thing to look at later.                          #
# ============================================================================ #

GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _apply_merge(parts: list[bytes], a: bytes, b: bytes) -> list[bytes]:
    out, i, n = [], 0, len(parts)
    while i < n:
        if i < n - 1 and parts[i] == a and parts[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, vocab=None, merges=None, special_tokens=None):
        self.vocab = dict(vocab if vocab is not None else {i: bytes([i]) for i in range(256)})
        self.merges = list(merges or [])
        self.special_tokens = list(special_tokens or [])
        self._finalize()

    def _finalize(self):
        for tok in self.special_tokens:
            b = tok.encode("utf-8")
            if b not in self.vocab.values():
                self.vocab[len(self.vocab)] = b
        self.token_to_id = {v: k for k, v in self.vocab.items()}
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache: dict[str, list[int]] = {}
        self._pat = re.compile(GPT2_PAT)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def train(cls, text: str, vocab_size: int, special_tokens=None) -> "BPETokenizer":
        special_tokens = special_tokens or []
        pat = re.compile(GPT2_PAT)
        if special_tokens:
            sp = "(" + "|".join(re.escape(s) for s in special_tokens) + ")"
            segs = [s for s in re.split(sp, text) if s and s not in special_tokens]
        else:
            segs = [text]

        from collections import defaultdict
        word_freq: dict[bytes, int] = defaultdict(int)
        for seg in segs:
            for m in pat.finditer(seg):
                word_freq[m.group().encode("utf-8")] += 1

        words = {w: [bytes([c]) for c in w] for w in word_freq}
        pair_counts: dict[tuple, int] = defaultdict(int)
        pair_words: dict[tuple, set] = defaultdict(set)
        for w, freq in word_freq.items():
            for p in zip(words[w], words[w][1:]):
                pair_counts[p] += freq
                pair_words[p].add(w)

        vocab = {i: bytes([i]) for i in range(256)}
        merges: list[tuple] = []
        for _ in range(max(0, vocab_size - 256 - len(special_tokens))):
            if not pair_counts:
                break
            best = max(pair_counts, key=lambda p: (pair_counts[p], p))  # ties -> greater pair
            if pair_counts[best] <= 0:
                break
            a, b = best
            merges.append(best)
            vocab[len(vocab)] = a + b
            for w in list(pair_words[best]):
                toks, freq = words[w], word_freq[w]
                for p in zip(toks, toks[1:]):
                    pair_counts[p] -= freq
                    pair_words[p].discard(w)
                toks = _apply_merge(toks, a, b)
                words[w] = toks
                for p in zip(toks, toks[1:]):
                    pair_counts[p] += freq
                    pair_words[p].add(w)
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    def _encode_pretoken(self, piece: str) -> list[int]:
        if piece in self._cache:
            return self._cache[piece]
        parts = [bytes([c]) for c in piece.encode("utf-8")]
        while len(parts) >= 2:
            best_rank, best_i = None, -1
            for i in range(len(parts) - 1):
                r = self.merge_ranks.get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank, best_i = r, i
            if best_rank is None:
                break
            parts = parts[:best_i] + [parts[best_i] + parts[best_i + 1]] + parts[best_i + 2:]
        ids = [self.token_to_id[p] for p in parts]
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for m in self._pat.finditer(text) for i in self._encode_pretoken(m.group())]

    def encode_with_spans(self, text: str):
        """Encode, plus (pretoken, start_idx, end_idx) for each word so the plots
        can find the token position that *ends* each word."""
        ids, spans = [], []
        for m in self._pat.finditer(text):
            piece = m.group()
            pid = self._encode_pretoken(piece)
            spans.append((piece, len(ids), len(ids) + len(pid)))
            ids.extend(pid)
        return ids, spans

    def decode(self, ids) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path: str):
        with open(path, "w") as f:
            json.dump({"vocab": {str(i): list(b) for i, b in self.vocab.items()},
                       "merges": [[list(a), list(b)] for a, b in self.merges],
                       "special_tokens": self.special_tokens}, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        obj = json.load(open(path))
        return cls(vocab={int(i): bytes(b) for i, b in obj["vocab"].items()},
                   merges=[(bytes(a), bytes(b)) for a, b in obj["merges"]],
                   special_tokens=obj.get("special_tokens", []))


# ============================================================================ #
# Let there be a Model: a small pre-norm GPT                                    #
# ---------------------------------------------------------------------------- #
# The residual stream is the star. It starts as token+position embedding, and   #
# every block ADDS its update back in:                                          #
#       x = x + attn(norm(x));  x = x + mlp(norm(x))                            #
# hidden_states() hands back x at every depth so we can cluster it later.       #
# ============================================================================ #

@dataclass
class GPTConfig:
    vocab_size: int = 4096
    block_size: int = 128
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 192
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head, self.n_embd = cfg.n_head, cfg.n_embd
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        hd = C // self.n_head
        q = q.view(B, T, self.n_head, hd).transpose(1, 2)
        k = k.view(B, T, self.n_head, hd).transpose(1, 2)
        v = v.view(B, T, self.n_head, hd).transpose(1, 2)
        y = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop.p if self.training else 0.0, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.n_embd), CausalSelfAttention(cfg)
        self.ln2, self.mlp = nn.LayerNorm(cfg.n_embd), MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.wte.weight = self.lm_head.weight  # tie
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters()) - self.wpe.weight.numel()

    def _embed(self, idx):
        T = idx.size(1)
        pos = torch.arange(T, device=idx.device)
        return self.drop(self.wte(idx) + self.wpe(pos)[None])

    def forward(self, idx, targets=None):
        x = self._embed(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def hidden_states(self, idx) -> dict:
        out = {}
        x = self._embed(idx)
        out["embed"] = x
        for i, block in enumerate(self.blocks):
            x = block(x)
            out[f"resid_{i}"] = x
        out["final"] = self.ln_f(x)
        return out

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=40):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            idx = torch.cat([idx, torch.multinomial(F.softmax(logits, -1), 1)], dim=1)
        return idx


# ============================================================================ #
# Let there be Training                                                         #
# ============================================================================ #

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_tokens(vocab_size: int):
    os.makedirs(MODELS, exist_ok=True)
    tok_path = os.path.join(MODELS, "tokenizer.json")
    tok_cache = os.path.join(MODELS, f".tokens_v{vocab_size}.npy")
    text = open(DATA, encoding="utf-8").read()
    if os.path.exists(tok_path) and os.path.exists(tok_cache):
        tok = BPETokenizer.load(tok_path)
        if tok.vocab_size == vocab_size:
            print(f"[data] cached tokenizer + tokens ({tok.vocab_size} vocab)")
            return np.load(tok_cache), tok
    print(f"[data] training BPE to vocab={vocab_size} ...")
    t0 = time.time()
    tok = BPETokenizer.train(text, vocab_size, special_tokens=["<|endoftext|>"])
    tok.save(tok_path)
    ids = np.array(tok.encode(text), dtype=np.uint16)
    np.save(tok_cache, ids)
    print(f"[data]   {len(ids):,} tokens, {len(text)/len(ids):.2f} chars/token, "
          f"{time.time()-t0:.0f}s")
    return ids, tok


def get_batch(data, block, bs, device):
    ix = torch.randint(len(data) - block - 1, (bs,))
    x = torch.stack([torch.from_numpy(data[i:i + block].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + block].astype(np.int64)) for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, tr, va, block, bs, device, iters=40):
    model.eval()
    out = {}
    for split, data in (("train", tr), ("val", va)):
        L = torch.zeros(iters)
        for k in range(iters):
            xb, yb = get_batch(data, block, bs, device)
            L[k] = model(xb, yb)[1].item()
        out[split] = L.mean().item()
    model.train()
    return out


def main():
    cfg = GPTConfig()
    batch_size, max_iters, eval_interval, lr, wd = 32, 5000, 250, 3e-4, 0.1
    warmup, seed = 100, 1337
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = get_device()
    print(f"[init] device={device}")

    ids, tok = build_tokens(cfg.vocab_size)
    cfg.vocab_size = tok.vocab_size
    split = int(0.9 * len(ids))
    tr, va = ids[:split], ids[split:]
    print(f"[data] train={len(tr):,} val={len(va):,} tokens")

    model = GPT(cfg).to(device)
    print(f"[init] {model.num_params()/1e6:.2f}M params")
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.95))

    def lr_at(it):
        if it < warmup:
            return lr * (it + 1) / warmup
        r = (it - warmup) / max(1, max_iters - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, r))))

    t0, best = time.time(), float("inf")
    for it in range(max_iters + 1):
        for g in optim.param_groups:
            g["lr"] = lr_at(it)
        if it % eval_interval == 0 or it == max_iters:
            L = estimate_loss(model, tr, va, cfg.block_size, batch_size, device)
            print(f"[iter {it:5d}] train {L['train']:.3f}  val {L['val']:.3f}  "
                  f"({time.time()-t0:.0f}s)")
            if L["val"] < best:
                best = L["val"]
                torch.save({"model": model.state_dict(), "config": cfg.__dict__,
                            "val_loss": best, "iter": it}, os.path.join(MODELS, "model.pt"))
        if it == max_iters:
            break
        xb, yb = get_batch(tr, cfg.block_size, batch_size, device)
        loss = model(xb, yb)[1]
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()

    print(f"[done] best val {best:.3f}  -> models/model.pt")
    model.eval()
    start = torch.tensor([tok.encode("\n")], dtype=torch.long, device=device)
    print("\n----- sample -----")
    print(tok.decode(model.generate(start, 240)[0].tolist()))
    print("------------------")


if __name__ == "__main__":
    main()
