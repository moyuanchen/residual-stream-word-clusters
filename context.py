"""
Where the residual stream genuinely beats the embedding table: *context*.

The embedding table has exactly one vector per word, so it can never tell
"his last will and testament" from "she will go" -- both are the same point.
The residual stream gives a *different* vector for every occurrence, because
each one has attended over a different left context.

For a few words that carry more than one role/sense in 19th-century prose, this
script:
  1. collects the residual vector at *every* occurrence (not averaged),
  2. clusters those per-occurrence vectors (k-means, k=2),
  3. prints example context snippets from each cluster.

If the residual stream encodes context, the clusters come out as coherent
senses -- something the single embedding point cannot do, by construction.

Run:  uv run python context.py
"""

from __future__ import annotations

import argparse
import os
from collections import defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE

from bpe import BPETokenizer
from model import GPT, GPTConfig

ART = "artifacts"
FIG = "figures"

# words with more than one role/sense in this corpus
DEFAULT_WORDS = ["will", "state", "mind", "round", "like", "present", "good", "light"]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(device):
    ckpt = torch.load(os.path.join(ART, "model.pt"), map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.load(os.path.join(ART, "tokenizer.json"))
    return model, tok, cfg


def collect_occurrences(model, tok, text, device, layer, words, min_ctx=24, max_per=300):
    block = model.cfg.block_size
    ids, spans = tok.encode_with_spans(text)
    ids = np.asarray(ids, dtype=np.int64)
    targets = set(words)

    n_win = len(ids) // block
    # for each window, list of (word, local_idx, global_end)
    by_win: dict[int, list[tuple[str, int, int]]] = defaultdict(list)
    seen: dict[str, int] = defaultdict(int)
    for piece, start, end in spans:
        key = piece.strip().lower()
        if key not in targets:
            continue
        ge = end - 1
        k = ge // block
        if k >= n_win or start < k * block:
            continue
        local = ge - k * block
        if local < min_ctx:
            continue
        if seen[key] >= max_per:
            continue
        seen[key] += 1
        by_win[k].append((key, local, ge))

    vecs: dict[str, list[np.ndarray]] = defaultdict(list)
    snips: dict[str, list[str]] = defaultdict(list)
    windows = sorted(by_win)
    B = 128
    for b0 in range(0, len(windows), B):
        batch_wins = windows[b0:b0 + B]
        batch = np.stack([ids[k * block:(k + 1) * block] for k in batch_wins])
        xb = torch.from_numpy(batch).to(device)
        h = model.hidden_states(xb)[layer].float().cpu().numpy()
        for row, k in enumerate(batch_wins):
            for key, local, ge in by_win[k]:
                vecs[key].append(h[row, local])
                lo = max(0, ge - 10)
                snippet = tok.decode(ids[lo:ge + 3].tolist())
                snips[key].append(" ".join(snippet.split()))
    return vecs, snips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--analysis-mb", type=float, default=5.0)
    ap.add_argument("--layer", default="final")
    ap.add_argument("--words", nargs="*", default=DEFAULT_WORDS)
    ap.add_argument("--show", nargs="*", default=["like", "present"],
                    help="words to draw a per-occurrence t-SNE for")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    device = get_device()
    model, tok, cfg = load_model(device)
    layer = args.layer
    print(f"[load] layer={layer}  layers={cfg.n_layer} d={cfg.n_embd}")

    full = open(args.corpus, encoding="utf-8").read()
    text = full[-int(args.analysis_mb * 1024 * 1024):]
    vecs, snips = collect_occurrences(model, tok, text, device, layer, args.words)

    print(f"\n=== per-occurrence sense clusters @ {layer} (k-means, k=2) ===")
    for w in args.words:
        X = np.array(vecs.get(w, []))
        if len(X) < 30:
            print(f"\n  '{w}': only {len(X)} occurrences, skipping")
            continue
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xn)
        labels = km.labels_
        print(f"\n  '{w}'  ({len(X)} occurrences)")
        for c in (0, 1):
            members = [i for i in range(len(X)) if labels[i] == c]
            # examples closest to the cluster centroid
            cen = Xn[members].mean(0)
            order = sorted(members, key=lambda i: -float(Xn[i] @ cen))
            print(f"    cluster {c} (n={len(members)}):")
            for i in order[:4]:
                print(f"        ...{snips[w][i]}")

    # per-occurrence t-SNE for the showcase words
    show = [w for w in args.show if len(vecs.get(w, [])) >= 30]
    if show:
        fig, axes = plt.subplots(1, len(show), figsize=(8 * len(show), 7))
        if len(show) == 1:
            axes = [axes]
        for ax, w in zip(axes, show):
            X = np.array(vecs[w])
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
            km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xn)
            Z = TSNE(n_components=2, metric="cosine", init="random",
                     perplexity=min(30, max(5, len(X) // 5)),
                     random_state=0, learning_rate="auto").fit_transform(Xn)
            ax.scatter(Z[:, 0], Z[:, 1], s=24, c=km.labels_, cmap="coolwarm", alpha=0.75)
            # annotate a handful of points with their context
            for i in range(0, len(X), max(1, len(X) // 12)):
                ax.annotate(snips[w][i][-28:], (Z[i, 0], Z[i, 1]), fontsize=6, alpha=0.8)
            ax.set_title(f"'{w}': {len(X)} occurrences of one word, residual @ {layer}",
                         fontsize=11)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle("One word, many residual vectors: context splits a single embedding point",
                     fontsize=13)
        fig.tight_layout()
        p = os.path.join(FIG, "context_per_occurrence.png")
        fig.savefig(p, dpi=140); plt.close(fig)
        print(f"\n[fig] {p}")


if __name__ == "__main__":
    main()
