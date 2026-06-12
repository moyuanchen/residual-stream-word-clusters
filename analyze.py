"""
The point of the whole repo.

Ian clustered the *static token-embedding table* of a Shakespeare char-model and
found no structure. The fix isn't more data or fewer dimensions -- it's
clustering the wrong tensor. A token's embedding is context-free (one fixed
vector per id). The thing that actually carries word meaning is the *residual
stream*: the vector at a token's position after it has attended over its left
context, layer by layer.

This script:
  1. loads the trained GPT + BPE tokenizer,
  2. for a few hundred frequent words, collects the residual-stream vector at
     each occurrence's final sub-token (averaged over occurrences) at every
     layer,
  3. measures how well those vectors separate by part-of-speech-ish category
     (silhouette, cosine) -- embedding vs each residual layer,
  4. draws t-SNE maps: the static-embedding baseline (Ian's) next to the
     residual-stream version,
  5. prints nearest neighbours for a few probe words so you can read the
     difference directly.

Run:  uv run python analyze.py
"""

from __future__ import annotations

import argparse
import os
from collections import Counter, defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from bpe import BPETokenizer
from model import GPT, GPTConfig

ART = "artifacts"
FIG = "figures"

# Curated lexicon used only for *colouring* and for the separation score.
# The clusters themselves are produced by the model, not by these lists.
CATEGORIES = {
    "pronoun": {"i", "you", "he", "she", "it", "we", "they", "him", "her", "them",
                "his", "my", "your", "their", "me", "us", "myself", "himself"},
    "function": {"the", "a", "an", "of", "to", "in", "on", "at", "by", "for",
                 "with", "from", "and", "or", "but", "as", "that", "this", "if",
                 "so", "than", "then", "not", "no", "which", "while", "when",
                 "into", "upon", "about", "out", "up", "down", "over"},
    "verb": {"said", "cried", "replied", "asked", "answered", "exclaimed",
             "thought", "knew", "saw", "looked", "came", "went", "turned",
             "took", "made", "told", "felt", "seemed", "began", "found",
             "is", "was", "were", "are", "had", "has", "have", "been", "be"},
    "punct": {".", ",", ";", ":", "!", "?", "'", '"', "--", "-"},
}
WORD_TO_CAT = {w: c for c, ws in CATEGORIES.items() for w in ws}
CAT_COLOR = {"pronoun": "#d62728", "function": "#1f77b4", "verb": "#2ca02c",
             "punct": "#ff7f0e", "other": "#bbbbbb"}

PROBE_WORDS = ["she", "he", "ship", "sea", "love", "death", "said", "house",
               "money", "fear", "the", "and"]


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(device: str) -> tuple[GPT, BPETokenizer]:
    ckpt = torch.load(os.path.join(ART, "model.pt"), map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.load(os.path.join(ART, "tokenizer.json"))
    print(f"[load] model val_loss={ckpt.get('val_loss'):.3f} "
          f"layers={cfg.n_layer} d={cfg.n_embd}  vocab={tok.vocab_size}")
    return model, tok


def categorize(word: str) -> str:
    return WORD_TO_CAT.get(word, "other")


def is_word(piece: str) -> bool:
    s = piece.strip()
    return bool(s) and all(c.isalpha() or c == "'" for c in s)


def is_punct(piece: str) -> bool:
    s = piece.strip()
    return s in CATEGORIES["punct"]


def collect(model, tok, text, device, top_k, min_ctx, max_occ):
    """
    Returns:
      words   : list[str] of length K (selected target words/punct)
      layers  : list[str] of layer keys, e.g. ['embed','resid_0',...,'final']
      reps    : dict layer -> (K, C) array of mean residual vectors
    """
    block = model.cfg.block_size
    ids, spans = tok.encode_with_spans(text)
    ids = np.asarray(ids, dtype=np.int64)

    # pick targets: most frequent words + punctuation
    freq = Counter()
    for piece, _, _ in spans:
        if is_word(piece):
            freq[piece.strip().lower()] += 1
        elif is_punct(piece):
            freq[piece.strip()] += 1
    targets = {w for w, _ in freq.most_common(top_k)}
    # always include the curated/probe words if present
    for w in set(WORD_TO_CAT) | set(PROBE_WORDS):
        if freq.get(w, 0) >= 5:
            targets.add(w)

    # group spans by the non-overlapping window they fall in
    n_win = len(ids) // block
    spans_by_win: dict[int, list[tuple[str, int]]] = defaultdict(list)
    for piece, start, end in spans:
        key = piece.strip().lower() if is_word(piece) else piece.strip()
        if key not in targets:
            continue
        ge = end - 1                 # final sub-token of the word
        k = ge // block
        if k >= n_win:
            continue
        if start < k * block:        # word straddles a window edge -> skip
            continue
        local = ge - k * block
        if local < min_ctx:          # too little left context -> skip
            continue
        spans_by_win[k].append((key, local))

    layer_keys = ["embed"] + [f"resid_{i}" for i in range(model.cfg.n_layer)] + ["final"]
    sums = {lk: defaultdict(lambda: np.zeros(model.cfg.n_embd, dtype=np.float64)) for lk in layer_keys}
    counts: dict[str, int] = defaultdict(int)

    windows = sorted(spans_by_win)
    B = 128
    for b0 in range(0, len(windows), B):
        batch_wins = windows[b0:b0 + B]
        batch = np.stack([ids[k * block:(k + 1) * block] for k in batch_wins])
        xb = torch.from_numpy(batch).to(device)
        hs = model.hidden_states(xb)  # dict lk -> (B, T, C)
        hs = {lk: v.float().cpu().numpy() for lk, v in hs.items()}
        for row, k in enumerate(batch_wins):
            for key, local in spans_by_win[k]:
                if counts[key] >= max_occ:
                    continue
                for lk in layer_keys:
                    sums[lk][key] += hs[lk][row, local]
                counts[key] += 1

    words = sorted(w for w in targets if counts.get(w, 0) >= 5)
    reps = {}
    for lk in layer_keys:
        reps[lk] = np.stack([sums[lk][w] / counts[w] for w in words])
    print(f"[collect] {len(words)} words, "
          f"{sum(counts[w] for w in words):,} occurrences used")
    return words, layer_keys, reps, counts


def static_embeddings(model, tok, words, device) -> np.ndarray:
    """Ian's baseline: the embedding-table vector for each word (mean of its
    sub-token rows, using the leading-space form as it appears mid-text)."""
    wte = model.wte.weight.detach().float().cpu().numpy()
    out = []
    for w in words:
        if w in CATEGORIES["punct"]:
            ids = tok.encode(w)
        else:
            ids = tok.encode(" " + w)
        out.append(wte[ids].mean(axis=0))
    return np.stack(out)


def separation_scores(words, reps, embed):
    """Silhouette (cosine) over curated categories: higher = better separation."""
    cats = np.array([categorize(w) for w in words])
    mask = cats != "other"
    labels = cats[mask]
    if len(set(labels)) < 2:
        return {}
    scores = {"embedding(table)": silhouette_score(embed[mask], labels, metric="cosine")}
    for lk, X in reps.items():
        scores[lk] = silhouette_score(X[mask], labels, metric="cosine")
    return scores


def nearest(words, X, probe, k=6):
    if probe not in words:
        return []
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    i = words.index(probe)
    sims = Xn @ Xn[i]
    order = np.argsort(-sims)
    return [(words[j], float(sims[j])) for j in order if j != i][:k]


def tsne_plot(ax, words, X, title, label_top=70):
    n = len(words)
    Z = TSNE(n_components=2, metric="cosine", init="pca",
             perplexity=min(30, max(5, n // 4)), random_state=0,
             learning_rate="auto").fit_transform(X)
    cats = [categorize(w) for w in words]
    for cat in ["other", "function", "pronoun", "verb", "punct"]:
        idx = [i for i, c in enumerate(cats) if c == cat]
        if idx:
            ax.scatter(Z[idx, 0], Z[idx, 1], s=16, c=CAT_COLOR[cat],
                       label=cat, alpha=0.8, edgecolors="none")
    # label a readable subset (curated words + a few others)
    order = sorted(range(n), key=lambda i: (categorize(words[i]) == "other", i))
    for i in order[:label_top]:
        ax.annotate(words[i], (Z[i, 0], Z[i, 1]), fontsize=6.5, alpha=0.85)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([]); ax.set_yticks([])
    return Z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="data/corpus.txt")
    ap.add_argument("--analysis-mb", type=float, default=1.5,
                    help="size of the held-out tail used to gather contexts")
    ap.add_argument("--top-k", type=int, default=220)
    ap.add_argument("--min-ctx", type=int, default=24)
    ap.add_argument("--max-occ", type=int, default=400)
    ap.add_argument("--layer", default="auto",
                    help="residual layer to put beside the embedding map")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    device = get_device()
    model, tok = load_model(device)

    # use the tail of the corpus as the (roughly held-out) analysis text
    full = open(args.corpus, encoding="utf-8").read()
    n_chars = int(args.analysis_mb * 1024 * 1024)
    text = full[-n_chars:]

    words, layer_keys, reps, counts = collect(
        model, tok, text, device, args.top_k, args.min_ctx, args.max_occ
    )
    embed = static_embeddings(model, tok, words, device)

    # ---- quantitative: separation by category --------------------------- #
    scores = separation_scores(words, reps, embed)
    print("\n=== category separation (silhouette, cosine; higher is better) ===")
    for name, s in scores.items():
        bar = "#" * max(0, int((s + 0.1) * 80))
        print(f"  {name:>16}: {s:+.3f}  {bar}")

    # choose the residual layer to showcase: best-separating one
    if args.layer == "auto":
        resid_only = {k: v for k, v in scores.items() if k.startswith("resid_") or k == "final"}
        best_layer = max(resid_only, key=resid_only.get)
    else:
        best_layer = args.layer
    print(f"\n[plot] showcasing residual layer: {best_layer}")

    # ---- nearest neighbours: read the difference directly --------------- #
    print("\n=== nearest neighbours (cosine) ===")
    for w in PROBE_WORDS:
        emb_nn = nearest(words, embed, w, k=5)
        res_nn = nearest(words, reps[best_layer], w, k=5)
        if not emb_nn and not res_nn:
            continue
        print(f"\n  '{w}'")
        print("    embedding :", ", ".join(f"{x}" for x, _ in emb_nn))
        print(f"    {best_layer:<9} :", ", ".join(f"{x}" for x, _ in res_nn))

    # ---- figure 1: embedding vs residual t-SNE -------------------------- #
    fig, axes = plt.subplots(1, 2, figsize=(20, 9))
    tsne_plot(axes[0], words, embed,
              "Static token embeddings (Ian's setup, but on BPE words)")
    tsne_plot(axes[1], words, reps[best_layer],
              f"Residual stream @ {best_layer} (averaged over occurrences)")
    axes[1].legend(loc="upper right", fontsize=9, markerscale=1.5)
    fig.suptitle("At the WORD level both cluster by category -- a BPE word token's "
                 "embedding is already word2vec-like", fontsize=13)
    fig.tight_layout()
    p1 = os.path.join(FIG, "tsne_embedding_vs_residual.png")
    fig.savefig(p1, dpi=140); plt.close(fig)
    print(f"\n[fig] {p1}")

    # ---- figure 1b: separation by layer (the honest quantitative story) - #
    order_keys = ["embedding(table)", "embed"] + \
                 [f"resid_{i}" for i in range(model.cfg.n_layer)] + ["final"]
    order_keys = [k for k in order_keys if k in scores]
    yvals = [scores[k] for k in order_keys]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#888888"] + ["#1f77b4"] * (len(order_keys) - 1)
    ax.bar(range(len(order_keys)), yvals, color=colors)
    ax.axhline(scores["embedding(table)"], color="#888888", ls="--", lw=1,
               label="embedding table")
    ax.set_xticks(range(len(order_keys)))
    ax.set_xticklabels(order_keys, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("silhouette (cosine) by POS-ish category")
    ax.set_title("Category separation peaks in EARLY layers and fades with depth\n"
                 "(deep layers re-tool the residual toward next-token prediction)",
                 fontsize=11)
    ax.legend(fontsize=9)
    fig.tight_layout()
    p1b = os.path.join(FIG, "silhouette_by_layer.png")
    fig.savefig(p1b, dpi=140); plt.close(fig)
    print(f"[fig] {p1b}")

    # ---- figure 2: structure emerging with depth ------------------------ #
    show = ["embed", f"resid_{model.cfg.n_layer // 2 - 1}", "final"]
    show = [s for s in show if s in reps]
    fig, axes = plt.subplots(1, len(show), figsize=(7 * len(show), 7))
    if len(show) == 1:
        axes = [axes]
    for ax, lk in zip(axes, show):
        s = scores.get(lk, float("nan"))
        tsne_plot(ax, words, reps[lk], f"{lk}  (silhouette {s:+.2f})", label_top=40)
    fig.suptitle("Same words, deeper layers: POS-ish category structure is sharpest "
                 "early and blurs by the final layer", fontsize=13)
    fig.tight_layout()
    p2 = os.path.join(FIG, "tsne_depth.png")
    fig.savefig(p2, dpi=140); plt.close(fig)
    print(f"[fig] {p2}")

    # ---- figure 3: cosine heatmaps for the probe words ------------------ #
    probes = [w for w in PROBE_WORDS if w in words]
    if len(probes) >= 4:
        idx = [words.index(w) for w in probes]
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
        for ax, (name, X) in zip(axes, [("embedding table", embed),
                                        (f"residual {best_layer}", reps[best_layer])]):
            Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
            M = Xn[idx] @ Xn[idx].T
            im = ax.imshow(M, cmap="viridis", vmin=-0.2, vmax=1.0)
            ax.set_xticks(range(len(probes))); ax.set_xticklabels(probes, rotation=90, fontsize=8)
            ax.set_yticks(range(len(probes))); ax.set_yticklabels(probes, fontsize=8)
            ax.set_title(name, fontsize=11)
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle("Cosine similarity between probe words", fontsize=13)
        fig.tight_layout()
        p3 = os.path.join(FIG, "cosine_probes.png")
        fig.savefig(p3, dpi=140); plt.close(fig)
        print(f"[fig] {p3}")

    print("\n[done] figures written to figures/")


if __name__ == "__main__":
    main()
