"""
Read the trained model's residual stream back out and draw the clusters.

Two pictures, which together make the point my friend's char-model t-SNE missed:

  clusters_embedding_vs_residual.png
      A few hand-picked *semantic* categories (family, body, emotion, titles,
      logical words, time). Both the static embedding table AND the residual
      stream group these words by category -- because a whole-word token's
      embedding is already word2vec-like.

  context_per_occurrence.png
      The thing only the residual stream can do: ONE word, a different vector at
      every occurrence, splitting by sense/context. The embedding table is a
      single point per word and physically cannot represent this.

Run (after training):  python plots/plot.py
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

# ---- load the model classes from the (hyphenated) trainer file -------------- #
ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("bpe_microgpt", ROOT / "bpe-microgpt.py")
bm = importlib.util.module_from_spec(spec)
sys.modules["bpe_microgpt"] = bm   # so @dataclass can resolve GPTConfig's module
spec.loader.exec_module(bm)
BPETokenizer, GPT, GPTConfig, get_device = bm.BPETokenizer, bm.GPT, bm.GPTConfig, bm.get_device

MODELS = ROOT / "models"
DATA = ROOT / "data" / "gutenberg.txt"
OUT = ROOT / "plots"

# ---- the semantic categories (chosen to actually occur in 1800s prose) ------ #
CATEGORIES = {
    "family":  ["father", "mother", "brother", "sister", "son", "daughter",
                "wife", "husband", "aunt", "uncle"],
    "body":    ["hand", "eyes", "face", "head", "heart", "arm", "lips", "hair",
                "voice", "cheek"],
    "emotion": ["love", "fear", "joy", "hope", "grief", "anger", "sorrow",
                "pleasure", "pride", "shame"],
    "title":   ["Mr", "Mrs", "Miss", "Sir", "Lady", "Lord", "Madam", "Captain",
                "Doctor", "Colonel"],
    "logical": ["and", "but", "or", "if", "because", "though", "although",
                "while", "unless", "whether"],
    "time":    ["day", "night", "morning", "evening", "hour", "year", "week",
                "month", "moment", "season"],
}
COLORS = {"family": "#d62728", "body": "#1f77b4", "emotion": "#2ca02c",
          "title": "#9467bd", "logical": "#ff7f0e", "time": "#17becf"}

WORD2CAT = {w.lower(): c for c, ws in CATEGORIES.items() for w in ws}
DISPLAY = {w.lower(): w for ws in CATEGORIES.values() for w in ws}

LABEL_FS = 14   # the friend said the labels were too small -- make them big
TITLE_FS = 17


def load_model(device):
    ckpt = torch.load(MODELS / "model.pt", map_location=device)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = BPETokenizer.load(str(MODELS / "tokenizer.json"))
    print(f"[load] val_loss={ckpt.get('val_loss'):.3f}  layers={cfg.n_layer} d={cfg.n_embd}")
    return model, tok, cfg


# ---------------------------------------------------------------------------- #
# collect the residual stream for the category words                           #
# ---------------------------------------------------------------------------- #
def collect_category_reps(model, tok, text, device, min_ctx=24, max_occ=400):
    block = model.cfg.block_size
    ids, spans = tok.encode_with_spans(text)
    ids = np.asarray(ids, dtype=np.int64)
    n_win = len(ids) // block
    targets = set(WORD2CAT)

    by_win = defaultdict(list)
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
        by_win[k].append((key, local))

    layer_keys = ["embed"] + [f"resid_{i}" for i in range(model.cfg.n_layer)] + ["final"]
    sums = {lk: defaultdict(lambda: np.zeros(model.cfg.n_embd)) for lk in layer_keys}
    counts = Counter()
    windows = sorted(by_win)
    for b0 in range(0, len(windows), 128):
        ws = windows[b0:b0 + 128]
        xb = torch.from_numpy(np.stack([ids[k * block:(k + 1) * block] for k in ws])).to(device)
        hs = {lk: v.float().cpu().numpy() for lk, v in model.hidden_states(xb).items()}
        for row, k in enumerate(ws):
            for key, local in by_win[k]:
                if counts[key] >= max_occ:
                    continue
                for lk in layer_keys:
                    sums[lk][key] += hs[lk][row, local]
                counts[key] += 1

    words = sorted((w for w in targets if counts[w] >= 5), key=lambda w: WORD2CAT[w])
    reps = {lk: np.stack([sums[lk][w] / counts[w] for w in words]) for lk in layer_keys}
    dropped = [w for w in targets if counts[w] < 5]
    if dropped:
        print(f"[collect] dropped (too rare): {', '.join(sorted(dropped))}")
    print(f"[collect] {len(words)} category words, {sum(counts.values()):,} occurrences")
    return words, layer_keys, reps


def static_embeddings(model, tok, words, device):
    wte = model.wte.weight.detach().float().cpu().numpy()
    out = []
    for w in words:
        ids = tok.encode(" " + DISPLAY[w])      # the form as it appears mid-text
        out.append(wte[ids].mean(0))
    return np.stack(out)


def scatter_categories(ax, words, X, title):
    n = len(words)
    Z = TSNE(n_components=2, metric="cosine", init="pca",
             perplexity=min(20, max(5, n // 4)), random_state=0,
             learning_rate="auto").fit_transform(X)
    for cat, color in COLORS.items():
        idx = [i for i, w in enumerate(words) if WORD2CAT[w] == cat]
        if idx:
            ax.scatter(Z[idx, 0], Z[idx, 1], s=70, c=color, label=cat,
                       alpha=0.9, edgecolors="white", linewidths=0.6, zorder=3)
    for i, w in enumerate(words):
        ax.annotate(DISPLAY[w], (Z[i, 0], Z[i, 1]), fontsize=LABEL_FS,
                    fontweight="bold", ha="center", va="bottom",
                    xytext=(0, 5), textcoords="offset points", zorder=4)
    ax.set_title(title, fontsize=TITLE_FS)
    ax.set_xticks([]); ax.set_yticks([])
    return Z


def category_silhouette(words, X):
    labels = np.array([WORD2CAT[w] for w in words])
    return silhouette_score(X, labels, metric="cosine")


def figure_categories(model, tok, words, reps, embed):
    # pick the residual layer that best separates the categories
    resid = {lk: reps[lk] for lk in reps if lk.startswith("resid_") or lk == "final"}
    best = max(resid, key=lambda lk: category_silhouette(words, resid[lk]))
    s_emb = category_silhouette(words, embed)
    s_res = category_silhouette(words, reps[best])
    print(f"[clusters] silhouette  embedding={s_emb:+.3f}   residual({best})={s_res:+.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(26, 12))
    scatter_categories(axes[0], words, embed,
                       f"Static embedding table   (silhouette {s_emb:+.2f})")
    scatter_categories(axes[1], words, reps[best],
                       f"Residual stream @ {best}   (silhouette {s_res:+.2f})")
    axes[1].legend(loc="best", fontsize=15, markerscale=1.6, framealpha=0.9)
    fig.suptitle("Word clusters by semantic category — embedding table vs residual stream",
                 fontsize=21)
    fig.tight_layout()
    p = OUT / "clusters_embedding_vs_residual.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print(f"[fig] {p}")


# ---------------------------------------------------------------------------- #
# the residual stream's real trick: one word, many contexts                    #
# ---------------------------------------------------------------------------- #
def figure_context(model, tok, text, device, show=("mind", "present"), layer="final"):
    block = model.cfg.block_size
    ids, spans = tok.encode_with_spans(text)
    ids = np.asarray(ids, dtype=np.int64)
    n_win = len(ids) // block
    want = set(show)

    by_win = defaultdict(list)
    seen = Counter()
    for piece, start, end in spans:
        key = piece.strip().lower()
        if key not in want:
            continue
        ge = end - 1
        k = ge // block
        if k >= n_win or start < k * block or (ge - k * block) < 24 or seen[key] >= 300:
            continue
        seen[key] += 1
        by_win[k].append((key, ge - k * block, ge))

    vecs, snips = defaultdict(list), defaultdict(list)
    windows = sorted(by_win)
    for b0 in range(0, len(windows), 128):
        ws = windows[b0:b0 + 128]
        xb = torch.from_numpy(np.stack([ids[k * block:(k + 1) * block] for k in ws])).to(device)
        h = model.hidden_states(xb)[layer].float().cpu().numpy()
        for row, k in enumerate(ws):
            for key, local, ge in by_win[k]:
                vecs[key].append(h[row, local])
                snips[key].append(" ".join(tok.decode(ids[max(0, ge - 9):ge + 2].tolist()).split()))

    show = [w for w in show if len(vecs[w]) >= 30]
    fig, axes = plt.subplots(1, len(show), figsize=(13 * len(show), 11))
    if len(show) == 1:
        axes = [axes]
    for ax, w in zip(axes, show):
        X = np.array(vecs[w])
        Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
        km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(Xn)
        Z = TSNE(n_components=2, metric="cosine", init="random",
                 perplexity=min(30, max(5, len(X) // 5)), random_state=0,
                 learning_rate="auto").fit_transform(Xn)
        ax.scatter(Z[:, 0], Z[:, 1], s=55, c=km.labels_, cmap="coolwarm",
                   alpha=0.8, edgecolors="white", linewidths=0.5)
        for i in range(0, len(X), max(1, len(X) // 14)):
            ax.annotate("…" + snips[w][i][-30:], (Z[i, 0], Z[i, 1]),
                        fontsize=LABEL_FS - 2, alpha=0.9)
        ax.set_title(f"'{w}' — {len(X)} occurrences, residual @ {layer}", fontsize=TITLE_FS)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("One word, many residual vectors: context splits a single embedding point",
                 fontsize=21)
    fig.tight_layout()
    p = OUT / "context_per_occurrence.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print(f"[fig] {p}")


def main():
    device = get_device()
    model, tok, cfg = load_model(device)
    text = open(DATA, encoding="utf-8").read()[-int(4.0 * 1024 * 1024):]  # large slice for coverage

    words, layer_keys, reps = collect_category_reps(model, tok, text, device)
    embed = static_embeddings(model, tok, words, device)
    figure_categories(model, tok, words, reps, embed)
    figure_context(model, tok, text, device)
    print("\n[done] plots written to plots/")


if __name__ == "__main__":
    main()
