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
import matplotlib.lines as mlines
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

LABEL_FS = 18   # the friend said the labels were too small -- make them big
TITLE_FS = 22
SUPTITLE_FS = 27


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

    fig, axes = plt.subplots(1, 2, figsize=(32, 17))
    scatter_categories(axes[0], words, embed,
                       f"Static embedding table   (silhouette {s_emb:+.2f})")
    scatter_categories(axes[1], words, reps[best],
                       f"Residual stream @ {best}   (silhouette {s_res:+.2f})")
    axes[1].legend(loc="best", fontsize=25, markerscale=1.6, framealpha=0.9)
    fig.suptitle("Word clusters by semantic category — embedding table vs residual stream",
                 fontsize=SUPTITLE_FS)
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
    fig, axes = plt.subplots(1, len(show), figsize=(14 * len(show), 12))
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
                 fontsize=SUPTITLE_FS)
    fig.tight_layout()
    p = OUT / "context_per_occurrence.png"
    fig.savefig(p, dpi=130); plt.close(fig)
    print(f"[fig] {p}")


# ---------------------------------------------------------------------------- #
# how context shifts a single word's vector as it flows down the layers        #
# ---------------------------------------------------------------------------- #
# Pre-label each occurrence by the word it follows -- a transparent rule, NOT
# k-means. We then watch, empirically, whether the residual stream pulls the two
# grammatical roles apart and at what depth.
NOUN_PREV = {"my", "his", "her", "your", "our", "their", "its", "mine", "thy",
             "the", "a", "an", "of", "own"}                # "(det/poss/of) mind"
VERB_PREV = {"never", "not", "do", "did", "does", "don", "didn", "doesn",
             "would", "wouldn", "should", "shouldn", "shall", "will", "won",
             "can", "could", "must", "cannot", "please"}   # "do not mind", "never mind"
ROLE_COLOR = {"noun": "#1f77b4", "verb": "#d62728", "other": "#cccccc"}


def _role_of(prev: str, surface: str) -> str:
    if prev in NOUN_PREV:
        return "noun"
    if prev in VERB_PREV:
        return "verb"
    if surface[:4] == "Mind":          # sentence/quote-initial imperative: "Mind you"
        return "verb"
    return "other"


def figure_context_shift(model, tok, text, device, word="mind", max_occ=300):
    """One word starts as a SINGLE embedding vector (cosine 1.0 across every
    occurrence) and fans out by context as it flows down the residual stream.

    Each occurrence is PRE-LABELLED noun/verb from the word it follows (a rule,
    not k-means). Top: how alike all occurrences stay (mean pairwise cosine) and
    how well the residual separates the *pre-labelled* noun vs verb roles
    (silhouette). Bottom: a t-SNE per layer coloured by that pre-label, so you
    can see where -- if anywhere -- the roles pull apart."""
    block = model.cfg.block_size
    ids, spans = tok.encode_with_spans(text)
    ids = np.asarray(ids, dtype=np.int64)
    n_win = len(ids) // block
    # Only the canonical " mind" token: capitalised "Mind" is a *different* token,
    # so mixing it in would let the roles differ at the embedding for a lexical
    # reason. Restricting here makes "starts as ONE vector" literally true.
    canon = tok.encode(" " + word)

    by_win, seen = defaultdict(list), 0
    for piece, start, end in spans:
        if piece.strip().lower() != word or ids[start:end].tolist() != canon:
            continue
        ge = end - 1
        k = ge // block
        if k >= n_win or start < k * block or (ge - k * block) < 24 or seen >= max_occ:
            continue
        seen += 1
        by_win[k].append((ge - k * block, ge, piece.strip()))   # keep surface case

    layer_keys = ["embed"] + [f"resid_{i}" for i in range(model.cfg.n_layer)] + ["final"]
    vecs = {lk: [] for lk in layer_keys}
    roles, examples = [], []
    word_len = len(tok.encode(" " + word))
    for b0 in range(0, len(sorted(by_win)), 128):
        ws = sorted(by_win)[b0:b0 + 128]
        xb = torch.from_numpy(np.stack([ids[k * block:(k + 1) * block] for k in ws])).to(device)
        hs = {lk: v.float().cpu().numpy() for lk, v in model.hidden_states(xb).items()}
        for row, k in enumerate(ws):
            for local, ge, surface in by_win[k]:
                for lk in layer_keys:
                    vecs[lk].append(hs[lk][row, local])
                w_start = ge - word_len + 1
                before = tok.decode(ids[max(0, w_start - 5):w_start].tolist()).split()
                prev = before[-1].strip(".,;:!?\"'()-—“”‘’").lower() if before else ""
                roles.append(_role_of(prev, surface))
                examples.append(" ".join(tok.decode(ids[max(0, w_start - 6):ge + 2].tolist()).split()))
    vecs = {lk: np.array(v) for lk, v in vecs.items()}
    roles = np.array(roles)
    n = len(roles)
    if n < 30:
        print(f"[shift] only {n} occurrences of '{word}', skipping")
        return

    def norm(X):
        return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)

    def mean_pair_cos(Xn):
        S = Xn @ Xn.T
        iu = np.triu_indices(len(Xn), 1)
        return float(S[iu].mean())

    nv = np.isin(roles, ["noun", "verb"])      # silhouette uses only confident labels
    def role_sil(Xn):
        if nv.sum() < 3 or len(set(roles[nv])) < 2:
            return np.nan
        return silhouette_score(Xn[nv], roles[nv], metric="cosine")

    # report the labelling itself so it can be audited
    print(f"\n=== context shift for '{word}' ({n} occurrences) ===")
    print("  rule-based labels:", dict(Counter(roles.tolist())))
    for r in ("noun", "verb"):
        for e in [examples[i] for i in range(n) if roles[i] == r][:3]:
            print(f"    [{r}] …{e}")

    xlabels = ["token"] + layer_keys
    cos_curve, sil_curve = [1.0], [np.nan]     # token embedding is literally one vector
    for lk in layer_keys:
        Xn = norm(vecs[lk])
        cos_curve.append(mean_pair_cos(Xn))
        sil_curve.append(role_sil(Xn))
    print("  noun-vs-verb separation (silhouette) by layer:")
    for lbl, s in zip(["token", *layer_keys], sil_curve):
        print(f"    {lbl:>8}: {'  n/a ' if np.isnan(s) else f'{s:+.3f}'}")

    K = len(layer_keys)
    fig = plt.figure(figsize=(4.4 * K, 13))
    gs = fig.add_gridspec(2, K, height_ratios=[0.85, 1.5], top=0.9, bottom=0.14,
                          hspace=0.3, wspace=0.06)

    # --- top: divergence + role-separation curves ---
    axl = fig.add_subplot(gs[0, :])
    xs = list(range(len(xlabels)))
    l1, = axl.plot(xs, cos_curve, "o-", color="#7f7f7f", lw=3.5, ms=12,
                   label="how alike ALL occurrences are (mean pairwise cosine)")
    axl.set_ylabel("cosine", fontsize=TITLE_FS, color="#7f7f7f")
    axl.tick_params(axis="y", labelsize=LABEL_FS, colors="#7f7f7f")
    axl.set_xticks(xs)
    axl.set_xticklabels(xlabels, fontsize=LABEL_FS)
    axr = axl.twinx()
    l2, = axr.plot(xs, sil_curve, "s--", color="#2ca02c", lw=3.5, ms=12,
                   label="noun-vs-verb separation (silhouette of the pre-labels)")
    axr.set_ylabel("noun/verb silhouette", fontsize=TITLE_FS, color="#2ca02c")
    axr.tick_params(axis="y", labelsize=LABEL_FS, colors="#2ca02c")
    axl.legend(handles=[l1, l2], loc="center left", fontsize=LABEL_FS, framealpha=0.9)
    axl.set_title(f"'{word}' is ONE vector at the embedding and separates into noun vs "
                  f"verb only with depth", fontsize=TITLE_FS)

    # --- bottom: a t-SNE per layer, coloured by the pre-label ---
    rank = {"other": 0, "noun": 1, "verb": 2}
    order = np.argsort([rank[r] for r in roles])        # draw grey 'other' behind
    point_c = np.array([ROLE_COLOR[r] for r in roles])
    for j, lk in enumerate(layer_keys):
        ax = fig.add_subplot(gs[1, j])
        Xn = norm(vecs[lk])
        Z = TSNE(n_components=2, metric="cosine", init="random",
                 perplexity=min(30, max(5, n // 5)), random_state=0,
                 learning_rate="auto").fit_transform(Xn)
        ax.scatter(Z[order, 0], Z[order, 1], s=48, c=point_c[order],
                   alpha=0.85, edgecolors="white", linewidths=0.4)
        ax.set_title(f"{lk}\ncos {cos_curve[j + 1]:.2f}", fontsize=TITLE_FS)
        ax.set_xticks([]); ax.set_yticks([])

    handles = [mlines.Line2D([], [], marker="o", linestyle="None", markersize=18,
                             color=ROLE_COLOR[r]) for r in ("noun", "verb", "other")]
    labels = [f"noun  (after my / his / the / of …)   n={int((roles == 'noun').sum())}",
              f"verb  (after never / not / do … or “Mind!”)   n={int((roles == 'verb').sum())}",
              f"other / ambiguous   n={int((roles == 'other').sum())}"]
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=LABEL_FS + 1, frameon=True,
               title=f"each “{word}” pre-labelled by the word it follows (a rule, not k-means)",
               title_fontsize=LABEL_FS)
    fig.suptitle(f"How context shifts the vector for '{word}': "
                 f"embedding (context-free) → residual stream (contextual)",
                 fontsize=SUPTITLE_FS)
    p = OUT / f"context_shift_{word}.png"
    fig.savefig(p, dpi=130, bbox_inches="tight"); plt.close(fig)
    print(f"[fig] {p}")


def main():
    device = get_device()
    model, tok, cfg = load_model(device)
    text = open(DATA, encoding="utf-8").read()[-int(4.0 * 1024 * 1024):]  # large slice for coverage

    words, layer_keys, reps = collect_category_reps(model, tok, text, device)
    embed = static_embeddings(model, tok, words, device)
    figure_categories(model, tok, words, reps, embed)
    figure_context(model, tok, text, device)
    figure_context_shift(model, tok, text, device, word="mind")
    print("\n[done] plots written to plots/")


if __name__ == "__main__":
    main()
