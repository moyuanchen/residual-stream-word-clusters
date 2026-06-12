# bpe-microgpt: word clusters and the residual stream

A tiny GPT (with its own byte-level BPE tokenizer) trained on ~15 public-domain
books, built to answer a question a friend ran into: he t-SNE'd a char model's
**token-embedding table** looking for structure and found none. The structure he
wanted isn't in the embedding table — it's in the **residual stream**.

```
bpe-microgpt.py   one self-contained file: BPE tokenizer + small GPT + training
models/           the trained weights (model.pt) and tokenizer.json
data/             the Gutenberg corpus it was trained on
plots/            plot.py + the figures it produces
```

## The idea in one paragraph

A decoder-only Transformer is a single vector per position — the **residual
stream** — that every block reads from and writes to:

```
x = token_embedding[id] + position_embedding[pos]    # context-FREE
for each block:
    x = x + attention(norm(x))    # each block adds an update back in
    x = x + mlp(norm(x))
logits = lm_head(norm(x))
```

- The **embedding table** is a lookup: one fixed vector per token, *before any
  context*. For a **character** it encodes almost nothing — which is why the
  friend's char-embedding t-SNE was structureless and unstable. For a **whole
  word** (we use BPE, so frequent words are single tokens) it's already
  word2vec-like and groups words by category.
- The **residual stream** is the context-dependent vector the model actually
  computes. Its extra trick over the embedding is **context**: the same word gets
  a *different* vector at every occurrence.

## What the plots show

**`plots/clusters_embedding_vs_residual.png`** — six hand-picked semantic
categories that actually occur in 1800s prose (family, body, emotion, titles,
logical words, time). Both the embedding table and the residual stream group the
words cleanly by category — so the friend's "no structure" was really about using
*characters* (whose embeddings carry almost no identity), not about the number of
dimensions. Once tokens are whole words the structure is plainly there. The
residual stream is a bit **tighter** than the raw table (silhouette by category
≈ **0.31** at `resid_3` vs **0.22** for the embedding), because integrating
left-context sharpens these topical groupings.

**`plots/context_per_occurrence.png`** — the thing the embedding table *cannot*
do, by construction. One word, one dot per occurrence, colored by a 2-means split
of its residual vectors. They separate by sense/role:

```
'mind'    "state of mind", "in my own mind"  (noun)  vs  "never mind ..."  (idiom)
'present' "present it to her" (verb)  vs  "at present", "the present time" (noun)
```

The embedding is a single point per word; only the residual stream carries the
context that tells these apart.

**`plots/context_shift_mind.png`** — the same idea as a trajectory, which makes
the embedding-vs-residual point literal *and* testable. Every occurrence of
"mind" starts as the **identical** token-embedding vector (mean pairwise cosine
**1.000** — it's a lookup, it can't see context). To check that the residual
stream encodes *grammatical role*, each occurrence is **pre-labelled noun or
verb by a transparent rule** — the word it follows ("my / his / the / of mind" →
noun; "never / not / do … mind" → verb) — *not* by clustering the vectors
themselves, so the test isn't circular. Then:

- the occurrences **diverge** (cosine falls 1.000 → ~**0.60** by the final layer), and
- the pre-labelled noun vs verb roles **separate only with depth**: silhouette is
  ~**0.00** at the embedding and `resid_0` (the two roles sit on top of each
  other), then jumps to ~**0.26** at `resid_1` and ~**0.38** by `resid_2`.

The bottom row is a t-SNE per layer coloured by that pre-label: noun (blue) and
verb (red) are intermixed at the embedding and pull apart as you go deeper. That
emergence-with-depth **is** "the context shifting the vector." (It also answers a
fair objection: "your mind" is labelled *noun*, like "my/his mind", and lands
with them — the split is grammatical role, not first-vs-second person.)

## Run it

```bash
pip install torch numpy scikit-learn matplotlib regex
python bpe-microgpt.py     # train -> models/model.pt + models/tokenizer.json  (~5 min on an M-series Mac)
python plots/plot.py       # -> plots/*.png
```

The weights are committed under `models/`, so you can run `plots/plot.py`
straight away without retraining. Training reaches ~4.3 val loss (≈75 perplexity
over a 4k vocab) and the model generates grammatical, period-appropriate prose.

## Honest notes

- Small model (~2.6M params), little data (8 MB, 15 books): clusters are
  suggestive, not publication-grade — the transferable thing is the *method*.
- The category lists in `plots/plot.py` only *colour and score* the points; the
  positions come entirely from the model.
- Each word's residual is read at its **final** sub-token — with causal
  attention that's the first position to have seen the whole word — and averaged
  over occurrences for the category plot (which deliberately blurs the per-word
  context that the second plot recovers).
