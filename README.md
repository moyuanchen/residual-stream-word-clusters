# Where do word clusters live — the embedding table or the residual stream?

A small, self-contained follow-up to Ian's t-SNE experiment. Short version of
the answer, because it surprised me too:

- For **static word-category** structure (pronouns vs verbs vs function words),
  a word-level model's **embedding table already has it** — you don't need the
  residual stream, and Ian's failure was really about using *characters*.
- The residual stream's unique payoff is **context**: per-occurrence it splits a
  single word into its senses/roles, which one embedding vector cannot do by
  construction.

So "should these come from the residual stream?" is a great question with a
two-part answer. Details below.

## The message that started this

Ian built a stronger char-level Shakespeare GPT (6 layers, 6 heads, d=384,
context 256) and ran t-SNE on the **token embeddings** (characters + punctuation)
hoping to see `; , . \n` cluster as interchangeable sentence-enders. Instead:

> the t-SNE doesn't show any useful clusters and each re-run shows very
> different placements and no obvious structure ... I suspect that with a higher
> dimension (384) vs the much smaller MicroGPT names (16) 'finding similarity'
> is much harder.

The dimensionality instinct is reasonable but I don't think it's the cause. Two
things are actually going on, and separating them is the whole point of this
repo.

## 1. Ian's real problem was *characters*, not dimensions

The token embedding table (`wte`) is a lookup: one fixed vector per id, learned
*before the model sees any context*. How much structure it can hold depends
entirely on how much a single token means on its own.

- A **character** ("e", ";") barely means anything in isolation. The model is
  free to leave the table nearly unstructured and do all the real work in
  attention + MLP. So t-SNE of a char `wte` is close to t-SNE of noise — diffuse,
  and unstable across runs. That instability is itself a t-SNE tell: with no real
  neighbourhood structure in the input, each run's layout is dominated by its
  random seed.
- A **word** ("she", "ship", "said") carries distributional meaning — "you shall
  know a word by the company it keeps." So a word-level embedding table is
  word2vec-like and *already clusters by syntactic category*, no residual stream
  required.

This repo trains a **BPE word-level** GPT, so frequent whole words are single
tokens. And sure enough, t-SNE of the plain embedding table cleanly separates
pronouns, function words, speech verbs and punctuation
(`figures/tsne_embedding_vs_residual.png`, left panel). The residual stream,
averaged over occurrences, looks about the same (right panel). Quantitatively,
silhouette (cosine) by category:

```
  embedding(table): +0.194
  resid_0         : +0.197      <- basically tied with the table
  resid_1         : +0.193
  resid_2         : +0.167
  resid_3         : +0.138
  final           : +0.137      <- worse, not better
```

Two honest takeaways here:
- At word level you **don't need the residual stream** for category clusters; the
  embedding already has them. (I expected the residual to win and it didn't — the
  data corrected me.)
- Category separation **peaks in the earliest layers and fades with depth**
  (`figures/silhouette_by_layer.png`). The likely reason: deep layers
  progressively re-tool the residual toward *next-token* prediction (the
  logit-lens view), so "what part of speech is the current token" gets
  overwritten by "what's coming next."

## 2. Where the residual stream actually earns its keep: context

The embedding table has exactly one vector per word, so it can *never*
distinguish "his last **will**" from "she **will** go." The residual stream gives
a **different vector for every occurrence**, because each has attended over a
different left context.

`context.py` collects the residual at *every* occurrence of a word (no
averaging) and k-means-clusters them (k=2). The clusters come out as coherent
senses/roles — pure context, no labels:

```
'mind'    cluster A: "state of mind", "in my own mind"   (noun)
          cluster B: "never mind the ladies", "never mind that now"  (idiom)
'like'    cluster A: "just like the dog", "a feeling like that"  (preposition)
          cluster B: "I should like to know", "you would like to hear"  (verb)
'present' cluster A: "present to her", "present such"  (verb)
          cluster B: "the present time", "at present", "present case"  (noun/adj)
'state'   cluster A: "state of affairs", "state of my..."  (condition)
          cluster B: "for the State", "State officers", "within this State"  (polity)
```

`figures/context_per_occurrence.png` shows this as a per-occurrence t-SNE for two
words — one word, two blobs, split by usage. **This** is the thing that has to
come from the residual stream; the embedding can't represent it at all. (It's
also where Ian's other idea — looking at the query/key matrices — fits: those are
the machinery that *moves* this contextual information between positions.)

## TL;DR for the answer to Ian

| You want to cluster…                    | Use…                          | Why |
|-----------------------------------------|-------------------------------|-----|
| char tokens by role                     | residual stream (avg)         | char embeddings are ~structureless |
| word tokens by syntactic category       | embedding table is enough     | word embeddings are word2vec-like |
| a single word by its **senses/roles**   | residual stream, per-occurrence, deeper layer | only the residual is context-dependent |

The crisp interview sentence: *"the embedding is a context-free lookup; the
residual stream is the context-dependent thing the model actually computes.
Whether you need the residual stream depends on whether the structure you're
after is context-free (word identity/category — already in a word-level
embedding) or contextual (sense/role — only in the residual stream, read
per-occurrence)."*

## What's in here

| file | what it does |
|------|--------------|
| `bpe.py` | self-contained byte-level BPE tokenizer (GPT-2-style pretokenization) |
| `prepare_data.py` | builds `data/corpus.txt` from ~15 public-domain Gutenberg novels |
| `model.py` | small GPT (4 layers, 4 heads, d=192); `hidden_states()` exposes the residual stream at every layer |
| `train.py` | trains it (~2.6M params) on the corpus |
| `analyze.py` | embedding-vs-residual category clustering + silhouette-by-layer + t-SNE + nearest neighbours |
| `context.py` | the per-occurrence sense-clustering experiment |

## Run it

```bash
pip install -r requirements.txt          # torch, scikit-learn, matplotlib, regex, numpy
python prepare_data.py                    # -> data/corpus.txt  (add --source download if no shards)
python train.py                           # -> artifacts/model.pt  (uses MPS / CUDA if present)
python analyze.py                         # -> figures/ + silhouette table + nearest neighbours
python context.py                         # -> figures/context_per_occurrence.png + sense clusters
```

`prepare_data.py` reads pre-downloaded Gutenberg shards by default
(`--gutenberg-dir`) and falls back to downloading from gutenberg.org
(`--source download`), so the repo is reproducible without the shards. Training
takes ~3.5 min on an M-series Mac (MPS); the model reaches ~4.39 val loss
(≈80 perplexity over a 4k vocab) and generates grammatical, period-appropriate
prose.

## Honest caveats

- Small model, little data (8 MB, 15 books): clusters are suggestive, not
  publication-grade. The transferable thing is the **method**.
- The category labels used for the silhouette score and colouring come from a
  small hand-curated lexicon (in `analyze.py`) — they only *evaluate / colour*
  the clusters, they don't create them.
- Averaging a word's residual blurs polysemy on purpose; the per-occurrence view
  in `context.py` is where that blur is undone.
- We read each word's residual at its **final** sub-token, because with causal
  attention that's the first position to have seen the whole word.
