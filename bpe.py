"""
A small, self-contained byte-level BPE tokenizer.

Same shape as the classic GPT-2 tokenizer:
  - pretokenize text with a regex so merges never cross word / punctuation
    boundaries,
  - start from the 256 raw bytes and greedily merge the most frequent adjacent
    pair, `vocab_size - 256` times,
  - encode by replaying those merges (lowest merge-rank first) inside each
    pretoken, with a cache so the whole corpus tokenizes quickly.

No external state, no framework -- just `regex`. Train it, `save()` it to JSON,
`load()` it back.
"""

from __future__ import annotations

import json
import regex as re
from collections import defaultdict
from typing import Iterable

# GPT-2 / GPT-4 style pretokenization pattern. Splits on word / number /
# punctuation / whitespace runs so a merge can never glue "dog" to ".".
GPT2_PAT = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def _apply_merge(parts: list[bytes], a: bytes, b: bytes) -> list[bytes]:
    """Replace every adjacent (a, b) in `parts` with the single token a+b."""
    out: list[bytes] = []
    i = 0
    n = len(parts)
    while i < n:
        if i < n - 1 and parts[i] == a and parts[i + 1] == b:
            out.append(a + b)
            i += 2
        else:
            out.append(parts[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes] | None = None,
        merges: list[tuple[bytes, bytes]] | None = None,
        special_tokens: list[str] | None = None,
    ):
        self.vocab: dict[int, bytes] = dict(
            vocab if vocab is not None else {i: bytes([i]) for i in range(256)}
        )
        self.merges: list[tuple[bytes, bytes]] = list(merges or [])
        self.special_tokens: list[str] = list(special_tokens or [])
        self._finalize()

    # ------------------------------------------------------------------ #
    # internal: (re)build the lookup tables after vocab/merges/specials   #
    # ------------------------------------------------------------------ #
    def _finalize(self) -> None:
        # make sure every special token has a reserved id at the top of the vocab
        for tok in self.special_tokens:
            b = tok.encode("utf-8")
            if b not in self.vocab.values():
                self.vocab[len(self.vocab)] = b
        self.token_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}
        # merge rank = priority; earlier merges are applied first when encoding
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: i for i, pair in enumerate(self.merges)
        }
        self._cache: dict[str, list[int]] = {}
        self._pat = re.compile(GPT2_PAT)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    # ------------------------------------------------------------------ #
    # training                                                            #
    # ------------------------------------------------------------------ #
    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: list[str] | None = None,
        verbose: bool = False,
    ) -> "BPETokenizer":
        special_tokens = special_tokens or []
        pat = re.compile(GPT2_PAT)

        # keep special-token strings out of the statistics entirely
        if special_tokens:
            sp = "(" + "|".join(re.escape(s) for s in special_tokens) + ")"
            segments = [s for s in re.split(sp, text) if s and s not in special_tokens]
        else:
            segments = [text]

        # count unique pretokens (as raw utf-8 byte strings)
        word_freq: dict[bytes, int] = defaultdict(int)
        for seg in segments:
            for m in pat.finditer(seg):
                word_freq[m.group().encode("utf-8")] += 1

        # represent each unique pretoken as a list of single-byte tokens
        words: dict[bytes, list[bytes]] = {
            w: [bytes([c]) for c in w] for w in word_freq
        }

        # global adjacent-pair counts + which words contain each pair
        pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
        pair_words: dict[tuple[bytes, bytes], set[bytes]] = defaultdict(set)
        for w, freq in word_freq.items():
            toks = words[w]
            for p in zip(toks, toks[1:]):
                pair_counts[p] += freq
                pair_words[p].add(w)

        vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        merges: list[tuple[bytes, bytes]] = []
        n_merges = vocab_size - 256 - len(special_tokens)

        for step in range(max(0, n_merges)):
            if not pair_counts:
                break
            # most frequent pair; ties broken toward the lexicographically
            # greater pair so training is deterministic.
            best = max(pair_counts, key=lambda p: (pair_counts[p], p))
            if pair_counts[best] <= 0:
                break
            a, b = best
            merges.append(best)
            vocab[len(vocab)] = a + b

            # only words containing `best` can change
            for w in list(pair_words[best]):
                toks = words[w]
                freq = word_freq[w]
                # retract this word's contribution to every pair it currently has
                for p in zip(toks, toks[1:]):
                    pair_counts[p] -= freq
                    pair_words[p].discard(w)
                # apply the merge, then re-add the word's new pairs
                toks = _apply_merge(toks, a, b)
                words[w] = toks
                for p in zip(toks, toks[1:]):
                    pair_counts[p] += freq
                    pair_words[p].add(w)

            if verbose and (step + 1) % 500 == 0:
                print(f"  merge {step + 1}/{n_merges}  vocab={len(vocab)}")

        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    # ------------------------------------------------------------------ #
    # encoding                                                            #
    # ------------------------------------------------------------------ #
    def _encode_pretoken(self, piece: str) -> list[int]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached

        parts = [bytes([c]) for c in piece.encode("utf-8")]
        # repeatedly merge the adjacent pair with the lowest merge rank
        while len(parts) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(parts) - 1):
                rank = self.merge_ranks.get((parts[i], parts[i + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_i = i
            if best_rank is None:
                break
            parts = (
                parts[:best_i]
                + [parts[best_i] + parts[best_i + 1]]
                + parts[best_i + 2 :]
            )

        ids = [self.token_to_id[p] for p in parts]
        self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        if not self.special_tokens:
            return [i for m in self._pat.finditer(text) for i in self._encode_pretoken(m.group())]

        sp = "(" + "|".join(re.escape(s) for s in sorted(self.special_tokens, key=len, reverse=True)) + ")"
        out: list[int] = []
        for chunk in re.split(sp, text):
            if not chunk:
                continue
            if chunk in self.special_tokens:
                out.append(self.token_to_id[chunk.encode("utf-8")])
            else:
                for m in self._pat.finditer(chunk):
                    out.extend(self._encode_pretoken(m.group()))
        return out

    def encode_with_spans(self, text: str) -> tuple[list[int], list[tuple[str, int, int]]]:
        """
        Encode `text`, and also return, for every pretoken, the tuple
        (pretoken_string, start_id_index, end_id_index) into the returned id
        list. This is what the analysis uses to line a *word* up with the token
        position whose residual we want to read. Special tokens are skipped here
        (analysis runs on plain prose).
        """
        ids: list[int] = []
        spans: list[tuple[str, int, int]] = []
        for m in self._pat.finditer(text):
            piece = m.group()
            piece_ids = self._encode_pretoken(piece)
            start = len(ids)
            ids.extend(piece_ids)
            spans.append((piece, start, len(ids)))
        return ids, spans

    def encode_iterable(self, it: Iterable[str]) -> Iterable[int]:
        for chunk in it:
            yield from self.encode(chunk)

    # ------------------------------------------------------------------ #
    # decoding                                                            #
    # ------------------------------------------------------------------ #
    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # ------------------------------------------------------------------ #
    # persistence                                                         #
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        obj = {
            "vocab": {str(i): list(b) for i, b in self.vocab.items()},
            "merges": [[list(a), list(b)] for a, b in self.merges],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w") as f:
            json.dump(obj, f)

    @classmethod
    def load(cls, path: str) -> "BPETokenizer":
        with open(path) as f:
            obj = json.load(f)
        vocab = {int(i): bytes(b) for i, b in obj["vocab"].items()}
        merges = [(bytes(a), bytes(b)) for a, b in obj["merges"]]
        return cls(vocab=vocab, merges=merges, special_tokens=obj.get("special_tokens", []))


if __name__ == "__main__":
    # tiny smoke test / round-trip check
    sample = (
        "The quick brown fox jumps over the lazy dog. "
        "The dog was not amused; the fox, however, was.\n"
    ) * 50
    tok = BPETokenizer.train(sample, vocab_size=320, special_tokens=["<|endoftext|>"])
    s = "The quick brown fox.<|endoftext|>"
    ids = tok.encode(s)
    assert tok.decode(ids) == s, (tok.decode(ids), s)
    print(f"vocab={tok.vocab_size} merges={len(tok.merges)}  round-trip OK")
    print("ids:", ids)
