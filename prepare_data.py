"""
Build the training corpus from a handful of public-domain Project Gutenberg
books and write it to data/corpus.txt.

Two sources, tried in order:

  1. --source local  (default): read whole-book text out of pre-downloaded
     Gutenberg shards (jsonl, one {"book_id", "text"} per line). Point
     --gutenberg-dir at the directory holding shard_*.jsonl.

  2. --source download: fetch a fixed list of book ids straight from
     gutenberg.org. Use this if you don't have the shards -- it keeps the repo
     reproducible for anyone who clones it.

Either way we strip the Project Gutenberg header/footer boilerplate so the
model only ever sees the actual prose.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

# A small, deliberately varied shelf of well-known English prose. Ids are
# Project Gutenberg book ids. Keeping them famous makes the eventual word
# clusters easy to sanity-check (pronouns, sea words, courtship words, ...).
DEFAULT_BOOKS = {
    1342: "Pride and Prejudice (Austen)",
    11: "Alice's Adventures in Wonderland (Carroll)",
    84: "Frankenstein (Shelley)",
    1661: "The Adventures of Sherlock Holmes (Doyle)",
    2701: "Moby Dick (Melville)",
    1400: "Great Expectations (Dickens)",
    98: "A Tale of Two Cities (Dickens)",
    345: "Dracula (Stoker)",
    1260: "Jane Eyre (Bronte)",
    158: "Emma (Austen)",
    174: "The Picture of Dorian Gray (Wilde)",
    768: "Wuthering Heights (Bronte)",
    1232: "The Prince (Machiavelli)",
    2542: "A Doll's House (Ibsen)",
    74: "The Adventures of Tom Sawyer (Twain)",
    1080: "A Modest Proposal (Swift)",
    43: "The Strange Case of Dr Jekyll and Mr Hyde (Stevenson)",
    5200: "Metamorphosis (Kafka)",
    120: "Treasure Island (Stevenson)",
    160: "The Awakening (Chopin)",
}

START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)
END_RE = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", re.I | re.S)


def strip_boilerplate(text: str) -> str:
    """Drop everything before the START marker and after the END marker."""
    m = START_RE.search(text)
    if m:
        text = text[m.end():]
    m = END_RE.search(text)
    if m:
        text = text[: m.start()]
    return text.strip("\n") + "\n"


def from_local(gutenberg_dir: str, ids: set[int]) -> dict[int, str]:
    """Scan shard_*.jsonl files for the requested book ids."""
    texts_dir = gutenberg_dir
    if os.path.isdir(os.path.join(gutenberg_dir, "texts")):
        texts_dir = os.path.join(gutenberg_dir, "texts")

    shards = sorted(
        f for f in os.listdir(texts_dir)
        if f.startswith("shard_") and f.endswith(".jsonl") and not f.startswith("._")
    )
    found: dict[int, str] = {}
    want = set(ids)
    for shard in shards:
        if not want:
            break
        with open(os.path.join(texts_dir, shard), encoding="utf-8") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                bid = int(rec.get("book_id", -1))
                if bid in want:
                    found[bid] = strip_boilerplate(rec.get("text", ""))
                    want.discard(bid)
                    if not want:
                        break
    return found


def from_download(ids: set[int]) -> dict[int, str]:
    import urllib.request

    found: dict[int, str] = {}
    # mirror layout: aleph.gutenberg.org/<digits of id, dir-split>/<id>/<id>-0.txt
    for bid in ids:
        digits = list(str(bid))
        path = "/".join(digits[:-1]) if len(digits) > 1 else "0"
        urls = [
            f"https://www.gutenberg.org/files/{bid}/{bid}-0.txt",
            f"https://www.gutenberg.org/cache/epub/{bid}/pg{bid}.txt",
            f"http://aleph.gutenberg.org/{path}/{bid}/{bid}-0.txt",
        ]
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    raw = resp.read().decode("utf-8", errors="replace")
                found[bid] = strip_boilerplate(raw)
                print(f"  downloaded {bid}: {len(found[bid]):,} chars")
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            print(f"  WARNING: could not download book {bid}: {last}", file=sys.stderr)
    return found


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", choices=["local", "download"], default="local")
    ap.add_argument(
        "--gutenberg-dir",
        default="/Volumes/Extreme Pro/coherence/datasets/gutenberg",
        help="directory containing texts/shard_*.jsonl (for --source local)",
    )
    ap.add_argument("--out", default="data/corpus.txt")
    ap.add_argument("--max-mb", type=float, default=8.0, help="cap corpus size")
    args = ap.parse_args()

    ids = set(DEFAULT_BOOKS)
    if args.source == "local":
        if not os.path.isdir(args.gutenberg_dir):
            print(
                f"local dir {args.gutenberg_dir!r} not found; "
                f"falling back to --source download",
                file=sys.stderr,
            )
            books = from_download(ids)
        else:
            books = from_local(args.gutenberg_dir, ids)
            missing = ids - set(books)
            if missing:
                print(f"  {len(missing)} ids not in shards, downloading them...")
                books.update(from_download(missing))
    else:
        books = from_download(ids)

    if not books:
        print("ERROR: no books obtained", file=sys.stderr)
        sys.exit(1)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cap = int(args.max_mb * 1024 * 1024)
    total = 0
    included: list[str] = []
    with open(args.out, "w", encoding="utf-8") as out:
        # stable, title-sorted order so the corpus is reproducible
        for bid in sorted(books, key=lambda b: DEFAULT_BOOKS.get(b, str(b))):
            text = books[bid]
            if total + len(text) > cap and total > 0:
                continue
            out.write(text)
            out.write("\n\n")
            total += len(text) + 2
            included.append(f"{bid}: {DEFAULT_BOOKS.get(bid, '?')} ({len(text):,} chars)")

    manifest_path = os.path.join(os.path.dirname(args.out), "books_included.txt")
    with open(manifest_path, "w", encoding="utf-8") as mf:
        mf.write("\n".join(included) + "\n")

    print(f"\nwrote {args.out}: {total:,} chars ({total / 1024 / 1024:.1f} MB), "
          f"{len(included)} books")
    print(f"book list -> {manifest_path}")
    for line in included:
        print("  " + line)


if __name__ == "__main__":
    main()
