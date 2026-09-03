"""Fetch a real text corpus: PyPI package descriptions (READMEs).

    python -m scripts.fetch_corpus --n-docs 40000 --out corpus/pypi.jsonl

Why this corpus. The study needs real, messy, heterogeneous web-ish prose with
(a) wide quality variance, so a quality classifier has something to find, and
(b) genuine near-duplicates, so dedup has something to remove. PyPI descriptions
have both in abundance: a uniform random sample over ~650k packages is mostly
obscure one-liners and cookiecutter boilerplate, punctuated by real tutorials
and API documentation. Forks, templates and auto-generated packages supply the
duplicates for free.

Sampling is uniform over the full simple index -- NOT over popular packages --
so the quality distribution is the real long tail rather than a curated top-N.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

INDEX = "https://pypi.org/simple/"
INDEX_ACCEPT = "application/vnd.pypi.simple.v1+json"
UA = "dataspeedrun-corpus-builder/0.1 (research; contact via repo)"


def fetch_index(timeout: int = 120) -> list[str]:
    req = urllib.request.Request(INDEX, headers={"Accept": INDEX_ACCEPT,
                                                 "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    return [p["name"] for p in data["projects"]]


def fetch_one(name: str, timeout: int = 20) -> dict | None:
    url = f"https://pypi.org/pypi/{name}/json"
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            info = json.loads(r.read())["info"]
    except Exception:
        return None
    text = (info.get("description") or "").strip()
    if not text:
        return None
    return {
        "name": name,
        "text": text,
        "content_type": info.get("description_content_type") or "",
        "summary": info.get("summary") or "",
        "classifiers": info.get("classifiers") or [],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n-docs", type=int, default=40000)
    p.add_argument("--min-chars", type=int, default=200,
                   help="drop stubs below this length")
    p.add_argument("--workers", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="corpus/pypi.jsonl")
    p.add_argument("--index-cache", default="corpus/pypi_index.json")
    args = p.parse_args()

    idx_path = Path(args.index_cache)
    if idx_path.exists():
        names = json.loads(idx_path.read_text())
        print(f"[index] {len(names)} packages (cached)")
    else:
        print("[index] fetching the full PyPI simple index (~25MB)...")
        names = fetch_index()
        idx_path.parent.mkdir(parents=True, exist_ok=True)
        idx_path.write_text(json.dumps(names))
        print(f"[index] {len(names)} packages")

    rng = random.Random(args.seed)
    # oversample: many packages have empty or stub descriptions
    candidates = rng.sample(names, min(len(names), args.n_docs * 3))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    kept = [0]
    seen = [0]
    t0 = time.time()

    with open(out, "w") as f, ThreadPoolExecutor(args.workers) as ex:
        for doc in ex.map(fetch_one, candidates):
            seen[0] += 1
            if doc and len(doc["text"]) >= args.min_chars:
                with lock:
                    f.write(json.dumps(doc) + "\n")
                    kept[0] += 1
            if seen[0] % 2000 == 0:
                el = time.time() - t0
                print(f"  {seen[0]}/{len(candidates)} fetched | {kept[0]} kept | "
                      f"{seen[0]/el:.0f} req/s | {el/60:.1f} min")
            if kept[0] >= args.n_docs:
                break

    el = time.time() - t0
    print(f"[corpus] {kept[0]} documents -> {out} in {el/60:.1f} min "
          f"({seen[0]} fetched, {100*kept[0]/max(1,seen[0]):.0f}% kept)")


if __name__ == "__main__":
    main()
