"""Educational-quality annotation, following the FineWeb-Edu recipe at small scale.

FineWeb-Edu was built by having Llama-3-70B score 500k web samples 0-5 for
educational value, training a small BERT regression head on those annotations,
and filtering 15T tokens with the result. The annotator is the expensive part
and the classifier is what makes it affordable at corpus scale.

This reproduces that structure with an LLM annotator in the loop and a linear
classifier standing in for the BERT head:

    1. emit          sample pool documents, write excerpts for the annotator
    2. (annotate)    an LLM scores each excerpt 0-5
    3. fit           train TF-IDF -> Ridge on those labels, report held-out fit
    4. score_pool    apply the classifier to every pool document

Scoring excerpts rather than whole documents matches the annotator's practical
context limit and the classifier's own truncation, and keeps labels comparable
across documents of very different lengths.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from speedrun.pool import POOL_DIR, DocPool

RUBRIC = """Score 0-5 for educational value, FineWeb-Edu style:
0 = no educational content (pure boilerplate, badges, changelog fragments, spam)
1 = minimal (a one-line description, install command only)
2 = some information but shallow, disorganised, or mostly non-prose
3 = clear, coherent explanation of what something does and how to use it
4 = well-structured tutorial or documentation with worked examples
5 = comprehensive, textbook-quality exposition that teaches concepts"""


def decode_excerpt(tok, ids, max_chars: int) -> str:
    text = tok.decode([int(t) for t in ids])
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_chars]


def cmd_emit(args) -> None:
    from tokenizers import Tokenizer
    pool = DocPool(Path(args.pool_dir))
    tok = Tokenizer.from_file(args.tokenizer)
    rng = np.random.default_rng(args.seed)
    ids = rng.choice(pool.n_docs, size=min(args.sample, pool.n_docs), replace=False)
    ids.sort()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        for i in ids:
            f.write(json.dumps({
                "doc_id": int(i),
                "excerpt": decode_excerpt(tok, pool.doc(int(i)), args.max_chars),
            }) + "\n")
    print(f"[emit] {len(ids)} excerpts -> {out}")
    print(f"[emit] rubric:\n{RUBRIC}")


def cmd_fit(args) -> None:
    import joblib
    from scipy.stats import spearmanr
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.pipeline import make_pipeline, make_union

    labels = json.loads(Path(args.labels).read_text())
    task = {json.loads(l)["doc_id"]: json.loads(l)["excerpt"]
            for l in Path(args.task).read_text().splitlines() if l.strip()}
    pairs = [(task[int(k)], float(v)) for k, v in labels.items() if int(k) in task]
    if len(pairs) < 50:
        raise SystemExit(f"only {len(pairs)} usable labels -- annotate more")
    X = [p[0] for p in pairs]
    y = np.array([p[1] for p in pairs])
    print(f"[fit] {len(X)} labelled excerpts | mean {y.mean():.2f} "
          f"sd {y.std():.2f} | histogram {np.bincount(y.round().astype(int), minlength=6)}")

    model = make_pipeline(
        make_union(
            TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2,
                            max_features=20000, sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                            max_features=30000, sublinear_tf=True),
        ),
        RidgeCV(alphas=np.logspace(-2, 3, 20)),
    )

    cv = KFold(5, shuffle=True, random_state=0)
    pred = cross_val_predict(model, X, y, cv=cv)
    rho = spearmanr(pred, y).statistic
    rmse = float(np.sqrt(((pred - y) ** 2).mean()))
    print(f"[fit] 5-fold CV: Spearman rho {rho:.3f} | RMSE {rmse:.3f} "
          f"| baseline RMSE (predict mean) {y.std():.3f}")
    if rho < 0.35:
        print("[fit] WARNING: weak classifier. The edu arms will mostly measure "
              "noise; say so in the write-up rather than reading signal into them.")

    model.fit(X, y)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "cv_spearman": float(rho), "cv_rmse": rmse,
                 "n_labels": len(X)}, args.out)
    print(f"[fit] -> {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("emit")
    e.add_argument("--pool-dir", default=str(POOL_DIR))
    e.add_argument("--tokenizer", default="corpus/tokenizer.json")
    e.add_argument("--sample", type=int, default=300)
    e.add_argument("--max-chars", type=int, default=420)
    e.add_argument("--seed", type=int, default=7)
    e.add_argument("--out", default="corpus/edu_task.jsonl")
    e.set_defaults(func=cmd_emit)

    f = sub.add_parser("fit")
    f.add_argument("--task", default="corpus/edu_task.jsonl")
    f.add_argument("--labels", default="corpus/edu_labels.json")
    f.add_argument("--out", default="corpus/edu_clf.joblib")
    f.set_defaults(func=cmd_fit)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
