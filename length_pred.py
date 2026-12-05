#!/usr/bin/env python3
"""J2 (reduced): post-hoc length predictor. No retraining, works on the finished runs.

Usage:  python3 length_pred.py LOGS_DIR "Arabizi-Arabic Parallel corpora.xlsx" [--seeds 51,53,55] [--configs "cfgA,cfgB"]

What it does, for every seed (= same train/test split as seq2seq.py):
  1. Trains a length predictor on the TRAINING pairs only. Input: the Arabizi word (counts of each
     letter + its length). Output: the number of Arabic letters. It is a linear regression, rounded.
  2. For every finished run on that split: if the model's word is LONGER than the predicted length, the
     extra letters are cut off (they become padding). A shorter word is left alone.
  3. Reports accuracy before and after, the edit types (swap / missing / extra) before and after, and the
     length-prediction accuracy of the predictor itself (exact, and within one letter).
  Also reports an upper bound: cutting to the TRUE length, to show the most that truncation can give.

This is NOT an auxiliary output on the encoder as in the plan (that needs retraining). It is a separate
predictor on the Arabizi input, applied after decoding. Say so on the slide.
"""
import argparse
import os
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_runs import NAME_RE, config_name, read_lines  # noqa: E402
from error_edits import align  # noqa: E402


def split_pairs(xlsx, seed):
    """Same split as seq2seq.py / post_hoc.py. Returns train (src, tgt) lists and test (src, tgt) lists."""
    data = pd.read_excel(xlsx, header=None, skiprows=1).sample(frac=1, random_state=0)
    src = [str(s).strip().lower() for s in data[0]]
    tgt = [str(s).strip() for s in data[1]]
    random.seed(seed)
    idx = list(range(len(src)))
    random.shuffle(idx)
    seen, S, T = set(), [], []
    for i in idx:
        if src[i] not in seen:
            seen.add(src[i])
            S.append(src[i])
            T.append(tgt[i].replace(" ", ""))
    a = int(len(T) * 0.8)
    b = int(len(T) * 0.9)
    return (S[:a], T[:a]), (S[b:], T[b:])


def featurize(words, vocab):
    X = np.zeros((len(words), len(vocab) + 2))
    for r, w in enumerate(words):
        for ch in w:
            if ch in vocab:
                X[r, vocab[ch]] += 1
        X[r, -2] = len(w)
        X[r, -1] = 1.0
    return X


def edit_counts(refs, preds):
    k = Counter()
    for r, p in zip(refs, preds):
        if r != p:
            for e in align(list(r), list(p)):
                k[e[0]] += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs_dir")
    ap.add_argument("xlsx")
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--configs", default=None)
    a = ap.parse_args()
    keep = {int(x) for x in a.seeds.split(",")} if a.seeds else None
    wanted = a.configs.split(",") if a.configs else None

    by_seed = defaultdict(dict)
    for name in sorted(os.listdir(a.logs_dir)):
        m = NAME_RE.search(name)
        d = os.path.join(a.logs_dir, name)
        if not m or not os.path.isfile(os.path.join(d, "pred.txt")):
            continue
        seed, cfg = int(m.group("seed")), config_name(m)
        if (keep and seed not in keep) or (wanted and cfg not in wanted):
            continue
        by_seed[seed][cfg] = ([x.replace(" ", "") for x in read_lines(os.path.join(d, "ref.txt"))],
                              [x.replace(" ", "") for x in read_lines(os.path.join(d, "pred.txt"))])

    res = defaultdict(list)   # cfg -> list of (before, after, oracle)
    kinds = defaultdict(lambda: [Counter(), Counter()])
    plen = []
    for seed in sorted(by_seed):
        (trS, trT), (teS, teT) = split_pairs(a.xlsx, seed)
        vocab = {ch: i for i, ch in enumerate(sorted({c for w in trS for c in w}))}
        X = featurize(trS, vocab)
        y = np.array([len(t) for t in trT], dtype=float)
        coef = np.linalg.lstsq(X.T @ X + 1e-3 * np.eye(X.shape[1]), X.T @ y, rcond=None)[0]
        L = np.clip(np.rint(featurize(teS, vocab) @ coef), 1, None).astype(int)
        true = np.array([len(t) for t in teT])
        plen.append((seed, float(np.mean(L == true)) * 100, float(np.mean(np.abs(L - true) <= 1)) * 100))
        for cfg, (refs, preds) in by_seed[seed].items():
            assert refs == teT, f"seed {seed} {cfg}: ref.txt does not match the rebuilt test split"
            cut = [p[:l] if len(p) > l else p for p, l in zip(preds, L)]
            orc = [p[:t] if len(p) > t else p for p, t in zip(preds, true)]
            f = lambda ps: 100 * float(np.mean([r == p for r, p in zip(refs, ps)]))
            res[cfg].append((f(preds), f(cut), f(orc)))
            kinds[cfg][0].update(edit_counts(refs, preds))
            kinds[cfg][1].update(edit_counts(refs, cut))

    print("length predictor (trained on the training pairs of each split)")
    for seed, ex, w1 in plen:
        print(f"  seed {seed}: exact {ex:.1f}%   within one letter {w1:.1f}%")
    print(f"\n{'config':32s} {'n':>2s} {'before':>8s} {'after cut':>10s} {'diff':>7s} {'oracle cut':>11s}   missing before->after   extra before->after")
    for cfg in sorted(res):
        arr = np.array(res[cfg])
        k0, k1 = kinds[cfg]
        print(f"{cfg:32s} {len(arr):2d} {arr[:, 0].mean():8.2f} {arr[:, 1].mean():10.2f} {arr[:, 1].mean() - arr[:, 0].mean():+7.2f} "
              f"{arr[:, 2].mean():11.2f}   {k0['del']:6d} -> {k1['del']:<6d}   {k0['ins']:6d} -> {k1['ins']:<6d}")
    print("\n'missing' = letters the model left out, 'extra' = letters it added (edit counts pooled over seeds).")
    print("Cutting can only remove extra letters; it cannot add missing ones. 'oracle cut' uses the TRUE length.")


if __name__ == "__main__":
    main()
