#!/usr/bin/env python3
"""J3: hard vote vs weighted vote vs stacked combiner, over the models trained on the SAME split.

Usage:  python3 vote_compare.py LOGS_DIR [--configs "cfgA,cfgB,..."] [--seeds 51,53,55] [--baseline CFG]

Needs only the ref.txt / pred.txt of each run folder (and analyze_runs.py next to this file).

All three methods vote on whole predicted WORDS (not letters):
  hard      the word predicted by most models (ties go to the first config in sorted order)
  weighted  every model gets a weight log(acc / (1 - acc)) from its own accuracy; the word with the
            largest summed weight wins
  stacked   a logistic regression over the candidate words. Features: one indicator per model
            ("did this model predict this candidate") plus the share of models that agree. It is
            trained to say whether a candidate equals the reference; the top-scored candidate wins.

HOW THE COMBINERS ARE FITTED (important, and different from the plan):
  seq2seq.py does not save validation predictions, so the combiners cannot be fitted on validation.
  Instead the test words are split in two halves (fixed random split per seed). The weights / the
  stacker are fitted on one half and used ONLY on the other half, then the halves are swapped.
  No word is ever scored by a combiner that has seen its reference. This is cross-fitting on the
  test set. It is not the validation-only protocol, so say so on the slide.
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_runs import NAME_RE, config_name, read_lines  # noqa: E402


def load(logs_dir, keep_seeds, wanted):
    by_seed = defaultdict(dict)
    for name in sorted(os.listdir(logs_dir)):
        m = NAME_RE.search(name)
        d = os.path.join(logs_dir, name)
        if not m or not os.path.isfile(os.path.join(d, "pred.txt")):
            continue
        seed = int(m.group("seed"))
        cfg = config_name(m)
        if (keep_seeds and seed not in keep_seeds) or (wanted and cfg not in wanted):
            continue
        ref = [x.replace(" ", "") for x in read_lines(os.path.join(d, "ref.txt"))]
        pred = [x.replace(" ", "") for x in read_lines(os.path.join(d, "pred.txt"))]
        by_seed[seed][cfg] = (ref, pred)
    return by_seed


def hard_vote(preds, idx):
    out = []
    for i in idx:
        votes = Counter(p[i] for p in preds)
        top = max(votes.values())
        out.append(next(p[i] for p in preds if votes[p[i]] == top))
    return out


def weights_from(refs, preds, idx):
    w = []
    for p in preds:
        acc = float(np.mean([refs[i] == p[i] for i in idx]))
        acc = min(max(acc, 0.01), 0.99)
        w.append(np.log(acc / (1 - acc)))
    return np.array(w)


def weighted_vote(preds, idx, w):
    out = []
    for i in idx:
        score = defaultdict(float)
        for m, p in enumerate(preds):
            score[p[i]] += w[m]
        best = max(score.values())
        out.append(next(p[i] for p in preds if score[p[i]] == best))
    return out


def features(preds, i):
    """candidate -> feature vector for word i."""
    M = len(preds)
    cands = {}
    for m, p in enumerate(preds):
        v = cands.setdefault(p[i], np.zeros(M + 2))
        v[m] = 1.0
    for c, v in cands.items():
        v[M] = v[:M].sum() / M
        v[M + 1] = 1.0
    return cands


def fit_logistic(X, y, l2=1.0, iters=30):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (p - y) + l2 * w
        H = (X.T * (p * (1 - p))) @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-6:
            break
    return w


def stacked_fit(refs, preds, idx):
    X, y = [], []
    for i in idx:
        for c, v in features(preds, i).items():
            X.append(v)
            y.append(1.0 if c == refs[i] else 0.0)
    return fit_logistic(np.array(X), np.array(y))


def stacked_vote(preds, idx, w):
    out = []
    for i in idx:
        cands = features(preds, i)
        out.append(max(cands, key=lambda c: (float(cands[c] @ w), c)))
    return out


def acc(refs, idx, words):
    return 100 * float(np.mean([refs[i] == wd for i, wd in zip(idx, words)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs_dir")
    ap.add_argument("--configs", default=None)
    ap.add_argument("--seeds", default=None)
    a = ap.parse_args()
    keep = {int(x) for x in a.seeds.split(",")} if a.seeds else None
    wanted = a.configs.split(",") if a.configs else None
    by_seed = load(a.logs_dir, keep, wanted)

    print("voting over WORDS. weighted and stacked are cross-fitted on the test words (see top of file)")
    print(f"{'seed':>4s} {'models':>6s} {'mean single':>12s} {'best single':>12s} {'hard':>7s} {'weighted':>9s} {'stacked':>8s}")
    rows = []
    for seed in sorted(by_seed):
        runs = by_seed[seed]
        order = sorted(runs)
        if len(order) < 2:
            continue
        refs = runs[order[0]][0]
        assert all(runs[c][0] == refs for c in order), f"seed {seed}: runs do not share the same test words"
        preds = [runs[c][1] for c in order]
        n = len(refs)
        everyone = list(range(n))
        singles = [acc(refs, everyone, p) for p in preds]
        hard = acc(refs, everyone, hard_vote(preds, everyone))
        perm = np.random.RandomState(seed).permutation(n)
        folds = [sorted(perm[: n // 2]), sorted(perm[n // 2:])]
        wv, sv = 0.0, 0.0
        for k in (0, 1):
            fit, ev = folds[1 - k], folds[k]
            wv += acc(refs, ev, weighted_vote(preds, ev, weights_from(refs, preds, fit))) * len(ev)
            sv += acc(refs, ev, stacked_vote(preds, ev, stacked_fit(refs, preds, fit))) * len(ev)
        wv, sv = wv / n, sv / n
        rows.append((seed, len(order), np.mean(singles), max(singles), hard, wv, sv))
        print(f"{seed:4d} {len(order):6d} {np.mean(singles):12.2f} {max(singles):12.2f} {hard:7.2f} {wv:9.2f} {sv:8.2f}")
    if rows:
        arr = np.array(rows)[:, 2:]
        print("mean over seeds: single %.2f  best single %.2f  hard %.2f  weighted %.2f  stacked %.2f" % tuple(arr.mean(0)))
        print("models in the ensemble:", ", ".join(sorted(next(iter(by_seed.values())))))


if __name__ == "__main__":
    main()
