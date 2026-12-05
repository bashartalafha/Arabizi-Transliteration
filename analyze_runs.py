#!/usr/bin/env python3
"""Milestone 2 analysis: re-score every run folder and compare variants paired by seed.

Usage:
    python analyze_runs.py LOGS_DIR [--baseline "bi=No|global+dot|D3"] [--sacrebleu]

Each run folder needs ref.txt and pred.txt (one word per line, characters separated by
spaces, exactly what seq2seq.py writes). Folder names follow seq2seq.py:
    Model_check_seed_<S>_..._bi_<Yes|No>_dropout_<d>[_attn_<kind>_<score>_D<D>]
A folder without the _attn_ suffix is the baseline (global attention, dot scoring).

Per run it computes:
    accuracy  exact-match words / all words
    CER       character edit distance / reference characters
    bleu          Moses multi-bleu.perl with the arguments in the correct order
    bleu_logged   the same script with ref/pred swapped, which is what seq2seq.py logs
                  (use this one to match the numbers already on the slides)
    sacreBLEU only with --sacrebleu (needs `pip install sacrebleu`), tokenize="none"
              because the lines are already space-separated characters.
Then, for every config against the baseline, it pairs by seed and reports the mean
difference, its standard deviation, a 95% t-interval and a paired t-test p-value.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
NAME_RE = re.compile(
    r"seed_(?P<seed>\d+)_.*?_bi_(?P<bi>Yes|No)_dropout_[0-9.]+"
    r"(?:_attn_(?P<kind>[a-z]+)_(?P<score>[a-z]+)_D(?P<D>[0-9-]+)(?P<pm>_pm)?)?"
    r"(?:_es(?P<es>[a-z]+))?(?:_conf(?P<conf>[0-9.]+))?$"
)


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def moses_bleu(ref, pred, script):
    with tempfile.NamedTemporaryFile("w", suffix=".ref", delete=False, encoding="utf-8") as fr:
        fr.write("\n".join(ref) + "\n")
    with tempfile.NamedTemporaryFile("w", suffix=".hyp", delete=False, encoding="utf-8") as fh:
        fh.write("\n".join(pred) + "\n")
    try:
        with open(fh.name, "rb") as stdin:
            out = subprocess.run(["perl", script, fr.name], stdin=stdin,
                                 capture_output=True, check=True).stdout.decode("utf-8")
    finally:
        os.unlink(fr.name)
        os.unlink(fh.name)
    return float(re.search(r"BLEU = ([0-9.]+)", out).group(1))


def score_run(run_dir, script, use_sacrebleu):
    ref = read_lines(os.path.join(run_dir, "ref.txt"))
    pred = read_lines(os.path.join(run_dir, "pred.txt"))
    assert len(ref) == len(pred), f"{run_dir}: ref/pred length differ"
    acc = 100.0 * np.mean([r == p for r, p in zip(ref, pred)])
    dist = sum(edit_distance(r.split(), p.split()) for r, p in zip(ref, pred))
    cer = 100.0 * dist / sum(len(r.split()) for r in ref)
    out = {"acc": acc, "cer": cer,
           "bleu": moses_bleu(ref, pred, script),               # correct: hypotheses = pred
           # what seq2seq.py logs: moses_multi_bleu(ref_arr, pred_arr) puts ref in the
           # hypothesis slot, i.e. the arguments are swapped. Kept for comparability.
           "bleu_logged": moses_bleu(pred, ref, script)}
    if use_sacrebleu:
        import sacrebleu
        out["sacrebleu"] = sacrebleu.corpus_bleu(pred, [ref], tokenize="none").score
    return out


def config_name(m):
    if m.group("kind"):
        att = f"{m.group('kind')}+{m.group('score')}|D{m.group('D')}" + ("+padmask" if m.group("pm") else "")
    else:
        att = "global+dot|D3"
    extra = (f"|ES-{m.group('es')}" if m.group("es") else "") + (f"|conf{m.group('conf')}" if m.group("conf") else "")
    return f"bi={m.group('bi')}|{att}{extra}"


def paired_table(diffs):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    mean = d.mean()
    if n < 2:
        return mean, float("nan"), (float("nan"), float("nan")), float("nan")
    sd = d.std(ddof=1)
    sem = sd / np.sqrt(n)
    tcrit = stats.t.ppf(0.975, n - 1)
    p = stats.ttest_1samp(d, 0.0).pvalue if sd > 0 else float("nan")
    return mean, sd, (mean - tcrit * sem, mean + tcrit * sem), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs_dir")
    ap.add_argument("--baseline", default="bi=No|global+dot|D3")
    ap.add_argument("--sacrebleu", action="store_true")
    ap.add_argument("--bleu-script", default=None, help="path to multi-bleu.perl")
    ap.add_argument("--seeds", default=None, help="only use these seeds, e.g. 51,53,55")
    args = ap.parse_args()
    keep = {int(x) for x in args.seeds.split(",")} if args.seeds else None

    script = args.bleu_script or next(
        p for p in (os.path.join(HERE, "multi-bleu.perl"),
                    os.path.join(args.logs_dir, "..", "multi-bleu.perl")) if os.path.isfile(p))

    runs = defaultdict(dict)  # config -> seed -> metrics
    for name in sorted(os.listdir(args.logs_dir)):
        m = NAME_RE.search(name)
        run_dir = os.path.join(args.logs_dir, name)
        if not m or not os.path.isfile(os.path.join(run_dir, "pred.txt")):
            continue
        if keep is not None and int(m.group("seed")) not in keep:
            continue
        runs[config_name(m)][int(m.group("seed"))] = score_run(run_dir, script, args.sacrebleu)

    metrics = ["acc", "cer", "bleu", "bleu_logged"] + (["sacrebleu"] if args.sacrebleu else [])
    print("\n== Per-run scores (re-computed from ref.txt / pred.txt) ==")
    print(f"{'config':32s} {'seed':>4s} " + " ".join(f"{k:>9s}" for k in metrics))
    for cfg in sorted(runs):
        for seed in sorted(runs[cfg]):
            print(f"{cfg:32s} {seed:4d} " + " ".join(f"{runs[cfg][seed][k]:9.2f}" for k in metrics))

    print("\n== Mean over seeds ==")
    for cfg in sorted(runs):
        vals = {k: [runs[cfg][s][k] for s in runs[cfg]] for k in metrics}
        print(f"{cfg:32s} n={len(runs[cfg])} " +
              " ".join(f"{k}={np.mean(v):.2f}±{(np.std(v, ddof=1) if len(v) > 1 else 0):.2f}"
                       for k, v in vals.items()))

    base = runs.get(args.baseline)
    if not base:
        sys.exit(f"baseline config {args.baseline!r} not found; have: {sorted(runs)}")
    print(f"\n== Paired difference vs {args.baseline} (same seed, same split) ==")
    print("difference = variant - baseline; for CER a negative number is better")
    for cfg in sorted(runs):
        if cfg == args.baseline:
            continue
        seeds = sorted(set(runs[cfg]) & set(base))
        if not seeds:
            continue
        print(f"\n{cfg}  (n={len(seeds)} paired seeds: {seeds})")
        for k in metrics:
            diffs = [runs[cfg][s][k] - base[s][k] for s in seeds]
            mean, sd, ci, p = paired_table(diffs)
            better = sum((x < 0) if k == "cer" else (x > 0) for x in diffs)
            try:
                from scipy.stats import wilcoxon
                pw = wilcoxon(diffs, method="exact").pvalue if len(diffs) >= 2 and any(diffs) else float("nan")
            except Exception:
                pw = float("nan")
            print(f"  {k:9s} mean {mean:+6.2f}  sd {sd:5.2f}  95% CI [{ci[0]:+6.2f}, {ci[1]:+6.2f}]  "
                  f"p={p:.3f}  wilcoxon p={pw:.3f}  better on {better}/{len(diffs)}   per-seed "
                  + " ".join(f"{x:+.2f}" for x in diffs))


if __name__ == "__main__":
    main()
