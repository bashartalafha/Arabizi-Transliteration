import re, glob, os, csv
import numpy as np
from scipy import stats
rx = re.compile(r"Model_check_seed_(\d+)_.*_bi_(\w+?)_dropout_[\d.]+_attn_(\w+?)_(\w+?)_D(\d+)(.*)$")
runs = {}
for d in glob.glob("logs/Model_check_seed_*"):
    m = rx.search(os.path.basename(d))
    if not m:
        continue
    try:
        txt = open(os.path.join(d, "results.txt")).read()
    except OSError:
        continue
    a = re.search(r"Accuracy_all=\s*([0-9.]+)", txt); b = re.search(r"Bleu_all=\s*([0-9.]+)", txt)
    if not a or not b:
        continue
    seed, bi, attn, score, D, suf = m.groups()
    setup = {"": "30ep", "_es": "ES val_loss", "_esacc": "ES val_acc"}.get(suf, "ES val_acc + conf " + suf.replace("_esacc_conf", "")) 
    runs.setdefault((setup, "bi" if bi == "Yes" else "uni", attn, score), {})[int(seed)] = (100 * float(a.group(1)), float(b.group(1)))
base = {s: v for (st, bi, at, sc), r in runs.items() if (st, bi, at, sc) == ("ES val_acc", "uni", "global", "dot") for s, v in r.items()}
rows = []
print("%-22s %-4s %-7s %-7s %3s %14s %14s   %s" % ("setup", "enc", "attn", "score", "n", "word acc", "BLEU", "paired vs ES val_acc baseline (acc diff, p)"))
for k in sorted(runs):
    r = runs[k]; acc = np.array([v[0] for v in r.values()]); bl = np.array([v[1] for v in r.values()])
    common = sorted(set(r) & set(base))
    pv = ""
    if len(common) >= 3 and k != ("ES val_acc", "uni", "global", "dot"):
        x = np.array([r[s][0] for s in common]); y = np.array([base[s][0] for s in common])
        pv = "n=%d diff=%+.2f p=%.3f" % (len(common), (x - y).mean(), stats.ttest_rel(x, y).pvalue)
    sd = lambda z: z.std(ddof=1) if len(z) > 1 else float("nan")
    print("%-22s %-4s %-7s %-7s %3d %6.2f +- %5.2f %6.2f +- %5.2f   %s" % (*k, len(r), acc.mean(), sd(acc), bl.mean(), sd(bl), pv))
    rows.append([*k, len(r), acc.mean(), sd(acc), bl.mean(), sd(bl), pv])
csv.writer(open("final_results.csv", "w", newline="")).writerows([["setup", "enc", "attn", "score", "n", "acc_mean", "acc_sd", "bleu_mean", "bleu_sd", "paired"]] + rows)
