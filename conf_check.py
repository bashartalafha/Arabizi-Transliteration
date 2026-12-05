import re, glob, os
import numpy as np
from scipy import stats
EMPH = {"\u0635": "\u0633", "\u0637": "\u062a", "\u0636": "\u062f"}
def rate(d):
    ref = [l.strip().split(" ") for l in open(d + "/ref.txt", encoding="utf-8")]
    pred = [l.strip().split(" ") for l in open(d + "/pred.txt", encoding="utf-8")]
    tot = err = 0
    for r, p in zip(ref, pred):
        for i, c in enumerate(r):
            if c in EMPH:
                tot += 1
                if i < len(p) and p[i] == EMPH[c]:
                    err += 1
    return 100.0 * err / tot
rx = re.compile(r"Model_check_seed_(\d+)_.*_bi_No_dropout_[\d.]+_attn_global_dot_D3(_esacc.*)$")
res = {}
for d in glob.glob("logs/Model_check_seed_*_esacc*"):
    m = rx.search(os.path.basename(d))
    if not m:
        continue
    try:
        res.setdefault(m.group(2), {})[int(m.group(1))] = rate(d)
    except OSError:
        pass
base = res["_esacc"]
for k in sorted(res):
    r = res[k]; common = sorted(set(r) & set(base))
    x = np.array([r[s] for s in common]); y = np.array([base[s] for s in common])
    line = "%-16s n=%d  emphatic->plain error rate %.2f%%" % (k, len(r), np.mean(list(r.values())))
    if k != "_esacc" and len(common) >= 3:
        line += "   paired diff %+.2f  p=%.3f" % ((x - y).mean(), stats.ttest_rel(x, y).pvalue)
    print(line)
