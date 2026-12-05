import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
SEEDS = [51, 53, 55, 57, 59, 61, 63]
INK, GRID, C_TRAIN, C_VAL = "#333333", "#e3e3e3", "#0072B2", "#D55E00"
def parse(path):
    tr, vl, va = [], [], []
    for line in open(path, errors="ignore"):
        if "val_loss:" in line:
            tr.append(float(re.search(r"(?<![a-z_])loss: ([0-9.]+)", line).group(1)))
            vl.append(float(re.search(r"val_loss: ([0-9.]+)", line).group(1)))
            va.append(float(re.search(r"val_accuracy: ([0-9.]+)", line).group(1)))
    return tr, vl, va
def run(attn, title, out):
    data = [parse("log_esacc_%s_%d.txt" % (attn, s)) for s in SEEDS]
    n = min(len(d[0]) for d in data)
    tr, vl, va = [np.array([d[i][:n] for d in data]) for i in range(3)]
    ep = np.arange(1, n + 1)
    best = vl.argmin(axis=1) + 1
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color=GRID, linewidth=0.8); a.set_axisbelow(True)
        a.tick_params(colors=INK, labelsize=11)
        a.set_xlabel("Epoch", color=INK, fontsize=12)
        a.axvline(best.mean(), color="#888888", linestyle=":", linewidth=1.5)
    for y, c, lab in ((tr, C_TRAIN, "train"), (vl, C_VAL, "validation")):
        m, s = y.mean(0), y.std(0, ddof=1)
        ax[0].plot(ep, m, color=c, linewidth=2, label=lab)
        ax[0].fill_between(ep, m - s, m + s, color=c, alpha=0.15, linewidth=0)
    m, s = va.mean(0), va.std(0, ddof=1)
    ax[1].plot(ep, m, color=C_VAL, linewidth=2)
    ax[1].fill_between(ep, m - s, m + s, color=C_VAL, alpha=0.15, linewidth=0)
    ax[0].set_ylabel("Cross-entropy loss", color=INK, fontsize=12)
    ax[1].set_ylabel("Validation character accuracy", color=INK, fontsize=12)
    ax[0].legend(frameon=False, fontsize=11, loc="upper right")
    tx = ax[0].get_xaxis_transform()
    ax[0].text(best.mean() + 0.5, 0.62, "validation loss minimum\nepoch %.1f +- %.1f" % (best.mean(), best.std(ddof=1)), transform=tx, fontsize=11, color=INK)
    ax[1].text(best.mean() + 0.5, 0.08, "dotted line: validation loss minimum", transform=ax[1].get_xaxis_transform(), fontsize=11, color=INK)
    fig.suptitle("%s, mean of %d seeds (epochs 1 to %d, all seeds), band = 1 SD" % (title, len(SEEDS), n), color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    be = va.argmax(axis=1) + 1
    print(title)
    print("  validation loss minimum at epoch %.1f +- %.1f (%d seeds, %d epochs)" % (best.mean(), best.std(ddof=1), len(SEEDS), n))
    print("  validation character accuracy at that epoch: %.4f, at epoch %d: %.4f" % (np.mean([va[i, best[i] - 1] for i in range(len(SEEDS))]), n, va[:, -1].mean()))
    print("  best validation accuracy epoch: %.1f +- %.1f" % (be.mean(), be.std(ddof=1)))
run("global", "Baseline (global attention)", "loss_curves_global.png")
run("localp", "Local-p attention", "loss_curves_localp.png")
