"""
Figures 1, 5, 6 and 9 of the manuscript. They are drawn from values reported in the result files:
  Fig. 5  validation skill   <- results/tur02/lobo_curves.csv, results/tur03/summary.csv (Table 4)
  Fig. 6  test macro RMSE CI <- results/tur05/bootstrap_ci.csv (Tables 5 and 6)
  Fig. 9  severe-late frac.  <- results/tur05/penalty_robust_summary.csv
  Fig. 1  protocol diagram (no data)
Values are copied from those files below. Usage: python make_summary_figures.py
"""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family": "serif", "font.size": 9})

# ---- Fig. 1: protocol
fig, ax = plt.subplots(figsize=(7.2, 4.3)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
def box(x, y, w, h, t, fc, ls="-", fs=7.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04", fc=fc, ec="#333", lw=0.8, ls=ls))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=0.9, color="#333"))
G, B, O, R, Y = "#E8F1EC", "#E6EEF7", "#FBEBDD", "#F6E2E2", "#FFF8DC"
ax.text(2.35, 5.82, "Before the primary test evaluation", ha="center", fontsize=8.5, weight="bold")
ax.text(7.5, 5.82, "After protocol freeze", ha="center", fontsize=8.5, weight="bold")
ax.plot([4.95, 4.95], [0.1, 5.7], ls="--", color="#999", lw=0.8)
box(0.15, 4.55, 4.4, 1.0, "FPT rule development (Section 3.4)\nheuristic design from training-bearing behaviour;\ntest-bearing HI plots also inspected in preliminary\ndiagnostics; sensitivity analysed in Section 5.5", Y, ls="--", fs=6.9)
ax.text(0.3, 4.27, "Model development (training bearings only)", ha="left", fontsize=7.6, style="italic")
ax.add_patch(FancyBboxPatch((0.1, 0.12), 4.5, 3.98, boxstyle="round,pad=0.03", fc="none", ec="#1A7A5E", lw=0.9))
box(0.3, 3.2, 4.1, 0.75, "Features: 20 time-domain features per snapshot,\ncondition-wise z-scoring; labels A and B", G)
box(0.3, 2.1, 4.1, 0.85, "Leave-one-bearing-out validation\n(cond / pooled scope × label A / B × 3 seeds)\n→ scenario choice and epoch count E*", B)
box(0.3, 0.3, 4.1, 1.55, "Protocol frozen and hashed:\nscenarios, models, E*, metrics,\nexclusion rules, statistical comparisons", O)
arr(4.05, 4.55, 4.05, 3.95); arr(2.35, 3.2, 2.35, 2.95); arr(2.35, 2.1, 2.35, 1.85)
box(5.3, 4.55, 4.4, 0.95, "Final training on all training bearings\n(stop at E*, 10 seeds)", B)
box(5.3, 3.1, 4.4, 1.1, "Primary test evaluation (single run)\nmacro RMSE, phase-wise RMSE, late and\nsevere-late fractions, PHM-aligned penalty", R)
box(5.3, 0.3, 4.4, 2.45, "Post-hoc analyses\nbearing-level bootstrap and sign tests\nFPT-rule sensitivity (saved predictions)\nepoch sensitivity (separate retraining, 4 models)\nfailure analysis of test bearings", O)
arr(4.4, 1.07, 5.3, 5.0); arr(7.5, 4.55, 7.5, 4.2); arr(7.5, 3.1, 7.5, 2.75)
fig.tight_layout(); fig.savefig("fig01_protocol.png", dpi=300); plt.close(fig)

# ---- Fig. 5: validation skill (1 - RMSE / RMSE_constant), Table 4
sk = {"FEMTO-ST": {"cond-A": [-0.2635, 0.1020, 0.1367, 0.1354, 0.1457], "cond-B": [-0.0030, 0.1360, -0.1060, -0.1540, -0.0067],
                   "pooled-A": [-0.1968, 0.0459, 0.0929, 0.0884, 0.0977], "pooled-B": [-0.0939, 0.4069, 0.2709, 0.1359, 0.2262]},
      "XJTU-SY": {"cond-A": [-0.6229, -0.1473, -0.1016, -0.1563, -0.1034], "cond-B": [0.3311, 0.4835, 0.3875, 0.3222, 0.3613],
                  "pooled-A": [-0.2020, 0.0509, 0.0142, 0.0197, 0.0395], "pooled-B": [0.3017, 0.5011, 0.3861, 0.3681, 0.4144]}}
models = ["Ridge", "LSTM", "CNN-BiGRU", "CNN-BiGRU-MGT", "MGT [SmoothL1]"]
cols = ["#9E9E9E", "#1A7A5E", "#2471A3", "#B03A2E", "#E59866"]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
for ax, (ds, d) in zip(axes, sk.items()):
    sc = list(d); x = np.arange(len(sc)); w = 0.16
    for i, m in enumerate(models):
        ax.bar(x + (i - 2) * w, [max(d[s][i], -0.4) for s in sc], w, color=cols[i], label=m)
    ax.axhline(0, color="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(sc); ax.set_title(ds); ax.set_ylim(-0.4, 0.55)
    ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("Skill vs. constant predictor"); axes[0].legend(fontsize=6.5, loc="upper left", frameon=False)
fig.text(0.5, 0.005, "Bars truncated at −0.4 (Ridge, XJTU-SY cond-A: −0.62).", ha="center", fontsize=6.5)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("fig05_validation_skill.png", dpi=300); plt.close(fig)

# ---- Fig. 6: test macro RMSE with 95% bearing-bootstrap CI (results/tur05/bootstrap_ci.csv)
ci = {"FEMTO-ST, label B (7 bearings)": [("Constant", .1867, .1313, .2494), ("Ridge", .1304, .0780, .1908), ("LSTM", .1177, .0721, .1769),
          ("LSTM [SmoothL1]", .1142, .0681, .1715), ("CNN-GRU", .1159, .0765, .1664), ("Transformer", .1175, .0798, .1612),
          ("CNN-BiGRU", .1312, .1057, .1604), ("CNN-BiGRU-MGT", .1285, .0987, .1655), ("CNN-BiGRU-MGT [SmoothL1]", .1205, .0924, .1530)],
      "XJTU-SY, label B (4 bearings)": [("Constant", .3187, .2237, .3837), ("Ridge", .4153, .1788, .6928), ("LSTM", .4088, .1721, .6884),
          ("LSTM [SmoothL1]", .3910, .1326, .6797), ("CNN-GRU", .4201, .2000, .6725), ("Transformer", .3866, .1540, .6542),
          ("CNN-BiGRU", .3560, .1307, .5866), ("CNN-BiGRU-MGT", .3673, .1403, .6087), ("CNN-BiGRU-MGT [SmoothL1]", .3525, .1081, .5968)],
      "FEMTO-ST, label A (11 bearings)": [("Constant", .2712, .2624, .2785), ("Ridge", .3394, .2723, .4128), ("LSTM", .2807, .2299, .3298),
          ("CNN-BiGRU", .2874, .2447, .3297), ("CNN-BiGRU-MGT", .2941, .2533, .3352), ("CNN-BiGRU-MGT [SmoothL1]", .3128, .2717, .3540)],
      "XJTU-SY, label A (4 bearings)": [("Constant", .2667, .2518, .2778), ("Ridge", .3202, .2194, .4644), ("LSTM", .2500, .2023, .2837),
          ("CNN-BiGRU", .2221, .1478, .3047), ("CNN-BiGRU-MGT", .2208, .1383, .3237), ("CNN-BiGRU-MGT [SmoothL1]", .2288, .1559, .3002)]}
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4))
for ax, (t, rows) in zip(axes.ravel(), ci.items()):
    y = np.arange(len(rows))[::-1]
    for yy, (m, v, lo, hi) in zip(y, rows):
        ax.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="o", color="#555" if m in ("Constant", "Ridge") else "#2471A3", ms=4, capsize=2, lw=1)
    ax.axvline(rows[0][1], color="#B03A2E", ls="--", lw=0.9)
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows], fontsize=7); ax.set_title(t, fontsize=8.5)
    ax.set_xlabel("Macro RMSE", fontsize=7.5); ax.grid(axis="x", alpha=0.3); ax.tick_params(axis="x", labelsize=7)
fig.tight_layout(); fig.savefig("fig06_test_ci.png", dpi=300); plt.close(fig)

# ---- Fig. 9: severe-late fraction (results/tur05/penalty_robust_summary.csv)
sl = {"FEMTO-ST, label B": {"Constant": .0989, "Ridge": .0131, "LSTM": .0177, "LSTM [SmoothL1]": .0159, "CNN-GRU": .0121,
                            "Transformer": .0228, "CNN-BiGRU": .0256, "CNN-BiGRU-MGT": .0227, "CNN-BiGRU-MGT [SmoothL1]": .0340},
      "XJTU-SY, label B": {"Constant": .2934, "Ridge": .1294, "LSTM": .1247, "LSTM [SmoothL1]": .1292, "CNN-GRU": .1286,
                           "Transformer": .1260, "CNN-BiGRU": .1276, "CNN-BiGRU-MGT": .1219, "CNN-BiGRU-MGT [SmoothL1]": .1333}}
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, (t, d) in zip(axes, sl.items()):
    ms = list(d); x = np.arange(len(ms))
    ax.bar(x, [d[m] for m in ms], color=["#B03A2E" if m == "Constant" else "#9E9E9E" if m == "Ridge" else "#2471A3" for m in ms])
    ax.set_xticks(x); ax.set_xticklabels(ms, rotation=55, ha="right", fontsize=6.5); ax.set_title(t, fontsize=8.5)
    ax.set_ylabel("Severe-late fraction (e > 0.2)", fontsize=7.5); ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig("fig09_severe_late.png", dpi=300); plt.close(fig)
print("written: fig01_protocol.png fig05_validation_skill.png fig06_test_ci.png fig09_severe_late.png")
