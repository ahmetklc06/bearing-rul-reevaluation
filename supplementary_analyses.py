"""
Supplementary analyses computed from saved results (no training, CPU only).

Reproduces three analyses reported in the manuscript that are not contained in the notebooks:
  (A) Robustness of the label-B findings to the FPT rule on FIXED bearing sets
      -> Section 5.5, Table 8 and Fig. 10
  (B) Label-A test results on the seven FEMTO-ST bearings used for label B
      -> Section 5.2, Table 6 (middle block)
  (C) Window-weighted versus bearing-balanced constant predictor
      -> Sections 4.1 and 5.2

Usage:  python supplementary_analyses.py --results results
        (the folder that contains tur4/ and tur6/)
"""
import argparse, os
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results")
ap.add_argument("--figure", default="fig10_sensitivity_fixed.png")
R = ap.parse_args().results
CONST = "Sabit tahmin"          # name of the constant predictor in the saved files
DEEP = ["LSTM", "LSTM [SmoothL1]", "CNN-GRU", "Transformer", "CNN-BiGRU", "CNN-BiGRU-MGT", "CNN-BiGRU-MGT [SmoothL1]"]
W = 64
pd.set_option("display.width", 220)

# ---------------------------------------------------------------- (A) fixed-set FPT sensitivity
ev = pd.read_csv(os.path.join(R, "tur6", "eval_grid_per_bearing.csv"))
fg = pd.read_csv(os.path.join(R, "tur6", "fpt_grid.csv"))
params = fg[["combo", "k_mad", "rel_margin", "persist_ratio", "baseline_ratio"]].drop_duplicates().set_index("combo")
REF = params[(params.k_mad == 4) & (params.rel_margin == 0.10) & (params.persist_ratio == 0.02) & (params.baseline_ratio == 0.20)].index[0]
n_combo = params.shape[0]
detected = fg[fg.has_pred].groupby(["dataset", "bearing"]).fpt.apply(lambda s: s.notna().sum())
main_set = {ds: sorted(ev[ev.dataset == ds].bearing.unique()) for ds in ("FEMTO", "XJTU")}
common_set = {ds: sorted(b for b in main_set[ds] if detected[(ds, b)] == n_combo) for ds in main_set}

print("=" * 100, "\n(A) FPT-rule sensitivity on fixed bearing sets (Table 8)\n")
print("Common set (detected in all settings):", common_set)
summary = []
for ds in ("FEMTO", "XJTU"):
    for name, bs in (("common", common_set[ds]), ("full", main_set[ds])):
        sub = ev[(ev.dataset == ds) & ev.bearing.isin(bs)]
        ok = sub.groupby("combo").bearing.nunique(); ok = ok[ok == len(bs)].index
        rows = []
        for c in ok:
            g = sub[sub.combo == c]
            mac = g.groupby("model").rmse.mean(); sl = g.groupby("model").severe_late.mean()
            rows.append(dict(C1=(mac[DEEP] < mac[CONST]).all(),
                             C2=abs(mac["CNN-BiGRU-MGT"] - mac["CNN-BiGRU"]) < 0.02,
                             C3=(sl[DEEP] < sl[CONST]).all(),
                             ridge_gap=mac["Ridge"] - mac[DEEP].min(),
                             mgt=mac["CNN-BiGRU-MGT"] - mac["CNN-BiGRU"], best=mac[DEEP].idxmin()))
        r = pd.DataFrame(rows); n = len(r)
        summary.append(dict(dataset=ds, set=name, bearings=len(bs), settings=n,
                            all_deep_better_than_constant=f"{int(r.C1.sum())}/{n}",
                            mgt_effect_below_0_02=f"{int(r.C2.sum())}/{n}",
                            fewer_severe_late=f"{int(r.C3.sum())}/{n}",
                            ridge_minus_best_deep=f"{r.ridge_gap.median():.3f} [{r.ridge_gap.min():.3f}, {r.ridge_gap.max():.3f}]",
                            mgt_minus_bigru=f"[{r.mgt.min():+.4f}, {r.mgt.max():+.4f}]",
                            best_deep=r.best.value_counts().to_dict()))
print(pd.DataFrame(summary).to_string(index=False))
for (ds, b), k in detected.items():
    if k < n_combo:
        nd = fg[(fg.dataset == ds) & (fg.bearing == b) & fg.fpt.isna()]
        print(f"  {ds} {b}: not detected in {len(nd)} settings; "
              f"persist={sorted(map(float, nd.persist_ratio.unique()))}, baseline={sorted(map(float, nd.baseline_ratio.unique()))}, "
              f"k_mad={sorted(map(float, nd.k_mad.unique()))}")

try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    order = [CONST, "Ridge"] + DEEP
    panels = [("FEMTO", "common"), ("FEMTO", "full"), ("XJTU", "common"), ("XJTU", "full")]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for ax, (ds, name) in zip(axes.ravel(), panels):
        bs = common_set[ds] if name == "common" else main_set[ds]
        sub = ev[(ev.dataset == ds) & ev.bearing.isin(bs)]
        ok = sub.groupby("combo").bearing.nunique(); ok = ok[ok == len(bs)].index
        mac = sub[sub.combo.isin(ok)].groupby(["combo", "model"]).rmse.mean().unstack()
        ax.boxplot([mac[m].values for m in order], widths=0.55)
        ax.scatter(range(1, len(order) + 1), [mac.loc[REF, m] for m in order], marker="D", color="#B03A2E", s=12, zorder=3)
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels(["Constant" if m == CONST else m for m in order], rotation=40, ha="right", fontsize=6.5)
        ax.set_title(f"{'FEMTO-ST' if ds == 'FEMTO' else 'XJTU-SY'}, {name} set ({len(bs)} bearings, {len(ok)} settings)", fontsize=8.5)
        ax.set_ylabel("Macro RMSE (label B)", fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(ap.parse_args().figure, dpi=300); print("Figure written:", ap.parse_args().figure)
except ImportError:
    pass

# ---------------------------------------------------------------- (B) label A on the label-B bearings
res = pd.read_csv(os.path.join(R, "tur4", "test_results.csv"))
base = pd.read_csv(os.path.join(R, "tur4", "test_baselines.csv"))
B7 = sorted(res[(res.label == "B") & (res.dataset == "FEMTO")].bearing.unique())
A = res[(res.label == "A") & (res.dataset == "FEMTO")]; Ab = base[(base.label == "A") & (base.dataset == "FEMTO")]
rng = np.random.default_rng(2026); NB = 10000
print("\n" + "=" * 100, f"\n(B) FEMTO-ST label A on the seven label-B bearings (Table 6): {B7}\n")
for tag, bears in (("all 11 bearings (check against Table 6)", sorted(A.bearing.unique())), ("same 7 bearings as label B", B7)):
    a = A[A.bearing.isin(bears)]; ab = Ab[Ab.bearing.isin(bears)]
    macro = a.groupby(["model", "seed"]).rmse.mean().groupby("model").agg(["mean", "std"])
    pb = pd.concat([a.groupby(["model", "bearing"]).rmse.mean().unstack("model"),
                    ab.groupby(["bearing", "model"]).rmse.mean().unstack("model")], axis=1)
    c = pb[CONST]; idx = rng.integers(0, len(pb), size=(NB, len(pb))); rows = []
    for m in [CONST, "Ridge", "LSTM", "CNN-BiGRU", "CNN-BiGRU-MGT", "CNN-BiGRU-MGT [SmoothL1]"]:
        v = pb[m].values; d = (pb[m] - c).values; wins = int((d < 0).sum())
        rows.append(dict(model=m, macro=round(v.mean(), 4), sd=round(macro.loc[m, "std"], 4) if m in macro.index else None,
                         ci=f"[{np.percentile(v[idx].mean(1), 2.5):.3f}, {np.percentile(v[idx].mean(1), 97.5):.3f}]",
                         skill=round(1 - v.mean() / c.mean(), 3), better_than_constant=f"{wins}/{len(pb)}",
                         diff_ci=f"[{np.percentile(d[idx].mean(1), 2.5):.3f}, {np.percentile(d[idx].mean(1), 97.5):.3f}]"))
    print(f"--- {tag}\n" + pd.DataFrame(rows).to_string(index=False))

# ---------------------------------------------------------------- (C) bearing-balanced constant predictor
fa = pd.read_csv(os.path.join(R, "tur4", "fpt_all.csv"))
def lab(N, f, kind):
    t = np.arange(N)
    if kind == "A": return (N - 1 - t) / (N - 1)
    y = np.ones(N); d = t > f; y[d] = (N - 1 - t[d]) / max(N - 1 - f, 1); return np.clip(y, 0, 1)
print("\n" + "=" * 100, "\n(C) Constant predictor: window-weighted (used) vs bearing-balanced (Section 5.2)\n")
for ds in ("FEMTO", "XJTU"):
    tr = fa[(fa.dataset == ds) & (fa.split == "train")]; te = fa[(fa.dataset == ds) & (fa.split == "test")]
    for kind in "AB":
        trl = [lab(int(r.N), r.fpt, kind)[W - 1::4] for r in tr.itertuples()]
        c_win = np.concatenate(trl).mean(); c_bal = np.mean([x.mean() for x in trl])
        tb = [(int(r.N), r.fpt) for r in te.itertuples() if kind == "A" or not pd.isna(r.fpt)]
        macro = lambda c: np.mean([np.sqrt(np.mean((c - lab(N, f, kind)[W - 1:]) ** 2)) for N, f in tb])
        print(f"{ds} label {kind} ({len(tb)} test bearings): window-weighted {macro(c_win):.4f} | bearing-balanced {macro(c_bal):.4f}")
