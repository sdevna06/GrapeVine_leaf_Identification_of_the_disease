"""Step 4 - statistics, tables and figures from cv_predictions.csv.

The statistical unit is the VINEYARD (28), not the image: differences are computed per
vineyard (averaged over seeds) and summarised with a 95% bootstrap over vineyards
(10,000 resamples) and a Wilcoxon signed-rank test.

Sections:
 1 pooled performance            image_only / fusion / fusion_shuffled (vineyard protocol)
 2 metadata effect               fusion and fusion_shuffled vs image_only
 3 class-wise metrics
 4 label-noise experiment        training on JSON labels vs corrected labels
 5 split protocol comparison     random image-level CV vs leave-vineyards-out
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from common import CLASSES, OUT, df_to_md, metrics

import sys
DEDUP = "--dedup" in sys.argv                     # python 04_analysis.py --dedup
pred = pd.read_csv(OUT / ("cv_predictions_dedup.csv" if DEDUP else "cv_predictions.csv"))
if DEDUP:
    OUT = OUT / "dedup_results"
    OUT.mkdir(exist_ok=True)
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
rng = np.random.RandomState(42)
MODELS = ["image_only", "fusion", "fusion_shuffled"]
bbs = sorted(pred["backbone"].unique())
md = ["# Final results\n"]


def pooled(df, keys, truth="true"):
    rows = []
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        rows.append({**dict(zip(keys, k)), **metrics(g[truth], g["pred"])})
    return pd.DataFrame(rows)


def mean_sd(per_seed, keys, cols=("accuracy", "macro_f1")):
    a = per_seed.groupby(keys)[list(cols)].agg(["mean", "std"])
    a.columns = [f"{c}_{s}" for c, s in a.columns]
    return a.reset_index()


def paired(pvA, pvB, label, backbone, metric):
    """pvA, pvB: Series indexed by vineyard. Difference = A - B (percentage points)."""
    d = (pvA - pvB.reindex(pvA.index)).dropna()
    boots = np.array([rng.choice(d.values, len(d), replace=True).mean() for _ in range(10000)])
    try:
        p = wilcoxon(d.values).pvalue
    except ValueError:
        p = np.nan
    return {"backbone": backbone, "comparison": label, "metric": metric,
            "mean_diff_pp": 100 * d.mean(), "ci95_low_pp": 100 * np.percentile(boots, 2.5),
            "ci95_high_pp": 100 * np.percentile(boots, 97.5), "vineyards_better": int((d > 0).sum()),
            "vineyards_worse": int((d < 0).sum()), "wilcoxon_p": p, "n_vineyards": len(d)}


def vineyard_means(df, truth="true"):
    """per backbone/model/vineyard metrics, averaged over seeds"""
    pv = pooled(df, ["backbone", "protocol", "model", "seed", "vineyard"], truth)
    return pv.groupby(["backbone", "protocol", "model", "vineyard"])[["accuracy", "macro_f1"]].mean()


V = pred[pred["protocol"] == "vineyard"]
R = pred[pred["protocol"] == "random"]
n_seeds = V["seed"].nunique()

# ---------------------------------------------------------------- 1
ps = pooled(V[V["model"].isin(MODELS)], ["backbone", "model", "seed"])
ps.to_csv(OUT / "pooled_metrics_per_seed.csv", index=False)
t1 = mean_sd(ps, ["backbone", "model"], ("accuracy", "macro_f1", "balanced_accuracy"))
t1["model"] = pd.Categorical(t1["model"], MODELS)
t1 = t1.sort_values(["backbone", "model"])
t1.to_csv(OUT / "pooled_metrics_summary.csv", index=False)
md += [f"## 1. Pooled performance, leave-vineyards-out (mean and SD over {n_seeds} seeds)\n",
       df_to_md(t1), ""]

# ---------------------------------------------------------------- 2
pv = vineyard_means(V[V["model"].isin(MODELS)])
pv.reset_index().to_csv(OUT / "per_vineyard_metrics.csv", index=False)
rows = []
for bb in bbs:
    base = pv.loc[(bb, "vineyard", "image_only")]
    for other in ("fusion", "fusion_shuffled"):
        oth = pv.loc[(bb, "vineyard", other)]
        for metric in ("accuracy", "macro_f1"):
            rows.append(paired(oth[metric], base[metric], f"{other} - image_only", bb, metric))
t2 = pd.DataFrame(rows)
t2.to_csv(OUT / "vineyard_level_comparison.csv", index=False)
md += ["## 2. Effect of metadata (unit = vineyard)\n",
       "Percentage points; positive = first model better. CI = bootstrap over vineyards.\n",
       df_to_md(t2, "{:.3f}"), ""]

# ---------------------------------------------------------------- 3
rows = []
for (bb, seed, model), g in V[V["model"].isin(MODELS)].groupby(["backbone", "seed", "model"]):
    p, r, f, _ = precision_recall_fscore_support(g["true"], g["pred"], labels=range(4), zero_division=0)
    for i, c in enumerate(CLASSES):
        rows.append({"backbone": bb, "seed": seed, "model": model, "class": c,
                     "precision": p[i], "recall": r[i], "f1": f[i]})
t3 = pd.DataFrame(rows).groupby(["backbone", "model", "class"])[["precision", "recall", "f1"]].mean().reset_index()
t3["model"] = pd.Categorical(t3["model"], MODELS)
t3 = t3.sort_values(["backbone", "class", "model"])
t3.to_csv(OUT / "classwise_metrics.csv", index=False)
md += ["## 3. Class-wise metrics (mean over seeds)\n", df_to_md(t3), ""]

# ---------------------------------------------------------------- 4
noise_rows, noise_cmp = [], []
J = V[V["model"] == "image_only_jsontrain"]
if len(J):
    for bb in bbs:
        for label, df_, truth in [("train corrected -> test corrected", V[V["model"] == "image_only"], "true"),
                                  ("train JSON -> test JSON (naive)", J, "true_json"),
                                  ("train JSON -> test corrected", J, "true")]:
            g = df_[df_["backbone"] == bb]
            if len(g):
                s = pooled(g, ["seed"], truth)
                noise_rows.append({"backbone": bb, "setting": label,
                                   "accuracy_mean": s["accuracy"].mean(), "accuracy_sd": s["accuracy"].std(),
                                   "macro_f1_mean": s["macro_f1"].mean(), "macro_f1_sd": s["macro_f1"].std()})
        pvj = vineyard_means(J)
        pvc = vineyard_means(V[V["model"] == "image_only"])
        for metric in ("accuracy", "macro_f1"):
            noise_cmp.append(paired(pvc.loc[(bb, "vineyard", "image_only")][metric],
                                    pvj.loc[(bb, "vineyard", "image_only_jsontrain")][metric],
                                    "corrected-label training - JSON-label training (both tested on corrected)",
                                    bb, metric))
    t4 = pd.DataFrame(noise_rows)
    t4c = pd.DataFrame(noise_cmp)
    t4.to_csv(OUT / "label_noise_summary.csv", index=False)
    t4c.to_csv(OUT / "label_noise_paired.csv", index=False)
    md += ["## 4. Label-noise experiment\n",
           "What happens if the original JSON labels are used as ground truth?\n",
           df_to_md(t4), "", df_to_md(t4c, "{:.3f}"), ""]

# ---------------------------------------------------------------- 5
prot_rows, prot_cmp = [], []
if len(R):
    for bb in bbs:
        for name, df_ in [("random image-level CV", R), ("leave-vineyards-out CV", V[V["model"] == "image_only"])]:
            g = df_[df_["backbone"] == bb]
            if len(g):
                s = pooled(g, ["seed"])
                prot_rows.append({"backbone": bb, "protocol": name,
                                  "accuracy_mean": s["accuracy"].mean(), "accuracy_sd": s["accuracy"].std(),
                                  "macro_f1_mean": s["macro_f1"].mean(), "macro_f1_sd": s["macro_f1"].std()})
        pr = vineyard_means(R[R["model"] == "image_only"])
        pvv = vineyard_means(V[V["model"] == "image_only"])
        for metric in ("accuracy", "macro_f1"):
            prot_cmp.append(paired(pr.loc[(bb, "random", "image_only")][metric],
                                   pvv.loc[(bb, "vineyard", "image_only")][metric],
                                   "random CV - leave-vineyards-out CV", bb, metric))
    t5, t5c = pd.DataFrame(prot_rows), pd.DataFrame(prot_cmp)
    t5.to_csv(OUT / "protocol_comparison_summary.csv", index=False)
    t5c.to_csv(OUT / "protocol_comparison_paired.csv", index=False)
    md += ["## 5. Random split vs vineyard split\n", df_to_md(t5), "", df_to_md(t5c, "{:.3f}"), ""]

(OUT / "results_tables.md").write_text("\n".join(md), encoding="utf-8")

# ---------------------------------------------------------------- figures
def grouped_bar(ax, table, cat, groups, valcol, sdcol):
    w = 0.8 / len(groups)
    for i, gname in enumerate(groups):
        vals = [table[(table.backbone == b) & (table[cat] == gname)][valcol].values for b in bbs]
        sds = [table[(table.backbone == b) & (table[cat] == gname)][sdcol].values for b in bbs]
        vals = [v[0] if len(v) else np.nan for v in vals]
        sds = [s[0] if len(s) else 0 for s in sds]
        ax.bar(np.arange(len(bbs)) + (i - (len(groups) - 1) / 2) * w, vals, w, yerr=sds, capsize=3, label=gname)
    ax.set_xticks(np.arange(len(bbs)))
    ax.set_xticklabels(bbs)
    ax.legend(fontsize=8)


fig, ax = plt.subplots(figsize=(1.8 * len(bbs) + 3, 4))
grouped_bar(ax, t1, "model", MODELS, "macro_f1_mean", "macro_f1_std")
ax.set_ylabel("Macro F1 (leave-vineyards-out)")
ax.set_ylim(max(0, t1["macro_f1_mean"].min() - 0.08), 1)
fig.tight_layout(); fig.savefig(FIG / "macro_f1_by_model.png", dpi=200); plt.close(fig)

if noise_rows:
    fig, ax = plt.subplots(figsize=(1.8 * len(bbs) + 4, 4))
    grouped_bar(ax, t4, "setting", list(t4["setting"].unique()), "accuracy_mean", "accuracy_sd")
    ax.set_ylabel("Accuracy"); ax.set_ylim(max(0, t4["accuracy_mean"].min() - 0.1), 1)
    ax.set_title("Effect of using the original JSON labels")
    fig.tight_layout(); fig.savefig(FIG / "label_noise.png", dpi=200); plt.close(fig)

if prot_rows:
    fig, ax = plt.subplots(figsize=(1.8 * len(bbs) + 3, 4))
    grouped_bar(ax, t5, "protocol", list(t5["protocol"].unique()), "accuracy_mean", "accuracy_sd")
    ax.set_ylabel("Accuracy"); ax.set_ylim(max(0, t5["accuracy_mean"].min() - 0.1), 1)
    ax.set_title("Random vs vineyard-held-out evaluation")
    fig.tight_layout(); fig.savefig(FIG / "protocol_comparison.png", dpi=200); plt.close(fig)

for bb in bbs:
    d = (100 * (pv.loc[(bb, "vineyard", "fusion")]["macro_f1"]
                - pv.loc[(bb, "vineyard", "image_only")]["macro_f1"])).sort_values()
    fig, ax = plt.subplots(figsize=(6, 7))
    ax.barh(d.index, d.values, color=np.where(d.values >= 0, "#2a9d8f", "#e76f51"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Macro F1 difference, fusion - image_only (pp)")
    ax.set_title(f"{bb}: effect of metadata per vineyard")
    fig.tight_layout(); fig.savefig(FIG / f"per_vineyard_difference_{bb}.png", dpi=200); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, m in zip(axes, ["image_only", "fusion"]):
        g = V[(V.backbone == bb) & (V.model == m)]
        cm = confusion_matrix(g["true"], g["pred"], labels=range(4)).astype(float)
        cm /= cm.sum(1, keepdims=True)
        ax.imshow(cm, vmin=0, vmax=1, cmap="Blues")
        ax.set_xticks(range(4)); ax.set_yticks(range(4))
        ax.set_xticklabels(CLASSES, rotation=30); ax.set_yticklabels(CLASSES)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 else "black")
        ax.set_title(f"{bb} - {m}"); ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(FIG / f"confusion_{bb}.png", dpi=200); plt.close(fig)

print("\n".join(md))
print(f"\nTables: {OUT / 'results_tables.md'}\nFigures: {FIG}")
