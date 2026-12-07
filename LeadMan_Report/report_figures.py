"""Figures made for the final report that are not produced by the notebooks.
They use the CSV outputs of LeadMan_Final_Model.ipynb and the training split only (no test data).
Run from the LeadMan_Report folder:  python report_figures.py"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
O = HERE.parent / "LeadMan_Modeling" / "output"
FIG = HERE / "fig"
C_YES, C_NO, C_GREY = "#2a78d6", "#eb6834", "#9a9893"; INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.edgecolor": "#c9c8c4", "axes.labelcolor": INK2,
    "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": "#ecebe8",
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False})

# fig22: model comparison on the final feature set (validation + CV)
v = pd.read_csv(O / "model_comparison_final_validation.csv", index_col=0)
t = pd.read_csv(O / "tuning_results_final.csv", index_col="model")
models = sorted(["Random forest", "Gradient boosting", "Decision tree", "Logistic regression", "SVM (RBF)", "k-NN"],
                key=lambda m: t.loc[m, "CV ROC-AUC (mean)"])
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for i, m in enumerate(models):
    ax.errorbar(t.loc[m, "CV ROC-AUC (mean)"], i + 0.12, xerr=t.loc[m, "CV ROC-AUC (std)"], fmt="D", color=C_GREY, ms=5,
                capsize=3, lw=1.2, label="5-fold CV mean ± std (training set)" if i == 0 else None)
    ax.plot(v.loc[m, "ROC-AUC"], i - 0.12, "o", color=C_YES, ms=7, label="validation set" if i == 0 else None)
    ax.text(0.8945, i, f"{v.loc[m, 'ROC-AUC']:.3f}", va="center", ha="left", fontsize=9, color=C_YES)
ax.axvline(v.loc["Logistic regression (default)", "ROC-AUC"], color=C_NO, ls="--", lw=1.2,
           label="untuned logistic regression (validation)")
ax.set_yticks(range(len(models))); ax.set_yticklabels(models)
ax.set_xlim(0.83, 0.905); ax.set_xlabel("ROC-AUC (majority-class baseline = 0.500, off the scale)")
ax.set_title("Six tuned models on the final feature set")
ax.legend(loc="upper left", fontsize=8, frameon=True, framealpha=0.95, edgecolor="#ecebe8")
fig.savefig(FIG / "fig22_model_comparison_final.png"); plt.close(fig)

# fig18b: threshold choice (same data as the notebook's fig18, y-axis no longer cuts the dashed line)
thr = pd.read_csv(O / "threshold_table_validation.csv", index_col="threshold")
fig, ax = plt.subplots(figsize=(7.4, 4.0))
ax.plot(thr.index, thr["recall"], color=C_YES, lw=2, marker="o", ms=4, label="recall (converters found)")
ax.plot(thr.index, thr["precision"], color=C_NO, lw=2, marker="o", ms=4, label="precision (calls that convert)")
ax.plot(thr.index, thr["called %"] / 100, color=C_GREY, lw=1.6, ls="--", label="share of leads called")
ax.axvline(0.30, color=INK2, lw=1)
r = thr.loc[0.30]
ax.text(0.307, 0.99, f"chosen threshold 0.30\nrecall {r['recall']:.2f} · precision {r['precision']:.2f}\ncalls {r['called %']:.1f} % of leads",
        fontsize=8.5, color=INK2, va="top")
ax.set_xlabel("decision threshold (call the lead if score ≥ threshold)")
ax.set_ylim(0.2, 1.0)
ax.set_title("Random forest on the validation set: choosing the threshold")
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
fig.savefig(FIG / "fig18b_threshold_choice.png"); plt.close(fig)

# fig23: conversion rate by Lead Origin and Occupation (training set only)
raw = pd.read_csv(HERE.parent / "data" / "Lead Scoring.csv").replace("Select", np.nan)
raw = raw.rename(columns={"What is your current occupation": "Occupation"})
train, _ = train_test_split(raw, test_size=0.30, stratify=raw["Converted"], random_state=42)
avg = train["Converted"].mean()
fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.0))
for ax, col in zip(axes, ["Lead Origin", "Occupation"]):
    g = (train.assign(**{col: train[col].fillna("Unknown (skipped)")})
         .groupby(col)["Converted"].agg(["mean", "size"]).query("size >= 30").sort_values("mean"))
    colors = [C_GREY if i.startswith("Unknown") else C_YES for i in g.index]
    ax.barh([f"{i} (n={n:,})" for i, n in zip(g.index, g["size"])], g["mean"] * 100, color=colors)
    for y, m in enumerate(g["mean"]):
        ax.text(m * 100 + 1.5, y, f"{m*100:.0f}%", va="center", fontsize=9, color=INK2)
    ax.axvline(avg * 100, color=C_NO, ls="--", lw=1.2)
    ax.set_xlim(0, 110); ax.set_xlabel("conversion rate (%)"); ax.set_title(col)
fig.suptitle("Conversion rate by category (training set, groups with at least 30 leads; dashed line = average 38.5%)", fontsize=11, fontweight="bold", y=1.03)
fig.tight_layout()
fig.savefig(FIG / "fig23_conversion_origin_occupation.png"); plt.close(fig)
print("written:", [p.name for p in FIG.glob("fig2[23]*.png")], "fig18b_threshold_choice.png")

# fig19b: permutation importance (same numbers as the notebook's fig19, title names the train-only model)
pi = pd.read_csv(O / "permutation_importance_validation.csv", index_col=0).sort_values("ROC-AUC drop (mean)")
fig, ax = plt.subplots(figsize=(7.4, 3.8))
ax.barh(pi.index, pi["ROC-AUC drop (mean)"], xerr=pi["std"], color=C_YES, ecolor=C_GREY, capsize=0)
ax.set_xlabel("drop in validation ROC-AUC when the column is shuffled (mean ± 1 sd, 20 shuffles)")
ax.set_title("Permutation importance: random forest trained on the training set")
fig.savefig(FIG / "fig19b_permutation_importance.png"); plt.close(fig)
