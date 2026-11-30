"""Figures for the bank churn case study."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.ticker import FuncFormatter

NAVY, TEAL, GOLD, RED, BG = "#14213d", "#1f8a8a", "#d4a017", "#c0392b", "#f7f8fa"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG,
                     "font.size": 11, "axes.edgecolor": "#8893a4",
                     "axes.labelcolor": NAVY, "text.color": NAVY,
                     "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.spines.top": False, "axes.spines.right": False})
R = json.load(open("outputs/results.json"))

# --- 1. segment reliability: predicted / actual ------------------------------
rows = []
for dim, items in R["segment_audit"].items():
    for it in items:
        if it["n"] >= 50 and it["pred_over_actual"]:
            rows.append({**it, "dim": dim})
d = pd.DataFrame(rows).sort_values("pred_over_actual")
labels = d["segment"] + "   (" + d["dim"].str.replace("_", " ") + ", n=" + d["n"].astype(str) + ")"
fig, ax = plt.subplots(figsize=(8.6, 6.0))
ratio = d["pred_over_actual"].to_numpy()
ypos = np.arange(len(d))
cols = [RED if r < 0.9 else (GOLD if r > 1.05 else TEAL) for r in ratio]
ax.hlines(ypos, 1, ratio, color=cols, lw=3, alpha=0.75)
ax.scatter(ratio, ypos, s=85, color=cols, zorder=3, edgecolor="white", lw=1.2)
ax.axvline(1.0, color=NAVY, lw=1.6)
ax.set_yticks(ypos, labels, fontsize=9.5)
for yp, r in zip(ypos, ratio):
    ax.annotate(f"{r:.2f}", (r, yp), textcoords="offset points",
                xytext=(12 if r >= 1 else -26, -4), fontsize=9.5, color=NAVY)
ax.set_xlim(0.72, 1.20)
ax.set_xlabel("Predicted risk \u00f7 actual risk inside the segment")
ax.set_title("Calibrated on the whole test set, off inside segments\n"
             "left of the line = the model under-states that segment's risk",
             loc="left", fontsize=12.5, pad=14)
fig.tight_layout(); fig.savefig("outputs/fig_segment_calibration.png", dpi=150)

# --- 2. PR-AUC by segment ----------------------------------------------------
pr = d[d["pr_auc"].notna()].sort_values("pr_auc")
fig, ax = plt.subplots(figsize=(8.2, 5.4))
ax.barh(pr["segment"] + "  (" + pr["dim"].str.replace("_", " ") + ")",
        pr["pr_auc"], color=[TEAL if v >= 0.6 else GOLD for v in pr["pr_auc"]])
agg = R["models"]["xgboost_tuned"]["pr_auc"]
ax.axvline(agg, color=NAVY, lw=1.6)
ax.annotate(f"whole test set: {agg:.3f}", (agg, -0.6), fontsize=9,
            color=NAVY, ha="center")
ax.set_xlabel("PR-AUC inside the segment")
ax.set_title("One headline number, very different reliability underneath",
             loc="left", fontsize=12.5, pad=12)
fig.tight_layout(); fig.savefig("outputs/fig_segment_prauc.png", dpi=150)

# --- 3. sensitivity: how many customers are worth contacting ------------------
s = pd.DataFrame(R["sensitivity"])
piv = s.pivot(index="annual_margin_per_product_eur", columns="uplift",
              values="customers_worth_contacting")
fig, ax = plt.subplots(figsize=(7.4, 4.8))
im = ax.imshow(piv.values, cmap="BuGn", aspect="auto")
ax.set_xticks(range(len(piv.columns)), [f"{c:.0%}" for c in piv.columns])
ax.set_yticks(range(len(piv.index)), [f"€{int(i)}" for i in piv.index])
ax.set_xlabel("Assumed uplift (share of contacted leavers saved)")
ax.set_ylabel("Assumed annual margin per product")
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        v = int(piv.values[i, j])
        ax.text(j, i, v, ha="center", va="center", fontsize=12,
                color="white" if v > 300 else NAVY, weight="bold")
ax.set_title("Same model, same 2,000 customers: who is worth a call\n"
             "depends entirely on two numbers the data cannot give you",
             loc="left", fontsize=12.5, pad=12)
fig.tight_layout(); fig.savefig("outputs/fig_sensitivity.png", dpi=150)

# --- 4. cumulative net profit vs contacts ------------------------------------
pl = pd.read_csv("outputs/retention_priority_list.csv")
cum = pl["expected_value_of_contact_eur"].cumsum().to_numpy()
k = int((pl["expected_value_of_contact_eur"] > 0).sum())
fig, ax = plt.subplots(figsize=(8.2, 5.0))
ax.plot(np.arange(1, len(cum) + 1), cum, color=TEAL, lw=2.2)
ax.axhline(0, color="#8893a4", lw=1)
ax.axvline(k, color=GOLD, lw=1.6, ls="--")
ax.annotate(f"stop here: {k} customers\nnet €{cum[k-1]:,.0f}", (k, cum[k - 1]),
            textcoords="offset points", xytext=(18, -34), fontsize=10,
            color=NAVY, weight="bold")
ax.set_xlabel("Customers contacted, ranked by expected value")
ax.set_ylabel("Cumulative expected net result (€)")
ax.set_title("Calling further down the list destroys the gain\n"
             "baseline assumptions: €120 margin per product, €40 offer, 25% uplift",
             loc="left", fontsize=12.5, pad=12)
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"€{v:,.0f}"))
fig.tight_layout(); fig.savefig("outputs/fig_cumulative.png", dpi=150)

# --- 5. SHAP drivers ---------------------------------------------------------
from sklearn.model_selection import train_test_split
from features import load_features
X, y, num_cols, cat_cols = load_features()
X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.40, stratify=y,
                                            random_state=7)
X_cal, X_te, y_cal, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50,
                                            stratify=y_tmp, random_state=7)
import pipeline_model  # fits the same xgb pipeline
model = pipeline_model.fit_model(X_tr, y_tr, num_cols, cat_cols)
pre = model.named_steps["pre"]
Xt = pre.transform(X_te)
names = pre.get_feature_names_out()
expl = shap.TreeExplainer(model.named_steps["clf"])
sv = expl.shap_values(Xt)
order = np.argsort(np.abs(sv).mean(0))[::-1][:10]
fig, ax = plt.subplots(figsize=(8.2, 5.2))
clean = [n.split("__")[-1] for n in names[order]][::-1]
ax.barh(clean, np.abs(sv).mean(0)[order][::-1], color=NAVY)
ax.set_xlabel("Mean |SHAP| — contribution to the predicted log-odds")
ax.set_title("What the model actually uses", loc="left", fontsize=12.5, pad=12)
fig.tight_layout(); fig.savefig("outputs/fig_shap.png", dpi=150)
json.dump({n.split("__")[-1]: round(float(v), 4)
           for n, v in zip(names[order], np.abs(sv).mean(0)[order])},
          open("outputs/shap_drivers.json", "w"), indent=2)
print("figures written")
