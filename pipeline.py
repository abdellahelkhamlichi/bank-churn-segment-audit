"""Retail-bank churn: model, segment reliability audit, and a targeting decision.

Run: python3 pipeline.py
Writes outputs/results.json and outputs/retention_priority_list.csv
"""
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from features import PROTECTED, load_features, load_raw

SEED = 7

# ---- business assumptions (change these, the conclusions move) --------------
ANNUAL_MARGIN_PER_PRODUCT = 120.0   # EUR of annual margin per product held
OFFER_COST = 40.0                   # EUR cost of one retention offer
UPLIFT = 0.25                       # share of contacted leavers actually saved
# -----------------------------------------------------------------------------

raw = load_raw()
X, y, num_cols, cat_cols = load_features()

# three-way split: train / calibration / test
X_tr, X_tmp, y_tr, y_tmp, i_tr, i_tmp = train_test_split(
    X, y, np.arange(len(y)), test_size=0.40, stratify=y, random_state=SEED)
X_cal, X_te, y_cal, y_te, i_cal, i_te = train_test_split(
    X_tmp, y_tmp, i_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

pre = ColumnTransformer(
    [("num", StandardScaler(), num_cols),
     ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)])

logreg = Pipeline([("pre", pre),
                   ("clf", LogisticRegression(max_iter=4000, C=5.67301))])
xgb = Pipeline([("pre", pre),
                ("clf", XGBClassifier(n_estimators=212, max_depth=4,
                                      learning_rate=0.03403, subsample=0.9196,
                                      colsample_bytree=0.70318,
                                      reg_lambda=0.19811, min_child_weight=3,
                                      eval_metric="logloss", random_state=SEED))])
logreg.fit(X_tr, y_tr)
xgb.fit(X_tr, y_tr)

p_lr_te = logreg.predict_proba(X_te)[:, 1]
p_xgb_te = xgb.predict_proba(X_te)[:, 1]
p_xgb_cal = xgb.predict_proba(X_cal)[:, 1]

# ---- does isotonic calibration actually help? decide on held-out data -------
fit_i, eval_i = train_test_split(np.arange(len(y_cal)), test_size=0.5,
                                 stratify=y_cal, random_state=SEED)
iso = IsotonicRegression(out_of_bounds="clip").fit(p_xgb_cal[fit_i], y_cal[fit_i])
brier_raw = brier_score_loss(y_cal[eval_i], p_xgb_cal[eval_i])
brier_iso = brier_score_loss(y_cal[eval_i], iso.predict(p_xgb_cal[eval_i]))
use_isotonic = bool(brier_iso < brier_raw)
p_final_te = iso.predict(p_xgb_te) if use_isotonic else p_xgb_te


def scores(y_true, p):
    return {"roc_auc": round(float(roc_auc_score(y_true, p)), 4),
            "pr_auc": round(float(average_precision_score(y_true, p)), 4),
            "brier": round(float(brier_score_loss(y_true, p)), 4),
            "pred_over_actual": round(float(p.mean() / y_true.mean()), 4)}


results = {
    "n_total": int(len(y)), "churn_rate": round(float(y.mean()), 4),
    "split": {"train": int(len(y_tr)), "calibration": int(len(y_cal)),
              "test": int(len(y_te))},
    "models": {"logistic_regression": scores(y_te, p_lr_te),
               "xgboost_tuned": scores(y_te, p_xgb_te),
               "xgboost_isotonic": scores(y_te, iso.predict(p_xgb_te))},
    "calibration_decision": {
        "brier_raw_heldout": round(float(brier_raw), 4),
        "brier_isotonic_heldout": round(float(brier_iso), 4),
        "isotonic_applied": use_isotonic},
    "assumptions": {"annual_margin_per_product_eur": ANNUAL_MARGIN_PER_PRODUCT,
                    "offer_cost_eur": OFFER_COST, "assumed_uplift": UPLIFT},
    "protected_attributes_excluded_from_model": PROTECTED,
}

# ---- segment reliability audit ---------------------------------------------
te = raw.iloc[i_te].copy()
te["p"] = p_final_te
te["y"] = y_te
te["age_band"] = pd.cut(te["Age"], [17, 29, 39, 49, 59, 100],
                        labels=["18-29", "30-39", "40-49", "50-59", "60+"])
te["products"] = te["Num Of Products"].clip(upper=3).map(
    {1: "1 product", 2: "2 products", 3: "3+ products"})
te["activity"] = te["Is Active Member"].map({1: "active", 0: "inactive"})

def top_decile_lift(g):
    k = max(1, int(round(0.10 * len(g))))
    top = g.nlargest(k, "p")
    base = g["y"].mean()
    return float(top["y"].mean() / base) if base > 0 else float("nan")

audit = {}
for col in ["Geography", "age_band", "products", "activity", "Gender"]:
    rows = []
    for name, g in te.groupby(col, observed=True):
        row = {"segment": str(name), "n": int(len(g)),
               "actual_churn": round(float(g["y"].mean()), 4),
               "mean_predicted": round(float(g["p"].mean()), 4),
               "pred_over_actual": round(float(g["p"].mean() / g["y"].mean()), 4)
               if g["y"].mean() > 0 else None,
               "top_decile_lift": round(top_decile_lift(g), 2)}
        row["pr_auc"] = (round(float(average_precision_score(g["y"], g["p"])), 4)
                         if g["y"].nunique() == 2 and len(g) >= 100 else None)
        rows.append(row)
    audit[col] = sorted(rows, key=lambda r: -r["n"])
results["segment_audit"] = audit

# worst calibration offender, for the headline
flat = [(c, r) for c, rs in audit.items() for r in rs
        if r["pred_over_actual"] and r["n"] >= 100]
worst = max(flat, key=lambda t: abs(np.log(t[1]["pred_over_actual"])))
results["worst_calibrated_segment"] = {"dimension": worst[0], **worst[1]}

# ---- decision layer ---------------------------------------------------------
value_te = ANNUAL_MARGIN_PER_PRODUCT * te["Num Of Products"].to_numpy()
ev = p_final_te * UPLIFT * value_te - OFFER_COST


def campaign(mask, label):
    contacted = int(mask.sum())
    saved = float((p_final_te[mask] * UPLIFT * value_te[mask]).sum())
    cost = OFFER_COST * contacted
    return {"policy": label, "contacted": contacted,
            "expected_margin_saved_eur": round(saved, 0),
            "cost_eur": round(cost, 0), "net_eur": round(saved - cost, 0)}


order = np.argsort(-p_final_te)
top20 = np.zeros(len(y_te), bool); top20[order[:int(0.20 * len(y_te))]] = True
grid = {t: float((p_final_te >= t) * 1 @ ((p_final_te * UPLIFT * value_te) - OFFER_COST))
        for t in np.round(np.arange(0.05, 0.96, 0.01), 2)}
best_t = max(grid, key=grid.get)

results["campaigns"] = [
    campaign(np.ones(len(y_te), bool), "contact everyone"),
    campaign(p_final_te >= 0.5, "threshold 0.5"),
    campaign(top20, "top 20% by probability"),
    campaign(p_final_te >= best_t, f"best global threshold ({best_t})"),
    campaign(ev > 0, "expected value > 0"),
]

# ranking comparison at a fixed budget
K = 200
by_ev = np.argsort(-ev)[:K]
by_p = np.argsort(-p_final_te)[:K]
results["top_200_comparison"] = {
    "by_expected_value": {
        "expected_margin_saved_eur": round(float((p_final_te[by_ev] * UPLIFT * value_te[by_ev]).sum()), 0),
        "actual_leavers_in_list": int(y_te[by_ev].sum())},
    "by_probability": {
        "expected_margin_saved_eur": round(float((p_final_te[by_p] * UPLIFT * value_te[by_p]).sum()), 0),
        "actual_leavers_in_list": int(y_te[by_p].sum())},
}


# ---- break-even rule and sensitivity to the assumptions --------------------
# Contact is worth it when p * UPLIFT * value > OFFER_COST, i.e.
#   p > OFFER_COST / (UPLIFT * value)
results["break_even_probability_by_products"] = {
    f"{n} product(s)": round(float(OFFER_COST / (UPLIFT * ANNUAL_MARGIN_PER_PRODUCT * n)), 3)
    for n in (1, 2, 3, 4)}

sens = []
for margin in (120.0, 250.0, 400.0):
    for uplift in (0.15, 0.25, 0.40):
        v = margin * te["Num Of Products"].to_numpy()
        e = p_final_te * uplift * v - OFFER_COST
        m = e > 0
        sens.append({"annual_margin_per_product_eur": margin, "uplift": uplift,
                     "customers_worth_contacting": int(m.sum()),
                     "net_eur": round(float(e[m].sum()), 0)})
results["sensitivity"] = sens

out = te[["CustomerId", "Geography", "Age", "Tenure", "Balance",
          "Num Of Products", "Is Active Member", "p"]].copy()
out["annual_value_eur"] = value_te
out["expected_value_of_contact_eur"] = np.round(ev, 2)
out = out.sort_values("expected_value_of_contact_eur", ascending=False)
out.to_csv("outputs/retention_priority_list.csv", index=False)

with open("outputs/results.json", "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps({k: results[k] for k in
                  ["models", "calibration_decision", "worst_calibrated_segment",
                   "campaigns", "top_200_comparison"]}, indent=2))
