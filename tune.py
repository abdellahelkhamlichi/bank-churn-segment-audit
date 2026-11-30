"""Fair hyper-parameter search: both models tuned on the training split only."""
import json
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 7
from features import load_features

X, y, num_cols, cat_cols = load_features()
X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.40, stratify=y, random_state=SEED)

pre = ColumnTransformer(
    [("num", StandardScaler(), num_cols),
     ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)]
)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
out = {}

lr = Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=4000, solver="liblinear"))])
s_lr = RandomizedSearchCV(
    lr, {"clf__C": loguniform(1e-3, 1e2), "clf__penalty": ["l1", "l2"]},
    n_iter=20, scoring="average_precision", cv=cv, random_state=SEED, n_jobs=-1)
s_lr.fit(X_tr, y_tr)
out["logreg"] = {"cv_pr_auc": round(float(s_lr.best_score_), 4),
                 "params": {k: (round(v, 5) if isinstance(v, float) else v)
                            for k, v in s_lr.best_params_.items()}}

xgb = Pipeline([("pre", pre), ("clf", XGBClassifier(eval_metric="logloss", random_state=SEED))])
space = {"clf__n_estimators": randint(200, 700), "clf__max_depth": randint(2, 6),
         "clf__learning_rate": loguniform(5e-3, 2e-1), "clf__subsample": uniform(0.6, 0.4),
         "clf__colsample_bytree": uniform(0.6, 0.4), "clf__reg_lambda": loguniform(1e-1, 5e1),
         "clf__min_child_weight": randint(1, 20)}
s_xgb = RandomizedSearchCV(xgb, space, n_iter=40, scoring="average_precision",
                           cv=cv, random_state=SEED, n_jobs=-1)
s_xgb.fit(X_tr, y_tr)
out["xgboost"] = {"cv_pr_auc": round(float(s_xgb.best_score_), 4),
                  "params": {k: (round(v, 5) if isinstance(v, float) else int(v) if isinstance(v, np.integer) else v)
                             for k, v in s_xgb.best_params_.items()}}

print(json.dumps(out, indent=2))
with open("outputs/tuning.json", "w") as f:
    json.dump(out, f, indent=2)
