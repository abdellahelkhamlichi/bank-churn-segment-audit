"""The tuned model, in one place so plots and pipeline cannot drift apart."""
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 7

def build(num_cols, cat_cols):
    pre = ColumnTransformer(
        [("num", StandardScaler(), num_cols),
         ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols)])
    return Pipeline([("pre", pre),
                     ("clf", XGBClassifier(n_estimators=212, max_depth=4,
                                           learning_rate=0.03403,
                                           subsample=0.9196,
                                           colsample_bytree=0.70318,
                                           reg_lambda=0.19811,
                                           min_child_weight=3,
                                           eval_metric="logloss",
                                           random_state=SEED))])

def fit_model(X, y, num_cols, cat_cols):
    m = build(num_cols, cat_cols)
    m.fit(X, y)
    return m
