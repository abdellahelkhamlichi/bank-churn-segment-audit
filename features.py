"""Feature construction. Protected attributes are deliberately excluded from the
model and kept only for the reliability audit."""
import pandas as pd

PROTECTED = ["Gender"]          # audited, never used as a predictor
IDENTIFIERS = ["CustomerId", "Surname"]

def load_raw(path="data/bank_churn.csv"):
    return pd.read_csv(path)

def load_features(path="data/bank_churn.csv"):
    d = load_raw(path)
    y = d["Churn"].astype(int).to_numpy()
    X = d.drop(columns=["Churn"] + IDENTIFIERS + PROTECTED)
    num_cols = ["CreditScore", "Age", "Tenure", "Balance",
                "Num Of Products", "Estimated Salary"]
    cat_cols = ["Geography"]
    # binary flags pass through as numeric 0/1
    num_cols += ["Has Credit Card", "Is Active Member"]
    return X, y, num_cols, cat_cols
