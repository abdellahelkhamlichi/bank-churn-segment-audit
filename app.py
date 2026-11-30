"""Retention targeting under your own assumptions.

Run: streamlit run app.py
"""
import json
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Bank retention targeting", layout="wide")
NAVY, TEAL, GOLD = "#14213d", "#1f8a8a", "#d4a017"

pl = pd.read_csv("outputs/retention_priority_list.csv")
R = json.load(open("outputs/results.json"))

st.title("Who is worth a retention call?")
st.caption("2,000 held-out retail-bank customers. Move the assumptions and the "
           "list moves with them — that is the point of the exercise.")

c1, c2, c3 = st.columns(3)
margin = c1.slider("Annual margin per product (€)", 50, 600, 120, 10)
cost = c2.slider("Cost of one retention offer (€)", 5, 150, 40, 5)
uplift = c3.slider("Share of contacted leavers actually saved", 0.05, 0.60,
                   0.25, 0.05)

value = margin * pl["Num Of Products"]
ev = pl["p"] * uplift * value - cost
d = pl.assign(annual_value_eur=value.round(0),
              expected_value_eur=ev.round(2)).sort_values(
    "expected_value_eur", ascending=False)
worth = d[d["expected_value_eur"] > 0]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Customers worth contacting", f"{len(worth):,}")
m2.metric("Expected net result", f"€{worth['expected_value_eur'].sum():,.0f}")
m3.metric("Campaign cost", f"€{len(worth) * cost:,.0f}")
m4.metric("Share of the base", f"{len(worth) / len(d):.1%}")

st.subheader("Break-even probability by products held")
st.write(pd.DataFrame({
    "products": [1, 2, 3, 4],
    "contact only above": [min(cost / (uplift * margin * n), 1.0) if
                           cost / (uplift * margin * n) <= 1 else None
                           for n in (1, 2, 3, 4)]}).style.format(
    {"contact only above": lambda v: "never worth it" if v is None else f"{v:.2f}"}))

st.subheader("Cumulative expected net result")
cum = d["expected_value_eur"].cumsum()
st.line_chart(pd.DataFrame({"cumulative €": cum.to_numpy()}), height=260)

st.subheader("The call list")
st.dataframe(worth.head(300), use_container_width=True, hide_index=True)
st.download_button("Download the full list (CSV)",
                   worth.to_csv(index=False).encode(),
                   "retention_call_list.csv", "text/csv")

with st.expander("Where this model is least reliable"):
    rows = [{"dimension": dim, **r} for dim, items in R["segment_audit"].items()
            for r in items]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.caption("Gender was excluded from the model's features and kept for the "
               "audit only. The model still under-states churn for women "
               "(0.81) and over-states it for men (1.10): dropping a protected "
               "attribute does not make a model neutral with respect to it.")

with st.expander("Limits worth knowing before you act on this"):
    st.markdown(
        "- One snapshot, no out-of-time test: nothing here shows model decay.\n"
        "- The churn label arrives pre-made; its definition is undocumented.\n"
        "- Uplift is an assumption. Measuring it needs a holdout group in a "
        "live campaign.\n"
        "- Smallest segments (3+ products, n=56) are too thin to conclude from.")
