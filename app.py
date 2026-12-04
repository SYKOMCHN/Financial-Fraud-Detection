import pandas as pd
import numpy as np
import streamlit as st

from generate import generate_transactions
from fraud import (RULE_LABELS, DEFAULT_WEIGHTS, DEFAULT_PARAMS,
                         compute_rule_flags, score, metrics, threshold_sweep)

st.set_page_config(page_title="Fraud Detection (Rule-Based)", layout="wide")
st.title("Rule-Based Financial Fraud Detection")
st.caption("Risk(t) = weighted share of rules that fire. Flag when Risk ≥ τ.")

REQUIRED = ["transaction_id", "account_id", "timestamp", "type", "amount", "oldbalance", "newbalance"]


@st.cache_data
def load_generated(n_accounts, days, fraud_rate, seed):
    return generate_transactions(n_accounts, days, fraud_rate, seed)


@st.cache_data
def run_rules(df, params):
    return compute_rule_flags(df, params)


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("1. Data")
    source = st.radio("Source", ["Generate synthetic data", "Upload CSV"])
    if source == "Generate synthetic data":
        n_acc = st.slider("Accounts", 50, 1000, 300, 50)
        days = st.slider("Days", 14, 120, 60)
        frate = st.slider("Fraud rate", 0.005, 0.10, 0.02, 0.005, format="%.3f")
        seed = st.number_input("Random seed", value=42, step=1)
        data = load_generated(n_acc, days, frate, int(seed))
    else:
        up = st.file_uploader("CSV with columns: " + ", ".join(REQUIRED) + " (+ optional is_fraud)", type="csv")
        if up is None:
            st.info("Upload a file or switch to synthetic data.")
            st.stop()
        data = pd.read_csv(up)
        missing = [c for c in REQUIRED if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
            st.stop()
        data["timestamp"] = pd.to_datetime(data["timestamp"])

    st.header("2. Rule parameters")
    params = dict(DEFAULT_PARAMS)
    params["amount_limit"] = st.number_input("Fixed amount limit", value=5000.0, step=500.0)
    c1, c2 = st.columns(2)
    params["vel_count"] = c1.number_input("Velocity: max txns", 2, 50, 5)
    params["vel_window_min"] = c2.number_input("Window (min)", 1, 240, 10)
    params["z_cutoff"] = st.slider("Z-score cut-off", 1.5, 6.0, 3.0, 0.1)
    params["iqr_k"] = st.slider("IQR fence multiplier", 0.5, 4.0, 1.5, 0.1)
    c3, c4 = st.columns(2)
    params["night_start"] = c3.number_input("Night starts (h)", 0, 23, 0)
    params["night_end"] = c4.number_input("Night ends (h)", 1, 24, 5)

    st.header("3. Weights")
    weights = {k: st.slider(RULE_LABELS[k], 0.0, 5.0, DEFAULT_WEIGHTS[k], 0.5) for k in RULE_LABELS}

    st.header("4. Threshold τ")
    tau = st.slider("Flag if risk ≥", 0.05, 1.0, 0.20, 0.01)

# ---------------- scoring ----------------
with st.spinner("Applying rules..."):
    flagged_df = run_rules(data, params)
res = score(flagged_df, weights, tau)
has_labels = "is_fraud" in res.columns

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Flagged transactions", "Threshold tuning", "Account drill-down", "Raw data"])

# ---------------- overview ----------------
with tab1:
    a, b, c = st.columns(3)
    a.metric("Transactions", f"{len(res):,}")
    b.metric("Flagged", f"{int(res.flagged.sum()):,}", f"{res.flagged.mean():.2%} of all")
    c.metric("Accounts", f"{res.account_id.nunique():,}")

    if has_labels:
        m = metrics(res.is_fraud, res.flagged)
        a, b, c, d = st.columns(4)
        a.metric("Precision", f"{m['precision']:.1%}")
        b.metric("Recall", f"{m['recall']:.1%}")
        c.metric("F1-score", f"{m['f1']:.1%}")
        d.metric("False positive rate", f"{m['fpr']:.2%}")

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            st.dataframe(pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                         index=["Actually normal", "Actually fraud"],
                         columns=["Predicted normal", "Predicted fraud"]))
            st.caption("Accuracy would look great even if we flagged nothing, since fraud is rare. "
                       "Judge by precision / recall / F1.")
        with right:
            st.subheader("Risk score distribution")
            bins = np.linspace(0, 1, 21)
            hist = pd.DataFrame({
                "normal": np.histogram(res.loc[res.is_fraud == 0, "risk"], bins)[0],
                "fraud": np.histogram(res.loc[res.is_fraud == 1, "risk"], bins)[0]},
                index=np.round(bins[:-1], 2))
            st.bar_chart(hist)

        if "fraud_pattern" in res.columns:
            st.subheader("Detection rate by fraud pattern")
            fr = res[res.is_fraud == 1].groupby("fraud_pattern").agg(
                count=("flagged", "size"), caught=("flagged", "sum"), recall=("flagged", "mean"))
            st.dataframe(fr.style.format({"recall": "{:.1%}"}))
            st.bar_chart(fr["recall"])
    else:
        st.info("No `is_fraud` column, so precision/recall can't be computed. Showing flags only.")

    st.subheader("How often each rule fires")
    fire = pd.DataFrame({"fires": [int(res[k].sum()) for k in RULE_LABELS]}, index=list(RULE_LABELS))
    st.bar_chart(fire)

# ---------------- flagged table ----------------
with tab2:
    cols = ["transaction_id", "account_id", "timestamp", "type", "amount", "risk", "reasons"]
    if has_labels:
        cols += ["is_fraud", "fraud_pattern"] if "fraud_pattern" in res.columns else ["is_fraud"]
    fl = res[res.flagged == 1].sort_values("risk", ascending=False)[cols]
    st.write(f"{len(fl):,} flagged transactions. Each row shows *why* it was flagged.")
    st.dataframe(fl.style.format({"risk": "{:.2f}", "amount": "{:,.2f}"}), use_container_width=True)
    st.download_button("Download flagged CSV", fl.to_csv(index=False), "flagged.csv", "text/csv")

# ---------------- threshold tuning ----------------
with tab3:
    if has_labels:
        sweep = threshold_sweep(res.is_fraud, res.risk, np.arange(0.05, 1.0, 0.05))
        st.line_chart(sweep[["precision", "recall", "f1"]])
        best = sweep["f1"].idxmax()
        st.write(f"Best F1 on this data at τ = **{best:.2f}** (F1 = {sweep.loc[best, 'f1']:.1%}). "
                 "Tune on one dataset, then confirm on a different seed to avoid overfitting.")
        st.dataframe(sweep.style.format("{:.3f}"))
    else:
        st.info("Needs labels (`is_fraud`).")

# ---------------- account drill-down ----------------
with tab4:
    default = res[res.flagged == 1].account_id.value_counts().index[:1].tolist()
    accounts = sorted(res.account_id.unique())
    acc = st.selectbox("Account", accounts, index=accounts.index(default[0]) if default else 0)
    sub = res[res.account_id == acc].copy()
    sub["status"] = np.where(sub.flagged == 1, "flagged", "ok")
    st.scatter_chart(sub, x="timestamp", y="amount", color="status")
    st.dataframe(sub[["timestamp", "type", "amount", "oldbalance", "newbalance", "risk", "reasons"]
                     + (["is_fraud"] if has_labels else [])], use_container_width=True)

# ---------------- raw data ----------------
with tab5:
    st.dataframe(data.head(1000), use_container_width=True)
    st.download_button("Download full dataset", data.to_csv(index=False), "transactions.csv", "text/csv")
