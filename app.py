"""Fraud Risk Score board (Streamlit). Run:  python -m streamlit run app.py"""
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
import fraud
from fraud import generate, add_rules, metrics, LIMIT

RULES = {"r_limit": "Fixed limit > $5,000", "r_near": "Near limit $4.5-5k", "r_velocity": "Velocity >=5 in 1h",
         "r_z": "Z-score > 3", "r_iqr": "IQR outlier", "r_balance": "Balance mismatch", "r_hour": "Hour < 06:00"}
TUNED = {"r_limit": 0, "r_near": 3, "r_velocity": 5, "r_z": 1, "r_iqr": 0, "r_balance": 4, "r_hour": 2}
WHY = {"r_limit": "over limit", "r_near": "just under limit", "r_velocity": "many txns in 1 hour",
       "r_z": "unusual amount for account", "r_iqr": "IQR outlier", "r_balance": "balance mismatch",
       "r_hour": "odd hour"}

st.set_page_config(page_title="Fraud Risk Score", layout="wide")

@st.cache_data
def load(seed):                                   
    fraud.rng = np.random.default_rng(seed)
    df = add_rules(generate())
    df["r_near"] = ((df.amount >= 0.9 * LIMIT) & (df.amount <= LIMIT)).astype(int)
    return df


ss = st.session_state
ss.setdefault("tau", 0.15); ss.setdefault("seed", 42)
for r in RULES: ss.setdefault("w_" + r, TUNED[r])
def set_tuned():
    ss.tau = 0.15
    for r in RULES: ss["w_" + r] = TUNED[r]
def set_equal():
    ss.tau = 0.15
    for r in RULES: ss["w_" + r] = 1
def new_data(): ss.seed += 1

with st.sidebar:
    st.title("Fraud Risk Score")
    st.caption("Weighted rules -> risk 0-1 -> flag if risk >= tau")
    st.slider("Threshold tau", 0.05, 0.80, step=0.01, key="tau")
    for r, label in RULES.items():
        st.slider(label, 0, 5, key="w_" + r)
    st.button("Tuned weights", on_click=set_tuned)
    st.button("Equal weights", on_click=set_equal)
    st.button("New data", on_click=new_data)
    st.caption("Simulated data (about 1% fraud: card testing, takeover, just-under-limit).")

df = load(ss.seed)
w = {r: ss["w_" + r] for r in RULES}
df["risk"] = sum(w[r] * df[r] for r in RULES) / (sum(w.values()) or 1)
df["flag"] = (df.risk >= ss.tau).astype(int)
m = metrics(df.fraud.values, df.flag.values)


k = st.columns(7)
k[0].metric("Transactions", f"{len(df):,}"); k[1].metric("Flagged", int(df.flag.sum()))
k[2].metric("Precision", f"{m['precision']:.2f}"); k[3].metric("Recall", f"{m['recall']:.2f}")
k[4].metric("F1", f"{m['f1']:.2f}"); k[5].metric("False pos. rate", f"{m['fpr']*100:.2f}%")
k[6].metric("Accuracy", f"{m['acc']*100:.2f}%")

a, b = st.columns(2)
with a:
    st.subheader("Risk score distribution")
    BIN = 0.02  # bin width
    start = ss.tau - np.ceil(ss.tau / BIN) * BIN - 1e-9  # shift bin width so always between bars
    st.plotly_chart(px.histogram(df, x="risk", log_y=True,
        color=df.fraud.map({0: "Legitimate", 1: "Fraud"}),
        color_discrete_map={"Legitimate": "#94a3b8", "Fraud": "#c2410c"})
        .update_traces(xbins=dict(start=start, end=1 + BIN, size=BIN))
        .add_vline(x=ss.tau, line_dash="dot", line_color="#0035A8",
                   annotation_text=f"tau = {ss.tau:.2f}", annotation_position="top"), width="stretch")
with b:
    st.subheader("Rule hits (all transactions)")
    hits = pd.Series({RULES[r]: int(df[r].sum()) for r in RULES})
    st.plotly_chart(px.bar(hits, orientation="h", color_discrete_sequence=["#0f766e"]).update_layout(showlegend=False), width="stretch")

c, d = st.columns(2)
with c:
    st.subheader("Confusion matrix")
    st.table(pd.DataFrame([[f"TP {m['tp']}", f"FN {m['fn']}"], [f"FP {m['fp']}", f"TN {m['tn']}"]],
             index=["Fraud", "Legit"], columns=["Flagged", "Not flagged"]))
with d:
    st.subheader("Why this matters")
    st.info("Accuracy is misleading: flagging nothing is about 99% accurate. Watch precision, recall and F1. "
            "Try setting the fixed limit weight high and see how easily it is evaded.")

st.subheader("Top flagged transactions")
fl = df[df.flag == 1].sort_values("risk", ascending=False).head(15).copy()
if len(fl):
    fl["Fired rules"] = fl.apply(lambda x: ", ".join(WHY[r] for r in RULES if x[r]), axis=1)
    fl["ID"] = fl.index + 1000
    fl["Truth"] = fl.fraud.map({1: "fraud", 0: "legit"})
    st.dataframe(fl[["ID", "acct", "amount", "risk", "Fired rules", "Truth"]]
                 .rename(columns={"acct": "Acct", "amount": "Amount", "risk": "Risk"})
                 .style.format({"Amount": "${:,.2f}", "Risk": "{:.2f}"}), width="stretch", hide_index=True)
else:
    st.write("Nothing flagged at this threshold.")
