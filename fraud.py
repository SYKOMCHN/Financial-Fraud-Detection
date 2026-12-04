"""Rule engine: each rule returns 0/1, risk = weighted share of rules that fire."""
import numpy as np
import pandas as pd

RULE_LABELS = {
    "high_amount": "Amount above fixed limit",
    "velocity": "Too many transactions in short window",
    "zscore": "Amount z-score outlier vs. account history",
    "iqr_outlier": "Amount outside account's quartile fences",
    "balance_mismatch": "Balance change doesn't match amount",
    "unusual_hour": "Transaction at unusual hour",
}
DEFAULT_WEIGHTS = {"high_amount": 1.0, "velocity": 2.0, "zscore": 1.5,
                   "iqr_outlier": 1.0, "balance_mismatch": 2.5, "unusual_hour": 1.0}
DEFAULT_PARAMS = dict(amount_limit=5000.0, vel_window_min=10, vel_count=5,
                      z_cutoff=3.0, iqr_k=1.5, night_start=0, night_end=5,
                      history_window=50, min_history=10, balance_tol=0.01)


def compute_rule_flags(df, params=None):
    """Run every rule once. Account-history stats use only PRIOR transactions
    (shift(1)) so a transaction is never compared against itself."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)
    credit = df["type"].eq("CASH_IN")
    # spending is skewed -> work in log space; incoming money (paychecks) is not
    # "spending", so it is excluded from the history and from the amount rules
    logamt = np.log1p(df["amount"]).where(~credit)
    g = logamt.groupby(df["account_id"])
    w, m = int(p["history_window"]), int(p["min_history"])
    hist = lambda s: s.shift(1).rolling(w, min_periods=m)
    mean = g.transform(lambda s: hist(s).mean())
    std = g.transform(lambda s: hist(s).std())
    q1 = g.transform(lambda s: hist(s).quantile(0.25))
    q3 = g.transform(lambda s: hist(s).quantile(0.75))
    z = (logamt - mean) / std.replace(0, np.nan)
    iqr = q3 - q1

    vel = (df.set_index("timestamp").groupby("account_id")["amount"]
             .rolling(f"{int(p['vel_window_min'])}min").count().to_numpy())
    expected = np.where(credit, df["oldbalance"] + df["amount"], df["oldbalance"] - df["amount"])
    hour = df["timestamp"].dt.hour

    flags = pd.DataFrame({
        "high_amount": (df["amount"] > p["amount_limit"]) & ~credit,
        "velocity": vel >= p["vel_count"],
        "zscore": z.abs() > p["z_cutoff"],
        "iqr_outlier": (logamt < q1 - p["iqr_k"] * iqr) | (logamt > q3 + p["iqr_k"] * iqr),
        "balance_mismatch": (df["newbalance"] - expected).abs() > p["balance_tol"],
        "unusual_hour": (hour >= p["night_start"]) & (hour < p["night_end"]),
    }).astype(int)
    return pd.concat([df, flags], axis=1)


def score(flagged_df, weights, tau):
    """Risk(t) = sum(w_i * r_i(t)) / sum(w_i); flag if Risk >= tau."""
    names = list(RULE_LABELS)
    wv = np.array([weights.get(n, 0.0) for n in names], dtype=float)
    out = flagged_df.copy()
    out["risk"] = (out[names].to_numpy() @ wv) / wv.sum() if wv.sum() > 0 else 0.0
    out["flagged"] = (out["risk"] >= tau).astype(int)
    lab = np.array(names)
    out["reasons"] = [", ".join(lab[r]) for r in out[names].to_numpy().astype(bool)]
    return out


def metrics(y, pred):
    y, pred = np.asarray(y).astype(bool), np.asarray(pred).astype(bool)
    tp, fp = int((y & pred).sum()), int((~y & pred).sum())
    fn, tn = int((y & ~pred).sum()), int((~y & ~pred).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec, f1=f1, fpr=fpr)


def threshold_sweep(y, risk, taus):
    rows = []
    for t in taus:
        m = metrics(y, np.asarray(risk) >= t)
        rows.append({"tau": round(float(t), 2), "precision": m["precision"],
                     "recall": m["recall"], "f1": m["f1"], "fpr": m["fpr"]})
    return pd.DataFrame(rows).set_index("tau")
