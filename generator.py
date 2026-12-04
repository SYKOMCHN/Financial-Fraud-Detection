"""Synthetic transaction generator with injected fraud patterns.
 
Normal behaviour: each account gets its own spending level, active hours,
transaction rate and paycheck, so the "account's own history" rules have
something real to compare against.
 
Injected fraud (labelled in `is_fraud` / `fraud_pattern`):
  card_testing      burst of tiny purchases within minutes
  large_amount      amount 10-30x the account's normal spend
  account_takeover  night-time transfer draining most of the balance
  odd_hour          moderate amount at 1-4 AM
  balance_tamper    balance after the transaction doesn't match the amount
"""
import numpy as np
import pandas as pd
 
DEBIT_TYPES = ["PAYMENT", "TRANSFER", "CASH_OUT", "DEBIT"]
FRAUD_PATTERNS = ["card_testing", "large_amount", "account_takeover", "odd_hour", "balance_tamper"]
PATTERN_PROBS = [0.15, 0.25, 0.20, 0.20, 0.20]  # card testing makes many rows per event
 
 
def generate_transactions(n_accounts=300, days=60, fraud_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    prof, rows = {}, []
 
    # ---------- normal behaviour ----------
    for a in range(n_accounts):
        acc = f"ACC{a:04d}"
        mu = rng.uniform(3.0, 5.0)            # log-mean of amount (~$20-$150)
        sigma = rng.uniform(0.3, 0.55)
        peak = rng.integers(10, 20)           # favourite hour of day
        rate = rng.uniform(0.5, 3.0)          # transactions per day
        spend14 = np.exp(mu) * rate * 14
        prof[acc] = dict(mu=mu, sigma=sigma, start_bal=spend14 * 2.0)
 
        n = rng.poisson(rate * days)
        day = rng.integers(0, days, n)
        hour = np.clip(rng.normal(peak, 3.5, n), 6, 23.5)
        night = rng.random(n) < 0.02          # a few harmless night owls
        hour[night] = rng.uniform(0, 5, night.sum())
        ts = start + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h")
        amt = np.round(rng.lognormal(mu, sigma, n), 2)
        typ = rng.choice(DEBIT_TYPES, n, p=[0.65, 0.12, 0.13, 0.10])
        for t, a_, ty in zip(ts, amt, typ):
            rows.append((acc, t, ty, max(a_, 0.5), 0, "normal"))
        for d in range(0, days, 14):          # paycheck
            rows.append((acc, start + pd.Timedelta(days=d, hours=9), "CASH_IN",
                         round(spend14 * 1.3, 2), 0, "normal"))
 
    # ---------- inject fraud ----------
    target = int(len(rows) * fraud_rate / (1 - fraud_rate))
    accs = list(prof)
    n_fraud = 0
    while n_fraud < target:
        acc = accs[rng.integers(len(accs))]
        P = prof[acc]
        scale = np.exp(P["mu"])
        pat = rng.choice(FRAUD_PATTERNS, p=PATTERN_PROBS)
        day = rng.integers(2, days)
        if pat == "card_testing":
            k = rng.integers(5, 11)
            t0 = start + pd.Timedelta(days=int(day), hours=float(rng.uniform(6, 23)))
            offs = np.cumsum(rng.exponential(40, k))
            for o in offs:
                rows.append((acc, t0 + pd.Timedelta(seconds=float(o)), "PAYMENT",
                             round(rng.uniform(0.5, 3.0), 2), 1, pat))
            n_fraud += k
            continue
        if pat == "large_amount":
            amt, hr = scale * rng.uniform(10, 30), rng.uniform(8, 22)
            ty = rng.choice(["TRANSFER", "CASH_OUT"])
        elif pat == "account_takeover":
            amt, hr, ty = np.nan, rng.uniform(1, 4), "TRANSFER"   # set from balance later
        elif pat == "odd_hour":
            amt, hr = scale * rng.uniform(2, 5), rng.uniform(1, 4)
            ty = rng.choice(["TRANSFER", "CASH_OUT", "PAYMENT"])
        else:  # balance_tamper
            amt, hr = scale * rng.uniform(1.5, 4), rng.uniform(8, 22)
            ty = rng.choice(["TRANSFER", "CASH_OUT"])
        rows.append((acc, start + pd.Timedelta(days=int(day), hours=float(hr)), ty,
                     None if np.isnan(amt) else round(amt, 2), 1, pat))
        n_fraud += 1
 
    # ---------- balances (sequential per account) ----------
    df = pd.DataFrame(rows, columns=["account_id", "timestamp", "type", "amount",
                                     "is_fraud", "fraud_pattern"])
    df = df.sort_values(["account_id", "timestamp"]).reset_index(drop=True)
    acc_arr, typ_arr, pat_arr = df.account_id.to_numpy(), df.type.to_numpy(), df.fraud_pattern.to_numpy()
    amt = df.amount.to_numpy(dtype=float).copy()
    old, new = np.zeros(len(df)), np.zeros(len(df))
    prev, bal = None, 0.0
    for i in range(len(df)):
        if acc_arr[i] != prev:
            prev, bal = acc_arr[i], prof[acc_arr[i]]["start_bal"]
        old[i] = bal
        credit = typ_arr[i] == "CASH_IN"
        if pat_arr[i] == "account_takeover":
            amt[i] = round(bal * rng.uniform(0.7, 0.95), 2)
        elif not credit and amt[i] > bal:
            amt[i] = round(bal * (rng.uniform(0.05, 0.4) if pat_arr[i] == "normal" else 0.95), 2)
        amt[i] = max(amt[i], 0.5)
        bal = round(bal + (amt[i] if credit else -amt[i]), 2)
        new[i] = bal
        if pat_arr[i] == "balance_tamper":    # reported balance doesn't add up
            new[i] = round(old[i] - amt[i] * rng.uniform(0, 0.5), 2)
    df["amount"], df["oldbalance"], df["newbalance"] = amt, np.round(old, 2), new
 
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"T{i:06d}" for i in range(len(df))])
    return df[["transaction_id", "account_id", "timestamp", "type", "amount",
               "oldbalance", "newbalance", "is_fraud", "fraud_pattern"]]
 
 
if __name__ == "__main__":
    d = generate_transactions()
    d.to_csv("transactions.csv", index=False)
    print(len(d), "rows,", int(d.is_fraud.sum()), "fraud")
 
