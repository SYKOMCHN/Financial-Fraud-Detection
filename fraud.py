"""Rule-based fraud detection prototype: velocity checks, statistical outliers, weighted risk score."""
import numpy as np, pandas as pd, json
rng = np.random.default_rng(42)
N_ACC, DAYS, LIMIT = 300, 30, 5000

def generate():
    rows = []
    for a in range(N_ACC):
        mu = rng.uniform(3.0, 5.0)       
        n = rng.poisson(60)
        t = np.sort(rng.uniform(0, DAYS*24, n))
        hrs = t % 24
        
        for ti, h in zip(t, hrs):
            if rng.random() < 0.97: ti = int(ti//24)*24 + rng.uniform(7, 23)
            amt = float(np.exp(rng.normal(mu, 0.6)))
            if rng.random() < 0.01: amt = rng.uniform(5200, 9000) 
            rows.append((a, ti, amt, 0, 0))
    # fraud injection
    for a in rng.choice(N_ACC, 45, replace=False):
        kind = rng.choice(["testing", "takeover", "structuring"], p=[.4,.35,.25])
        t0 = rng.uniform(24, DAYS*24-24)
        if kind == "testing":                 # many small purchases in minutes
            for k in range(rng.integers(6, 11)):
                rows.append((a, t0 + k*rng.uniform(.02,.1), rng.uniform(1, 15), 1, 0))
        elif kind == "takeover":              # one very large purchase, odd hour
            h = int(t0//24)*24 + rng.uniform(0, 5)
            rows.append((a, h, rng.uniform(1500, 8000), 1, int(rng.random()<.5)))
        else:                                 # just under fixed limit, repeated
            for k in range(rng.integers(2, 4)):
                rows.append((a, t0 + k*rng.uniform(.2,2), rng.uniform(4500, 4990), 1, 0))
    df = pd.DataFrame(rows, columns=["acct","t","amount","fraud","mismatch_flag"])
    df = df.sort_values(["acct","t"]).reset_index(drop=True)
    df["hour"] = df.t % 24
    old = rng.uniform(2000, 20000, len(df))
    df["oldbal"] = old
    df["newbal"] = old - df.amount
    bad = df.mismatch_flag == 1       
    df.loc[bad, "newbal"] = df.loc[bad, "oldbal"] - df.loc[bad, "amount"]*rng.uniform(0.2, .7, bad.sum())
    return df

def add_rules(df):
    df["r_limit"] = (df.amount > LIMIT).astype(int)
    cnt = np.zeros(len(df), int)
    for _, g in df.groupby("acct"):
        t = g.t.values; idx = g.index.values
        j = 0
        for i in range(len(t)):
            while t[i]-t[j] > 1: j += 1
            cnt[idx[i]] = i-j+1
    df["velocity"] = cnt
    df["r_velocity"] = (cnt >= 5).astype(int)
    g = df.groupby("acct").amount
    mu, sd = g.transform("mean"), g.transform("std")
    df["z"] = (df.amount-mu)/sd
    df["r_z"] = (df.z > 3).astype(int)
    q1, q3 = g.transform(lambda s: s.quantile(.25)), g.transform(lambda s: s.quantile(.75))
    df["r_iqr"] = (df.amount > q3 + 1.5*(q3-q1)).astype(int)
    df["r_balance"] = ((df.oldbal - df.amount - df.newbal).abs() > 1).astype(int)
    df["r_hour"] = (df.hour < 6).astype(int)
    return df

W = {"r_limit":1, "r_velocity":2, "r_z":2, "r_iqr":1, "r_balance":2, "r_hour":1}

def metrics(y, p):
    tp=int(((y==1)&(p==1)).sum()); fp=int(((y==0)&(p==1)).sum())
    fn=int(((y==1)&(p==0)).sum()); tn=int(((y==0)&(p==0)).sum())
    pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn) if tp+fn else 0
    f1 = 2*pr*rc/(pr+rc) if pr+rc else 0
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=pr,recall=rc,f1=f1,fpr=fp/(fp+tn),acc=(tp+tn)/len(y))

if __name__ == "__main__":
    df = add_rules(generate())
    df["risk"] = sum(w*df[r] for r,w in W.items())/sum(W.values())
    y = df.fraud.values
    out = {"n":len(df), "fraud":int(y.sum()), "rate":float(y.mean())}
    out["single"] = {r: metrics(y, df[r].values) for r in W}
    grid = [(round(t,2), metrics(y, (df.risk>=t).astype(int).values)) for t in np.arange(.1,.71,.05)]
    out["grid"] = grid
    best = max(grid, key=lambda x: x[1]["f1"]); out["best"] = best
    out["always_legit_acc"] = float(1-y.mean())
    print(json.dumps(out, indent=1, default=float))
    df.to_csv("synthetic_transactions.csv", index=False)
