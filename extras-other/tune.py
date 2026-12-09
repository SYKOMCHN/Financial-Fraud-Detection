import numpy as np, pandas as pd, json
from fraud_rules import *
df = add_rules(generate())
df["r_near"] = ((df.amount >= 0.9*LIMIT) & (df.amount <= LIMIT)).astype(int)
R = ["r_limit","r_velocity","r_z","r_iqr","r_balance","r_hour","r_near"]
train, test = df[df.t < 20*24], df[df.t >= 20*24]
def run(d, w, tau):
    risk = (d[R].values @ w)/w.sum()
    return metrics(d.fraud.values, (risk >= tau).astype(int)), risk
base_w = np.array([1,2,2,1,2,1,2.0])
r0,_ = run(test, base_w, .2)
rng = np.random.default_rng(7)
best=(-1,None,None)
for _ in range(3000):
    w = rng.integers(0,6,len(R)).astype(float)
    if w.sum()==0: continue
    for tau in np.arange(.05,.8,.05):
        m,_ = run(train, w, tau)
        if m["fpr"] <= 0.01 and m["f1"] > best[0]: best=(m["f1"], w.copy(), round(float(tau),2))
f1,w,tau = best
mt,_ = run(test, w, tau); mtr,_=run(train,w,tau)
out = dict(n_train=len(train), n_test=len(test), fraud_train=int(train.fraud.sum()), fraud_test=int(test.fraud.sum()),
  weights=dict(zip(R,w.tolist())), tau=tau, train=mtr, test=mt,
  test_single={r: metrics(test.fraud.values, test[r].values) for r in R},
  untuned_test=r0, always_legit_acc=float(1-test.fraud.mean()))
print(json.dumps(out, indent=1, default=float))
df["risk"] = (df[R].values @ w)/w.sum(); df.to_csv("synthetic_transactions.csv", index=False)
