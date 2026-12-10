# Financial Fraud Detection
### Group 3
**Members: Krystal Davison, Oscar Huang, TJ Laryea, Annika Morgan, Anna Prack**

A small, rule-based fraud detection prototype on simulated card and bank transactions. It generates synthetic transactions with injected fraud, scores each one with a set of weighted rules, and shows the results in an interactive Streamlit dashboard. There you can tune the rule weights and the flagging threshold and see precision, recall and F1 change live.

There is no machine learning here. The point is to show how simple, explainable rules behave on imbalanced data, and why accuracy is a misleading metric when only about 1 to 2% of transactions are fraud.

## Setup

Requires Python 3.9 or newer.

```bash
# create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # macOS / Linux
venv\Scripts\activate             # Windows

# install dependencies
pip install -r requirements.txt
```

## How to run


```bash
python -m streamlit run app.py
```

This opens the program in your browser (usually at http://localhost:8501)


### Command-line evaluation

```bash
python fraud.py
```

This generates a dataset, scores it with the default weights, and prints a JSON report with per-rule metrics, a threshold sweep from 0.10 to 0.70, the best threshold by F1, and the accuracy of a model that never flags anything. It also writes the data to `synthetic_transactions.csv`.

### Generate a richer dataset

```bash
python generator.py
```

This writes `transactions.csv` with the same layout as `transactions_sample.csv` (see below). You can change the size and fraud rate by calling `generate_transactions(n_accounts=300, days=60, fraud_rate=0.02, seed=42)` from Python.


## How it works

1. **Generate data.** Synthetic accounts make normal purchases, and a share of them get injected fraud patterns such as card testing bursts, account takeover and amounts just under a fixed limit.
2. **Apply rules.** Each transaction is checked against these rules, and each rule returns 0 or 1:

   | Rule | Fires when |
   |---|---|
   | Fixed limit | amount is over $5,000 |
   | Near limit | amount is between $4,500 and $5,000 (dashboard only) |
   | Velocity | 5 or more transactions on the account within 1 hour |
   | Z-score | amount is more than 3 standard deviations above the account's mean |
   | IQR outlier | amount is above Q3 + 1.5 × IQR for the account |
   | Balance mismatch | `oldbal - amount` differs from `newbal` by more than $1 |
   | Odd hour | transaction happens before 06:00 |

3. **Score.** Risk = weighted sum of fired rules ÷ sum of weights, which gives a value from 0 to 1.
4. **Flag.** A transaction is flagged when risk ≥ tau (the threshold).
5. **Evaluate.** Flags are compared with the known labels to get the confusion matrix, precision, recall, F1 and false positive rate.

## Files

| File | What it does |
|---|---|
| `app.py` | Streamlit dashboard. Uses `fraud.py` to generate and score data in memory, and adds the "near limit" rule. |
| `fraud.py` | Core prototype: a compact data generator (300 accounts, 30 days, about 1% fraud), the rule functions (`add_rules`), and the metrics (`metrics`). Can be run on its own for a JSON report. |
| `generator.py` | A more realistic standalone generator. Each account gets its own spending level, active hours, transaction rate, paychecks and running balances. Writes `transactions.csv`. |
| `transactions_sample.csv` | A pre-generated sample from `generator.py`. |
| `requirements.txt` | Python dependencies. |

Note that the dashboard does not read either CSV. It always generates fresh data through `fraud.py`, and `generator.py` and the sample CSV are a separate, richer dataset for analysis outside the app.
