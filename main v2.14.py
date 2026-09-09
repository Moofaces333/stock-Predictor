import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# ==========================================
# VERSION 2.14
# STATE-DEPENDENT QQQ MOMENTUM SIGNAL
# ==========================================
# Hypothesis:
# Does QQQ 5D momentum contain a repeatable 3D directional
# signal for AAPL when treated as a state-dependent effect,
# especially when conditioned on AAPL short-term trend?
#
# V2.13 used fixed logistic regression and did not reproduce
# the V2.12 conditional QQQ signal. V2.14 tests the state
# hypothesis directly with a simple historical-only lookup.
#
# Fixed QQQ states:
#   STRONG_NEG : QQQ 5D < -2.0%
#   MOD_NEG    : -2.0% <= QQQ 5D < -0.5%
#   NEUTRAL    : -0.5% <= QQQ 5D < +0.5%
#   MOD_POS    : +0.5% <= QQQ 5D < +2.0%
#   STRONG_POS : QQQ 5D >= +2.0%
#
# Fixed model ladder:
#   1. QQQ_STATE
#   2. QQQ_STATE_TREND
#   3. QQQ_STATE_TREND_REGIME
#
# For each walk-forward training set, each state/cell gets
# a direction from its historical mean 3D excess return.
# Cells with fewer than 30 observations use the historical
# global direction. No test targets are used.
#
# No hyperparameter search, state-bound search, OOS tuning,
# confidence filter, tradeability filter, ensemble, or HOLD
# optimization is used.

START_DATE = "2015-01-01"
END_DATE = "2026-08-09"
TRAIN_END = "2025-01-01"
HORIZON = 3
PURGE_DAYS = 10
MIN_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 20
MIN_CELL_SAMPLES = 30

TEST_PERIODS = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01"),
]

QQQ_BINS = [-np.inf, -0.02, -0.005, 0.005, 0.02, np.inf]
QQQ_LABELS = ["STRONG_NEG", "MOD_NEG", "NEUTRAL", "MOD_POS", "STRONG_POS"]
MODEL_SPECS = {
    "QQQ_STATE": ["QQQ_State"],
    "QQQ_STATE_TREND": ["QQQ_State", "AAPL_Trend_State"],
    "QQQ_STATE_TREND_REGIME": ["QQQ_State", "AAPL_Trend_State", "Regime_State"],
}

# ==========================================
# 1. DOWNLOAD
# ==========================================
ticker = input("Enter stock ticker (example: AAPL): ").upper().strip()
if not ticker:
    raise SystemExit("No ticker entered.")

print(f"\nDownloading data for {ticker}...")
stock = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True)
print("Downloading market data...")
spy = yf.download("SPY", start=START_DATE, end=END_DATE, auto_adjust=True)
qqq = yf.download("QQQ", start=START_DATE, end=END_DATE, auto_adjust=True)

if stock.empty or spy.empty or qqq.empty:
    raise SystemExit("Could not download required market data.")


def clean_columns(data):
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


stock, spy, qqq = map(clean_columns, [stock, spy, qqq])
spy = spy.rename(columns={"Close": "SPY_Close"})
qqq = qqq.rename(columns={"Close": "QQQ_Close"})

df = stock.join(spy[["SPY_Close"]], how="left")
df = df.join(qqq[["QQQ_Close"]], how="left")
df[["SPY_Close", "QQQ_Close"]] = df[["SPY_Close", "QQQ_Close"]].ffill()

# ==========================================
# 2. TARGET
# ==========================================
df["AAPL_Future_Return_3D"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
df["SPY_Future_Return_3D"] = df["SPY_Close"].shift(-HORIZON) / df["SPY_Close"] - 1
df["Target_Excess_Return_3D"] = df["AAPL_Future_Return_3D"] - df["SPY_Future_Return_3D"]
df["Target_Direction"] = (df["Target_Excess_Return_3D"] > 0).astype(int)

# ==========================================
# 3. CAUSAL FEATURES / STATES
# ==========================================
df["Daily_Return"] = df["Close"].pct_change()
df["Return_5D"] = df["Close"].pct_change(5)
df["Return_60D"] = df["Close"].pct_change(60)
df["SPY_Return_5D"] = df["SPY_Close"].pct_change(5)
df["SPY_Return_60D"] = df["SPY_Close"].pct_change(60)
df["QQQ_Return_5D"] = df["QQQ_Close"].pct_change(5)

df["SMA_5"] = df["Close"].rolling(5).mean()
df["Close_vs_SMA5"] = df["Close"] / df["SMA_5"] - 1
spy_sma200 = df["SPY_Close"].rolling(200).mean()
df["SPY_vs_SMA200"] = df["SPY_Close"] / spy_sma200 - 1

df["SPY_Bull"] = ((df["SPY_vs_SMA200"] > 0) & (df["SPY_Return_60D"] > 0)).astype(int)
df["SPY_Bear"] = ((df["SPY_vs_SMA200"] < 0) & (df["SPY_Return_60D"] < 0)).astype(int)
df["SPY_Sideways"] = 1 - df["SPY_Bull"] - df["SPY_Bear"]

df["QQQ_State"] = pd.cut(
    df["QQQ_Return_5D"],
    bins=QQQ_BINS,
    labels=QQQ_LABELS,
    right=False,
    include_lowest=True,
).astype(object)

df["AAPL_Trend_State"] = np.where(
    df["Close_vs_SMA5"] >= 0,
    "AAPL_ABOVE_SMA5",
    "AAPL_BELOW_SMA5",
)

def regime_of(row):
    if row["SPY_Bull"] == 1:
        return "BULL"
    if row["SPY_Bear"] == 1:
        return "BEAR"
    return "SIDEWAYS"


df["Regime_State"] = df.apply(regime_of, axis=1)

required = [
    "Target_Excess_Return_3D", "Target_Direction", "QQQ_Return_5D",
    "Close_vs_SMA5", "SPY_vs_SMA200", "SPY_Return_60D",
    "QQQ_State", "AAPL_Trend_State", "Regime_State",
]
df = df.dropna(subset=required).copy()
df["QQQ_State"] = df["QQQ_State"].astype(str)

# ==========================================
# 4. HISTORICAL-ONLY STATE LOOKUP
# ==========================================
def make_state_table(train, state_columns):
    global_mean = train["Target_Excess_Return_3D"].mean()
    fallback_direction = int(global_mean > 0)
    grouped = (
        train.groupby(state_columns, observed=True)["Target_Excess_Return_3D"]
        .agg(["mean", "count"])
        .reset_index()
    )
    table = {}
    for _, row in grouped.iterrows():
        key = tuple(row[c] for c in state_columns)
        if int(row["count"]) >= MIN_CELL_SAMPLES:
            direction = int(row["mean"] > 0)
        else:
            direction = fallback_direction
        table[key] = {
            "mean": float(row["mean"]),
            "count": int(row["count"]),
            "direction": direction,
        }
    return table, fallback_direction


def lookup_predict(train, test, state_columns):
    table, fallback_direction = make_state_table(train, state_columns)
    preds, means, counts = [], [], []
    for _, row in test.iterrows():
        key = tuple(row[c] for c in state_columns)
        info = table.get(key)
        if info is None:
            preds.append(fallback_direction)
            means.append(np.nan)
            counts.append(0)
        else:
            preds.append(info["direction"])
            means.append(info["mean"])
            counts.append(info["count"])
    return np.asarray(preds, dtype=int), np.asarray(means), np.asarray(counts), table


def active_metrics(y_true, pred, active_mask):
    active_mask = np.asarray(active_mask, dtype=bool)
    coverage = active_mask.mean()
    if active_mask.sum() == 0:
        return np.nan, coverage
    return accuracy_score(np.asarray(y_true)[active_mask], np.asarray(pred)[active_mask]), coverage


def qqq_sign(test):
    return (test["QQQ_Return_5D"].to_numpy() > 0).astype(int)

# ==========================================
# 5. REPORT SETUP
# ==========================================
latest = df.iloc[-1]
print("\n================================")
print("       STOCK PREDICTOR 2.14")
print("   STATE-DEPENDENT QQQ SIGNAL")
print("================================")
print(f"\nStock: {ticker}")
print(f"Latest trading day: {df.index[-1].date()}")
print(f"Latest closing price: ${float(df['Close'].iloc[-1]):.2f}")
print(f"Target: {HORIZON}D AAPL excess-return direction vs SPY")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("\nHYPOTHESIS")
print("Does QQQ 5D momentum contain a repeatable 3D directional")
print("signal for AAPL when treated as a state-dependent effect?")
print("Does conditioning on AAPL short-term trend improve it?")
print("\nFIXED QQQ MOMENTUM STATES")
print("  STRONG_NEG : QQQ 5D < -2.0%")
print("  MOD_NEG    : -2.0% <= QQQ 5D < -0.5%")
print("  NEUTRAL    : -0.5% <= QQQ 5D < +0.5%")
print("  MOD_POS    : +0.5% <= QQQ 5D < +2.0%")
print("  STRONG_POS : QQQ 5D >= +2.0%")
print("\nFIXED STATE MODELS")
print("  QQQ_STATE")
print("  QQQ_STATE_TREND")
print("  QQQ_STATE_TREND_REGIME")
print("\nNo state-bound, threshold, hyperparameter, or OOS search is performed.")

# ==========================================
# 6. TARGET / CURRENT SNAPSHOT
# ==========================================
y_all = df["Target_Excess_Return_3D"].to_numpy()
print("\n--------------------------------")
print("TARGET DISTRIBUTION")
print("--------------------------------")
print(
    f"3D excess return: mean={np.mean(y_all):+.2%} | "
    f"median={np.median(y_all):+.2%} | "
    f"std={np.std(y_all):.2%} | positive={np.mean(y_all > 0):.2%}"
)
print("\nFeature snapshot:")
print(f"  QQQ 5D return:       {latest['QQQ_Return_5D']:+.2%}")
print(f"  QQQ state:           {latest['QQQ_State']}")
print(f"  AAPL vs SMA5:        {latest['Close_vs_SMA5']:+.2%}")
print(f"  AAPL trend state:    {latest['AAPL_Trend_State']}")
print(f"  SPY vs SMA200:       {latest['SPY_vs_SMA200']:+.2%}")
print(f"  Market regime:       {latest['Regime_State']}")

# ==========================================
# 7. PRE-2025 CONDITIONAL MAP (DESCRIPTIVE)
# ==========================================
pre_final = df[df.index < pd.Timestamp(TRAIN_END)].copy()
print("\n--------------------------------")
print("HISTORICAL STATE MAP — PRE-2025 ONLY")
print("--------------------------------")
for model_name, columns in MODEL_SPECS.items():
    print(f"\n{model_name}")
    table, fallback = make_state_table(pre_final, columns)
    for key, info in sorted(table.items(), key=lambda x: tuple(str(v) for v in x[0])):
        direction = "UP" if info["direction"] else "DOWN"
        print(f"  {key} | n={info['count']:4d} | mean={info['mean']:+.2%} | direction={direction}")
    print(f"  Fallback direction: {'UP' if fallback else 'DOWN'}")

# ==========================================
# 8. STRICT WALK-FORWARD
# ==========================================
print("\n--------------------------------")
print("STRICT WALK-FORWARD TEST")
print("--------------------------------")
wf_rows = []

for test_start, test_end in TEST_PERIODS:
    start = pd.Timestamp(test_start)
    # Same conservative purge convention used in V2.13.
    purge_start = start - pd.Timedelta(days=PURGE_DAYS + 5)
    train = df[df.index < purge_start].copy()
    test = df[(df.index >= start) & (df.index < pd.Timestamp(test_end))].copy()
    if len(train) < MIN_TRAIN_SAMPLES or len(test) < MIN_TEST_SAMPLES:
        continue

    y_test = test["Target_Direction"].to_numpy()
    qqq_pred = qqq_sign(test)
    qqq_acc = accuracy_score(y_test, qqq_pred)
    print(f"\nTesting {test_start[:4]} | train={len(train)} | test={len(test)} | purge={PURGE_DAYS} days")
    print(f"  {'QQQ sign benchmark':34s} | accuracy={qqq_acc:.2%}")

    for model_name, columns in MODEL_SPECS.items():
        pred, means, counts, _ = lookup_predict(train, test, columns)
        acc = accuracy_score(y_test, pred)
        active = test["QQQ_State"].to_numpy() != "NEUTRAL"
        active_acc, coverage = active_metrics(y_test, pred, active)
        wf_rows.append({
            "year": int(test_start[:4]),
            "model": model_name,
            "accuracy": acc,
            "active_accuracy": active_acc,
            "coverage": coverage,
            "qqq_sign_accuracy": qqq_acc,
        })
        print(f"  {model_name:34s} | accuracy={acc:.2%} | active={active_acc:.2%} | coverage={coverage:.2%}")

wf = pd.DataFrame(wf_rows)
if wf.empty:
    raise SystemExit("No walk-forward results were generated.")

# ==========================================
# 9. SUMMARY
# ==========================================
print("\n--------------------------------")
print("WALK-FORWARD SUMMARY")
print("--------------------------------")
summary_rows = []
for model_name, g in wf.groupby("model"):
    summary_rows.append({
        "model": model_name,
        "mean_accuracy": g["accuracy"].mean(),
        "accuracy_std": g["accuracy"].std(ddof=0),
        "years_above_50": np.mean(g["accuracy"] > 0.50),
        "mean_active_accuracy": g["active_accuracy"].mean(),
        "mean_coverage": g["coverage"].mean(),
    })
summary = pd.DataFrame(summary_rows).sort_values("mean_accuracy", ascending=False)
for _, r in summary.iterrows():
    print(
        f"  {r['model']:34s} | accuracy={r['mean_accuracy']:.2%} | "
        f"std={r['accuracy_std']:.2%} | >50% years={r['years_above_50']:.0%} | "
        f"active={r['mean_active_accuracy']:.2%} | coverage={r['mean_coverage']:.2%}"
    )

print("\n--------------------------------")
print("YEAR-BY-YEAR COMPARISON")
print("--------------------------------")
pivot = wf.pivot(index="year", columns="model", values="accuracy")
for year, row in pivot.iterrows():
    qqq_year = wf.loc[wf["year"] == year, "qqq_sign_accuracy"].iloc[0]
    parts = [f"QQQ_SIGN={qqq_year:.1%}"]
    for model_name in MODEL_SPECS:
        if model_name in row.index:
            parts.append(f"{model_name}={row[model_name]:.1%}")
    print(f"  {int(year)}: " + " | ".join(parts))

# ==========================================
# 10. CONDITIONAL QQQ x TREND DIAGNOSTIC
# ==========================================
print("\n--------------------------------")
print("QQQ STATE × AAPL TREND DIAGNOSTIC")
print("--------------------------------")
print("Historical pre-2025 sample only; descriptive, not tuned.")
diag = (
    pre_final.groupby(["QQQ_State", "AAPL_Trend_State"], observed=True)["Target_Excess_Return_3D"]
    .agg(["count", "mean"])
    .reset_index()
)
for _, r in diag.iterrows():
    print(
        f"  {str(r['QQQ_State']):12s} | {str(r['AAPL_Trend_State']):18s} | "
        f"n={int(r['count']):4d} | mean={r['mean']:+.2%} | "
        f"direction={'UP' if r['mean'] > 0 else 'DOWN'}"
    )

# ==========================================
# 11. FINAL UNTOUCHED TEST
# ==========================================
print("\n--------------------------------")
print("FINAL UNTOUCHED TEST")
print("--------------------------------")
train_end = pd.Timestamp(TRAIN_END)
final_purge_start = train_end - pd.Timedelta(days=PURGE_DAYS + 5)
historical_train = df[df.index < final_purge_start].copy()
final_test = df[df.index >= train_end].copy()
y_final = final_test["Target_Direction"].to_numpy()
print(f"Historical training cutoff: {TRAIN_END}")
print(f"Historical training rows:   {len(historical_train)}")
print(f"Untouched test rows:        {len(final_test)}")

qqq_final_pred = qqq_sign(final_test)
qqq_final_acc = accuracy_score(y_final, qqq_final_pred)
print(f"\n  {'QQQ sign benchmark':34s} | accuracy={qqq_final_acc:.2%}")

final_rows = []
for model_name, columns in MODEL_SPECS.items():
    pred, means, counts, _ = lookup_predict(historical_train, final_test, columns)
    acc = accuracy_score(y_final, pred)
    active = final_test["QQQ_State"].to_numpy() != "NEUTRAL"
    active_acc, coverage = active_metrics(y_final, pred, active)
    final_rows.append({"model": model_name, "accuracy": acc, "active_accuracy": active_acc, "coverage": coverage})
    print(f"  {model_name:34s} | accuracy={acc:.2%} | active={active_acc:.2%} | coverage={coverage:.2%}")
final_summary = pd.DataFrame(final_rows).sort_values("accuracy", ascending=False)

# ==========================================
# 12. FINAL TEST BY QQQ STATE
# ==========================================
print("\n--------------------------------")
print("FINAL TEST PERFORMANCE BY QQQ STATE")
print("--------------------------------")
for state in QQQ_LABELS:
    mask = final_test["QQQ_State"].to_numpy() == state
    n = int(mask.sum())
    if n == 0:
        print(f"  {state:12s} | n=0")
        continue
    actual = y_final[mask]
    qqq_acc = accuracy_score(actual, qqq_final_pred[mask])
    print(f"  {state:12s} | n={n:3d} | actual UP={np.mean(actual):.2%} | QQQ sign acc={qqq_acc:.2%}")

# ==========================================
# 13. CURRENT SIGNAL — HISTORICAL ONLY
# ==========================================
print("\n--------------------------------")
print("CURRENT STATE SIGNAL — HISTORICAL FIT")
print("--------------------------------")
live = df.iloc[-1:]
live_index = df.index[-1]
live_cutoff = live_index - pd.Timedelta(days=PURGE_DAYS + 5)
live_train = df[df.index < live_cutoff].copy()
print(f"Live feature date: {live_index.date()}")
print(f"Live training rows: {len(live_train)}")
print(f"Live QQQ 5D return: {latest['QQQ_Return_5D']:+.2%}")
print(f"Live QQQ state: {latest['QQQ_State']}")
print(f"Live AAPL trend: {latest['AAPL_Trend_State']}")
print(f"Live market regime: {latest['Regime_State']}")

for model_name, columns in MODEL_SPECS.items():
    pred, means, counts, _ = lookup_predict(live_train, live, columns)
    direction = "UP" if pred[0] else "DOWN"
    mean_text = f"{means[0]:+.2%}" if np.isfinite(means[0]) else "fallback"
    print(f"  {model_name:34s} | prediction={direction} | historical cell mean={mean_text} | cell n={counts[0]}")

# ==========================================
# 14. READOUT
# ==========================================
print("\n--------------------------------")
print("V2.14 HYPOTHESIS READOUT")
print("--------------------------------")
best_historical = summary.iloc[0]
best_final = final_summary.iloc[0]
qqq_hist = wf["qqq_sign_accuracy"].mean()
print(f"Best mean walk-forward model: {best_historical['model']}")
print(f"Best final-test model:        {best_final['model']}")
print(f"QQQ sign benchmark mean yearly accuracy: {qqq_hist:.2%}")
print(f"Best state-model mean yearly accuracy:   {best_historical['mean_accuracy']:.2%}")
print(f"State-model advantage vs QQQ sign:       {best_historical['mean_accuracy'] - qqq_hist:+.2%}")
print("\nInterpretation rules:")
print("  - QQQ_STATE beating the raw QQQ sign benchmark supports state dependence.")
print("  - QQQ_STATE_TREND improving QQQ_STATE supports added AAPL short-term trend information.")
print("  - Regime improvement that fails the final test should be treated as unstable.")
print("  - A final-test result near/below 50% rejects a reliable deployable edge.")
print("  - Active accuracy is diagnostic only; coverage is not optimized.")
print("  - Final-test results do not alter the fixed state rules.")
print("\n================================")
print("V2.14 STATE-DEPENDENT EXPERIMENT COMPLETE")
print("================================")
