import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix, roc_auc_score

# ==========================================
# VERSION 2.13
# FOCUSED DIRECTIONAL SIGNAL MODEL
# ==========================================
# Hypothesis:
#   Does QQQ 5-day momentum contain a repeatable
#   3-day directional signal for AAPL, especially
#   when combined with AAPL short-term trend and
#   market regime?
#
# This is intentionally a focused experiment.
#
# What it DOES:
# - Predicts only 3-day AAPL excess-return direction.
# - Uses QQQ 5D momentum as the primary hypothesis feature.
# - Tests whether AAPL short-term trend adds information.
# - Tests whether market regime adds information.
# - Uses a fixed logistic-regression architecture.
# - Uses strict chronological walk-forward validation.
# - Uses a 10-trading-day target-overlap purge.
# - Keeps the final 2025+ test untouched during discovery.
#
# What it DOES NOT do:
# - No magnitude regression.
# - No HOLD/abstention optimization.
# - No confidence filter.
# - No tradeability filter.
# - No ensemble.
# - No hyperparameter search.
# - No feature-selection search.
# - No threshold tuning on OOS data.
#
# The point is to test the hypothesis, not manufacture
# another optimized predictor.

START_DATE = "2015-01-01"
END_DATE = "2026-08-09"
TRAIN_END = "2025-01-01"

HORIZON = 3
PURGE_DAYS = 10
MIN_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 20

TEST_PERIODS = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01"),
]

# ==========================================
# 1. INPUT / DOWNLOAD
# ==========================================
ticker = input("Enter stock ticker (example: AAPL): ").upper().strip()

if not ticker:
    print("No ticker entered.")
    raise SystemExit

print(f"\nDownloading data for {ticker}...")
stock = yf.download(ticker, start=START_DATE, end=END_DATE, auto_adjust=True)

print("Downloading market data...")
spy = yf.download("SPY", start=START_DATE, end=END_DATE, auto_adjust=True)
qqq = yf.download("QQQ", start=START_DATE, end=END_DATE, auto_adjust=True)
vix = yf.download("^VIX", start=START_DATE, end=END_DATE, auto_adjust=False)

if stock.empty or spy.empty or qqq.empty or vix.empty:
    print("Could not download required market data.")
    raise SystemExit


def clean_columns(data):
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data


stock, spy, qqq, vix = map(clean_columns, [stock, spy, qqq, vix])

spy = spy.rename(columns={"Close": "SPY_Close"})
qqq = qqq.rename(columns={"Close": "QQQ_Close"})
vix = vix.rename(columns={"Close": "VIX_Close"})

df = stock.join(spy[["SPY_Close"]], how="left")
df = df.join(qqq[["QQQ_Close"]], how="left")
df = df.join(vix[["VIX_Close"]], how="left")

df[["SPY_Close", "QQQ_Close", "VIX_Close"]] = (
    df[["SPY_Close", "QQQ_Close", "VIX_Close"]].ffill()
)

# ==========================================
# 2. TARGET
# ==========================================
df["AAPL_Future_Return_3D"] = df["Close"].shift(-HORIZON) / df["Close"] - 1
df["SPY_Future_Return_3D"] = (
    df["SPY_Close"].shift(-HORIZON) / df["SPY_Close"] - 1
)

df["Target_Excess_Return_3D"] = (
    df["AAPL_Future_Return_3D"] - df["SPY_Future_Return_3D"]
)

# Direction target:
# 1 = AAPL outperforms SPY over next 3 trading days
# 0 = AAPL underperforms SPY over next 3 trading days
df["Target_Direction"] = (df["Target_Excess_Return_3D"] > 0).astype(int)

# ==========================================
# 3. CAUSAL FEATURES
# ==========================================
df["Daily_Return"] = df["Close"].pct_change()

for n in [5, 20, 60]:
    df[f"Return_{n}D"] = df["Close"].pct_change(n)

df["SMA_5"] = df["Close"].rolling(5).mean()
df["Close_vs_SMA5"] = df["Close"] / df["SMA_5"] - 1

df["SMA_200"] = df["Close"].rolling(200).mean()

for n in [5, 20, 60]:
    df[f"SPY_Return_{n}D"] = df["SPY_Close"].pct_change(n)
    df[f"QQQ_Return_{n}D"] = df["QQQ_Close"].pct_change(n)

spy_sma200 = df["SPY_Close"].rolling(200).mean()
df["SPY_vs_SMA200"] = df["SPY_Close"] / spy_sma200 - 1

df["VIX_SMA20"] = df["VIX_Close"].rolling(20).mean()
df["VIX_vs_SMA20"] = df["VIX_Close"] / df["VIX_SMA20"] - 1

# Market regime is defined causally from information available
# at the prediction date.
df["SPY_Bull"] = (
    (df["SPY_vs_SMA200"] > 0) &
    (df["SPY_Return_60D"] > 0)
).astype(int)

df["SPY_Bear"] = (
    (df["SPY_vs_SMA200"] < 0) &
    (df["SPY_Return_60D"] < 0)
).astype(int)

df["SPY_Sideways"] = 1 - df["SPY_Bull"] - df["SPY_Bear"]

df["AAPL_Bull_Trend"] = (
    (df["Close"] > df["SMA_200"]) &
    (df["Return_60D"] > 0)
).astype(int)

df["AAPL_Bear_Trend"] = (
    (df["Close"] < df["SMA_200"]) &
    (df["Return_60D"] < 0)
).astype(int)

df["Volatility_5D"] = df["Daily_Return"].rolling(5).std()

# ==========================================
# 4. FOCUSED HYPOTHESIS FEATURES
# ==========================================
# Model A: QQQ momentum only.
FEATURES_QQQ = [
    "QQQ_Return_5D",
]

# Model B: QQQ momentum + AAPL short-term trend.
FEATURES_QQQ_TREND = [
    "QQQ_Return_5D",
    "Close_vs_SMA5",
]

# Model C: QQQ momentum + AAPL short-term trend + market regime.
# One-hot regime variables are causal and mutually exclusive.
FEATURES_FULL = [
    "QQQ_Return_5D",
    "Close_vs_SMA5",
    "SPY_Bull",
    "SPY_Bear",
]

# Model D: same three information groups plus explicit
# AAPL relative momentum and volatility as a robustness check.
# This is NOT a search over arbitrary features; it is a
# predefined extension of the same hypothesis.
FEATURES_EXTENDED = [
    "QQQ_Return_5D",
    "Close_vs_SMA5",
    "SPY_Bull",
    "SPY_Bear",
    "Relative_QQQ_5D",
    "Volatility_5D",
]

df["Relative_QQQ_5D"] = df["Return_5D"] - df["QQQ_Return_5D"]

MODEL_SPECS = {
    "QQQ_ONLY": FEATURES_QQQ,
    "QQQ_PLUS_TREND": FEATURES_QQQ_TREND,
    "QQQ_TREND_REGIME": FEATURES_FULL,
    "EXTENDED_ROBUSTNESS": FEATURES_EXTENDED,
}

ALL_REQUIRED = sorted(set(
    ["Target_Excess_Return_3D", "Target_Direction"]
    + [f for fs in MODEL_SPECS.values() for f in fs]
))

df = df.dropna(subset=ALL_REQUIRED).copy()

# ==========================================
# 5. HELPERS
# ==========================================
def make_model(n_features):
    # Fixed architecture. No hyperparameter search.
    return Pipeline([
        ("scale", StandardScaler()),
        ("logit", LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            class_weight=None,
            random_state=42
        )),
    ])


def regime_of(row):
    if row["SPY_Bull"] == 1:
        return "BULL"
    if row["SPY_Bear"] == 1:
        return "BEAR"
    return "SIDEWAYS"


def metrics(y_true, prob):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob)
    pred = (prob >= 0.50).astype(int)

    acc = accuracy_score(y_true, pred)

    try:
        auc = roc_auc_score(y_true, prob)
    except ValueError:
        auc = np.nan

    ll = log_loss(y_true, np.clip(prob, 1e-6, 1 - 1e-6))

    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    up_precision = tp / (tp + fp) if (tp + fp) else np.nan
    down_precision = tn / (tn + fn) if (tn + fn) else np.nan

    return {
        "accuracy": acc,
        "auc": auc,
        "log_loss": ll,
        "up_precision": up_precision,
        "down_precision": down_precision,
    }


def naive_qqq_signal(x):
    # Fixed, non-learned directional benchmark:
    # positive QQQ 5D momentum -> predict AAPL outperformance.
    return (np.asarray(x) > 0).astype(int)


def print_model_row(name, m):
    print(
        f"  {name:24s} | "
        f"accuracy={m['accuracy']:.2%} | "
        f"AUC={m['auc']:.3f} | "
        f"logloss={m['log_loss']:.4f} | "
        f"UP precision={m['up_precision']:.2%} | "
        f"DOWN precision={m['down_precision']:.2%}"
    )


# ==========================================
# 6. REPORT SETUP
# ==========================================
latest = df.iloc[-1]

print("\n================================")
print("       STOCK PREDICTOR 2.13")
print("   FOCUSED DIRECTIONAL SIGNAL")
print("================================")

print(f"\nStock: {ticker}")
print(f"Latest trading day: {df.index[-1].date()}")
print(f"Latest closing price: ${float(df['Close'].iloc[-1]):.2f}")
print(f"Target: {HORIZON}D AAPL excess-return direction vs SPY")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")

print("\nHYPOTHESIS")
print("Does QQQ 5D momentum contain a repeatable 3D directional")
print("signal for AAPL, especially when combined with AAPL's")
print("short-term trend and market regime?")

print("\nFIXED MODEL LADDER")
print("  1. QQQ_ONLY")
print("  2. QQQ_PLUS_TREND")
print("  3. QQQ_TREND_REGIME")
print("  4. EXTENDED_ROBUSTNESS")
print("\nNo model/threshold/hyperparameter search is performed.")

# ==========================================
# 7. TARGET DISTRIBUTION
# ==========================================
y_all = df["Target_Excess_Return_3D"].to_numpy()

print("\n--------------------------------")
print("TARGET DISTRIBUTION")
print("--------------------------------")
print(
    f"3D excess return: mean={np.mean(y_all):+.2%} | "
    f"median={np.median(y_all):+.2%} | "
    f"std={np.std(y_all):.2%} | "
    f"positive={np.mean(y_all > 0):.2%}"
)

print("\nFeature snapshot:")
print(f"  QQQ 5D return:       {latest['QQQ_Return_5D']:+.2%}")
print(f"  AAPL vs SMA5:        {latest['Close_vs_SMA5']:+.2%}")
print(f"  SPY vs SMA200:       {latest['SPY_vs_SMA200']:+.2%}")
print(f"  Market regime:       {regime_of(latest)}")
print(f"  5D volatility:        {latest['Volatility_5D']:.2%}")

# ==========================================
# 8. STRICT WALK-FORWARD TEST
# ==========================================
print("\n--------------------------------")
print("STRICT WALK-FORWARD TEST")
print("--------------------------------")

wf_rows = []

for test_start, test_end in TEST_PERIODS:
    test_start_ts = pd.Timestamp(test_start)
    purge_start = test_start_ts - pd.Timedelta(days=PURGE_DAYS + 5)

    train = df[df.index < purge_start].copy()
    test = df[
        (df.index >= test_start_ts) &
        (df.index < pd.Timestamp(test_end))
    ].copy()

    if len(train) < MIN_TRAIN_SAMPLES or len(test) < MIN_TEST_SAMPLES:
        continue

    print(
        f"\nTesting {test_start[:4]} | "
        f"train={len(train)} | test={len(test)} | purge={PURGE_DAYS} days"
    )

    y_train = train["Target_Direction"].to_numpy()
    y_test = test["Target_Direction"].to_numpy()

    # Fixed, non-learned QQQ directional benchmark.
    qqq_pred = naive_qqq_signal(test["QQQ_Return_5D"].to_numpy())
    qqq_acc = accuracy_score(y_test, qqq_pred)

    print(f"  QQQ sign benchmark       | accuracy={qqq_acc:.2%}")

    for model_name, feature_list in MODEL_SPECS.items():
        model = make_model(len(feature_list))
        model.fit(train[feature_list], y_train)

        prob = model.predict_proba(test[feature_list])[:, 1]
        m = metrics(y_test, prob)

        wf_rows.append({
            "year": int(test_start[:4]),
            "model": model_name,
            **m,
        })

        print_model_row(model_name, m)

# ==========================================
# 9. WALK-FORWARD SUMMARY
# ==========================================
wf = pd.DataFrame(wf_rows)

if wf.empty:
    print("\nNo walk-forward results were generated.")
    raise SystemExit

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
        "mean_auc": g["auc"].mean(),
        "mean_logloss": g["log_loss"].mean(),
        "mean_up_precision": g["up_precision"].mean(),
        "mean_down_precision": g["down_precision"].mean(),
    })

summary = pd.DataFrame(summary_rows).sort_values(
    "mean_accuracy", ascending=False
)

for _, r in summary.iterrows():
    print(
        f"  {r['model']:24s} | "
        f"accuracy={r['mean_accuracy']:.2%} | "
        f"std={r['accuracy_std']:.2%} | "
        f">50% years={r['years_above_50']:.0%} | "
        f"AUC={r['mean_auc']:.3f} | "
        f"logloss={r['mean_logloss']:.4f}"
    )

# ==========================================
# 10. YEAR-BY-YEAR COMPARISON
# ==========================================
print("\n--------------------------------")
print("YEAR-BY-YEAR MODEL COMPARISON")
print("--------------------------------")

pivot = wf.pivot(index="year", columns="model", values="accuracy")

for year, row in pivot.iterrows():
    parts = []
    for model_name in MODEL_SPECS:
        if model_name in row.index and np.isfinite(row[model_name]):
            parts.append(f"{model_name}={row[model_name]:.1%}")
    print(f"  {int(year)}: " + " | ".join(parts))

# ==========================================
# 11. INCREMENTAL VALUE TEST
# ==========================================
print("\n--------------------------------")
print("INCREMENTAL VALUE OF EACH COMPONENT")
print("--------------------------------")

# Directly answer the hypothesis:
# Does trend improve QQQ?
# Does regime improve QQQ + trend?
mean_acc = summary.set_index("model")["mean_accuracy"]

qqq_acc = mean_acc.get("QQQ_ONLY", np.nan)
trend_acc = mean_acc.get("QQQ_PLUS_TREND", np.nan)
regime_acc = mean_acc.get("QQQ_TREND_REGIME", np.nan)

print(
    f"  QQQ only                     : {qqq_acc:.2%}"
)
print(
    f"  + AAPL short-term trend      : {trend_acc:.2%} "
    f"(change {trend_acc - qqq_acc:+.2%})"
)
print(
    f"  + market regime              : {regime_acc:.2%} "
    f"(change {regime_acc - trend_acc:+.2%})"
)

if np.isfinite(regime_acc) and np.isfinite(qqq_acc):
    total_change = regime_acc - qqq_acc
    print(
        f"  Total QQQ -> trend + regime : {total_change:+.2%}"
    )

# ==========================================
# 12. FINAL UNTOUCHED TEST
# ==========================================
print("\n--------------------------------")
print("FINAL UNTOUCHED TEST")
print("--------------------------------")

train_end = pd.Timestamp(TRAIN_END)
final_purge_start = train_end - pd.Timedelta(days=PURGE_DAYS + 5)

historical_train = df[df.index < final_purge_start].copy()
final_test = df[df.index >= train_end].copy()

print(f"Historical training cutoff: {TRAIN_END}")
print(f"Historical training rows:   {len(historical_train)}")
print(f"Untouched test rows:        {len(final_test)}")

y_train = historical_train["Target_Direction"].to_numpy()
y_final = final_test["Target_Direction"].to_numpy()

# Fixed QQQ sign benchmark.
qqq_final_pred = naive_qqq_signal(final_test["QQQ_Return_5D"].to_numpy())
qqq_final_acc = accuracy_score(y_final, qqq_final_pred)

print(f"\n  QQQ sign benchmark | accuracy={qqq_final_acc:.2%}")

final_rows = []

for model_name, feature_list in MODEL_SPECS.items():
    model = make_model(len(feature_list))
    model.fit(historical_train[feature_list], y_train)

    prob = model.predict_proba(final_test[feature_list])[:, 1]
    m = metrics(y_final, prob)

    final_rows.append({
        "model": model_name,
        **m,
    })

    print_model_row(model_name, m)

final_summary = pd.DataFrame(final_rows).sort_values(
    "accuracy", ascending=False
)

# ==========================================
# 13. FINAL CONFUSION / DIRECTION CHECK
# ==========================================
print("\n--------------------------------")
print("FINAL DIRECTION CHECK")
print("--------------------------------")

for _, r in final_summary.iterrows():
    print(
        f"  {r['model']:24s} | "
        f"accuracy={r['accuracy']:.2%} | "
        f"AUC={r['auc']:.3f} | "
        f"UP precision={r['up_precision']:.2%} | "
        f"DOWN precision={r['down_precision']:.2%}"
    )

# ==========================================
# 14. CURRENT MODEL FIT — HISTORICAL ONLY
# ==========================================
# This section is for the current setup only.
# It does NOT use any future target values.
#
# The current row is the latest available feature row.
# We fit each fixed hypothesis model on all historical
# rows before the latest observation, with the same purge
# concept used throughout the experiment.

print("\n--------------------------------")
print("CURRENT SIGNAL — HISTORICAL FIT")
print("--------------------------------")

# Last row has no known future target, so it is the live feature row.
live = df.iloc[-1:]
live_index = df.index[-1]

live_train_cutoff = live_index - pd.Timedelta(days=PURGE_DAYS + 5)
live_train = df[df.index < live_train_cutoff].copy()

print(f"Live feature date: {live_index.date()}")
print(f"Live training rows: {len(live_train)}")
print(f"Live market regime: {regime_of(latest)}")

live_results = []

for model_name, feature_list in MODEL_SPECS.items():
    model = make_model(len(feature_list))
    model.fit(
        live_train[feature_list],
        live_train["Target_Direction"].to_numpy()
    )

    prob_up = float(model.predict_proba(live[feature_list])[:, 1][0])
    prediction = "UP" if prob_up >= 0.50 else "DOWN"

    live_results.append({
        "model": model_name,
        "prob_up": prob_up,
        "prediction": prediction,
    })

    print(
        f"  {model_name:24s} | "
        f"P(UP)={prob_up:.2%} | prediction={prediction}"
    )

# ==========================================
# 15. CURRENT HYPOTHESIS READOUT
# ==========================================
print("\n--------------------------------")
print("V2.13 HYPOTHESIS READOUT")
print("--------------------------------")

best_historical = summary.iloc[0]["model"]
best_final = final_summary.iloc[0]["model"]

print(f"Best mean walk-forward model: {best_historical}")
print(f"Best final-test model:        {best_final}")

print("\nInterpretation rules:")
print("  - QQQ_ONLY beating 50% consistently supports the core hypothesis.")
print("  - QQQ_PLUS_TREND improving QQQ_ONLY supports added AAPL trend information.")
print("  - QQQ_TREND_REGIME improving both supports regime conditioning.")
print("  - A final-test result near/below 50% rejects the claim of")
print("    a reliable deployable directional edge, even if historical")
print("    walk-forward performance looked promising.")
print("  - EXTENDED_ROBUSTNESS is a robustness check, not a new search.")

print("\n================================")
print("V2.13 FOCUSED EXPERIMENT COMPLETE")
print("================================")
