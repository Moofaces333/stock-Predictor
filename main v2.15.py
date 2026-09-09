import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score
from scipy.stats import t

# ==========================================
# VERSION 2.15
# STATE-DEPENDENT QQQ MOMENTUM SIGNAL
# ==========================================
# Hypothesis:
# Does QQQ 5D momentum contain a repeatable 3D directional
# signal for AAPL when treated as a state-dependent effect,
# especially when conditioned on AAPL short-term trend?
#
# V2.13 used fixed logistic regression and did not reproduce
# the V2.12 conditional QQQ signal. V2.15 tests the state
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
# 5. V2.15 REPORT SETUP
# ==========================================
latest = df.iloc[-1]
print("\n================================")
print("       STOCK PREDICTOR 2.15")
print(" CONDITIONAL QQQ EFFECT TEST")
print("================================")
print(f"\nStock: {ticker}")
print(f"Latest trading day: {df.index[-1].date()}")
print(f"Latest closing price: ${float(df['Close'].iloc[-1]):.2f}")
print(f"Target: {HORIZON}D AAPL excess-return direction vs SPY")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("\nHYPOTHESIS")
print("Does the V2.14 STRONG_POS QQQ effect depend on AAPL's")
print("short-term trend, and does that relationship persist out-of-sample?")
print("\nPRIMARY CONDITION")
print("  STRONG_POS + AAPL_BELOW_SMA5")
print("\nCONTROL CONDITIONS")
print("  STRONG_POS + AAPL_ABOVE_SMA5")
print("  All other QQQ-state × AAPL-trend combinations")
print("\nDESIGN RULES")
print("  - Fixed QQQ states from V2.14; no boundary search")
print("  - No threshold, hyperparameter, confidence, or tradeability tuning")
print("  - Each year is evaluated independently out-of-sample")
print("  - Conditional-effect statistics are descriptive tests, not tuned signals")
print("  - Final 2025+ period remains untouched until the final section")

# ==========================================
# 6. TARGET / CURRENT SNAPSHOT
# ==========================================
y_all = df["Target_Excess_Return_3D"].dropna().to_numpy()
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
# 7. STATISTICAL HELPERS
# ==========================================
def mean_ci(values, confidence=0.95):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return np.nan, np.nan, np.nan
    mean = float(np.mean(values))
    se = float(np.std(values, ddof=1) / np.sqrt(n))
    crit = float(t.ppf((1 + confidence) / 2, n - 1))
    return mean, mean - crit * se, mean + crit * se


def proportion_ci(p, n, confidence=0.95):
    if n == 0:
        return np.nan, np.nan
    # Wilson interval; more stable than a normal approximation for small cells.
    z = 1.959963984540054
    denom = 1 + z**2 / n
    center = (p + z**2 / (2*n)) / denom
    half = z * np.sqrt((p*(1-p)/n) + z**2/(4*n*n)) / denom
    return center - half, center + half


def conditional_stats(frame):
    y = frame["Target_Excess_Return_3D"].dropna().to_numpy()
    n = len(y)
    if n == 0:
        return {"n": 0, "mean": np.nan, "mean_lo": np.nan, "mean_hi": np.nan,
                "up": np.nan, "up_lo": np.nan, "up_hi": np.nan}
    mean, lo, hi = mean_ci(y)
    up = float(np.mean(y > 0))
    up_lo, up_hi = proportion_ci(up, n)
    return {"n": n, "mean": mean, "mean_lo": lo, "mean_hi": hi,
            "up": up, "up_lo": up_lo, "up_hi": up_hi}


def print_conditional_row(label, frame):
    s = conditional_stats(frame)
    if s["n"] == 0:
        print(f"  {label:38s} | n=  0")
        return s
    print(
        f"  {label:38s} | n={s['n']:3d} | "
        f"mean={s['mean']:+.2%} [{s['mean_lo']:+.2%},{s['mean_hi']:+.2%}] | "
        f"UP={s['up']:.2%} [{s['up_lo']:.2%},{s['up_hi']:.2%}]"
    )
    return s

# ==========================================
# 8. PRE-2025 CONDITIONAL EFFECT MAP
# ==========================================
pre_final = df[df.index < pd.Timestamp(TRAIN_END)].copy()
print("\n--------------------------------")
print("PRE-2025 CONDITIONAL EFFECT MAP")
print("--------------------------------")
print("95% CI shown for mean excess return and UP rate.")
print("This is descriptive historical evidence only; no cell is selected here.")

for state in QQQ_LABELS:
    for trend in ["AAPL_ABOVE_SMA5", "AAPL_BELOW_SMA5"]:
        mask = (pre_final["QQQ_State"] == state) & (pre_final["AAPL_Trend_State"] == trend)
        print_conditional_row(f"{state:12s} + {trend}", pre_final.loc[mask])

# Explicitly isolate the V2.14 discovery.
primary_pre = pre_final[
    (pre_final["QQQ_State"] == "STRONG_POS") &
    (pre_final["AAPL_Trend_State"] == "AAPL_BELOW_SMA5")
]
control_pre = pre_final[
    (pre_final["QQQ_State"] == "STRONG_POS") &
    (pre_final["AAPL_Trend_State"] == "AAPL_ABOVE_SMA5")
]
print("\nPRIMARY VS STRONG_POS CONTROL")
primary_stats = print_conditional_row("PRIMARY: STRONG_POS + BELOW", primary_pre)
control_stats = print_conditional_row("CONTROL: STRONG_POS + ABOVE", control_pre)
if primary_stats["n"] and control_stats["n"]:
    print(f"  Mean-effect difference (primary-control): {primary_stats['mean'] - control_stats['mean']:+.2%}")
    print(f"  UP-rate difference (primary-control):      {primary_stats['up'] - control_stats['up']:+.2%}")

# ==========================================
# 9. STRICT WALK-FORWARD CONDITIONAL VALIDATION
# ==========================================
print("\n--------------------------------")
print("WALK-FORWARD CONDITIONAL VALIDATION")
print("--------------------------------")
print("Each year's condition is evaluated only on that year's unseen targets.")
print("No model selection is performed from these yearly results.")

wf_conditional = []
for test_start, test_end in TEST_PERIODS:
    start = pd.Timestamp(test_start)
    purge_start = start - pd.Timedelta(days=PURGE_DAYS + 5)
    train = df[df.index < purge_start].copy()
    test = df[(df.index >= start) & (df.index < pd.Timestamp(test_end))].copy()
    if len(train) < MIN_TRAIN_SAMPLES or len(test) < MIN_TEST_SAMPLES:
        continue

    print(f"\n{test_start[:4]} | train={len(train)} | test={len(test)} | purge={PURGE_DAYS} days")
    for state in QQQ_LABELS:
        for trend in ["AAPL_ABOVE_SMA5", "AAPL_BELOW_SMA5"]:
            mask = (test["QQQ_State"] == state) & (test["AAPL_Trend_State"] == trend)
            sub = test.loc[mask]
            stats = conditional_stats(sub)
            wf_conditional.append({
                "year": int(test_start[:4]),
                "state": state,
                "trend": trend,
                **stats,
            })
            if stats["n"] > 0:
                marker = "  <-- PRIMARY" if state == "STRONG_POS" and trend == "AAPL_BELOW_SMA5" else ""
                print_conditional_row(f"{state:12s} + {trend}{marker}", sub)

wf_cond = pd.DataFrame(wf_conditional)

# ==========================================
# 10. PRIMARY CONDITION YEAR-BY-YEAR TEST
# ==========================================
print("\n--------------------------------")
print("PRIMARY CONDITION — YEAR-BY-YEAR")
print("--------------------------------")
print("Condition: STRONG_POS + AAPL_BELOW_SMA5")
print("Question: did the pre-2025 +1.04% effect persist in every historical year?")

primary_wf = wf_cond[
    (wf_cond["state"] == "STRONG_POS") &
    (wf_cond["trend"] == "AAPL_BELOW_SMA5")
].copy()
for _, r in primary_wf.iterrows():
    if r["n"] == 0:
        print(f"  {int(r['year'])}: n=0")
    else:
        print(
            f"  {int(r['year'])}: n={int(r['n']):3d} | "
            f"mean={r['mean']:+.2%} [{r['mean_lo']:+.2%},{r['mean_hi']:+.2%}] | "
            f"UP={r['up']:.2%} [{r['up_lo']:.2%},{r['up_hi']:.2%}]"
        )

valid_primary = primary_wf[primary_wf["n"] > 0]
if not valid_primary.empty:
    print(f"\n  Years with positive mean: {np.mean(valid_primary['mean'] > 0):.0%}")
    print(f"  Years with UP rate >50%:  {np.mean(valid_primary['up'] > 0.50):.0%}")
    print(f"  Total observations:       {int(valid_primary['n'].sum())}")

# ==========================================
# 11. ALL CONDITIONS AS CONTROLS
# ==========================================
print("\n--------------------------------")
print("ALL QQQ STATE × AAPL TREND CONTROLS")
print("--------------------------------")
print("Aggregated across 2021-2024 walk-forward test years.")
print("These are pooled diagnostics, not a tuning step.")

control_rows = []
for (state, trend), g in wf_cond.groupby(["state", "trend"]):
    # Pool the underlying yearly observations indirectly through year-level means
    # is not enough for a true CI, so use the corresponding pre-2025 raw observations
    # for the descriptive control ranking only. The year-level table above remains primary.
    mask = (pre_final["QQQ_State"] == state) & (pre_final["AAPL_Trend_State"] == trend)
    s = conditional_stats(pre_final.loc[mask])
    control_rows.append({"state": state, "trend": trend, **s})
control_df = pd.DataFrame(control_rows).sort_values("mean", ascending=False)
for _, r in control_df.iterrows():
    print(
        f"  {r['state']:12s} + {r['trend']:18s} | n={int(r['n']):4d} | "
        f"mean={r['mean']:+.2%} | UP={r['up']:.2%}"
    )

# ==========================================
# 12. FINAL UNTOUCHED TEST
# ==========================================
print("\n--------------------------------")
print("FINAL UNTOUCHED TEST — 2025+")
print("--------------------------------")
train_end = pd.Timestamp(TRAIN_END)
final_purge_start = train_end - pd.Timedelta(days=PURGE_DAYS + 5)
historical_train = df[df.index < final_purge_start].copy()
final_test = df[df.index >= train_end].copy()
print(f"Historical training cutoff: {TRAIN_END}")
print(f"Historical training rows:   {len(historical_train)}")
print(f"Untouched test rows:        {len(final_test)}")

# The V2.14 lookup model is retained only as a benchmark.
y_final = final_test["Target_Direction"].to_numpy()
qqq_final_pred = qqq_sign(final_test)
print(f"\nQQQ sign benchmark accuracy: {accuracy_score(y_final, qqq_final_pred):.2%}")

# Final conditional-effect test: these are fixed conditions, not fitted to 2025+.
print("\nFINAL CONDITIONAL EFFECTS")
for state in QQQ_LABELS:
    for trend in ["AAPL_ABOVE_SMA5", "AAPL_BELOW_SMA5"]:
        mask = (final_test["QQQ_State"] == state) & (final_test["AAPL_Trend_State"] == trend)
        print_conditional_row(f"{state:12s} + {trend}", final_test.loc[mask])

final_primary = final_test[
    (final_test["QQQ_State"] == "STRONG_POS") &
    (final_test["AAPL_Trend_State"] == "AAPL_BELOW_SMA5")
]
final_control = final_test[
    (final_test["QQQ_State"] == "STRONG_POS") &
    (final_test["AAPL_Trend_State"] == "AAPL_ABOVE_SMA5")
]
print("\nFINAL PRIMARY VS CONTROL")
final_primary_stats = print_conditional_row("PRIMARY: STRONG_POS + BELOW", final_primary)
final_control_stats = print_conditional_row("CONTROL: STRONG_POS + ABOVE", final_control)
if final_primary_stats["n"] and final_control_stats["n"]:
    print(f"  Mean-effect difference (primary-control): {final_primary_stats['mean'] - final_control_stats['mean']:+.2%}")
    print(f"  UP-rate difference (primary-control):      {final_primary_stats['up'] - final_control_stats['up']:+.2%}")

# ==========================================
# 13. CURRENT LIVE CONDITION
# ==========================================
print("\n--------------------------------")
print("CURRENT LIVE CONDITION — HISTORICAL FIT ONLY")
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

live_mask_primary = (
    (live_train["QQQ_State"] == latest["QQQ_State"]) &
    (live_train["AAPL_Trend_State"] == latest["AAPL_Trend_State"])
)
live_cell = live_train.loc[live_mask_primary]
live_stats = conditional_stats(live_cell)
print_conditional_row("Historical live QQQ-state × trend cell", live_cell)
if latest["QQQ_State"] == "STRONG_POS" and latest["AAPL_Trend_State"] == "AAPL_BELOW_SMA5":
    print("  Current setup IS the V2.14 primary condition.")

# ==========================================
# 14. V2.15 READOUT
# ==========================================
print("\n--------------------------------")
print("V2.15 CONDITIONAL-EFFECT READOUT")
print("--------------------------------")
print("Primary condition: STRONG_POS + AAPL_BELOW_SMA5")

if not valid_primary.empty:
    positive_years = int(np.sum(valid_primary["mean"] > 0))
    up_years = int(np.sum(valid_primary["up"] > 0.50))
    print(f"Historical years with positive mean effect: {positive_years}/{len(valid_primary)}")
    print(f"Historical years with UP rate >50%:          {up_years}/{len(valid_primary)}")

if final_primary_stats["n"]:
    print(f"Final 2025+ primary mean:                     {final_primary_stats['mean']:+.2%}")
    print(f"Final 2025+ primary UP rate:                  {final_primary_stats['up']:.2%}")
else:
    print("Final 2025+ primary condition:               NO OBSERVATIONS")

print("\nInterpretation rules:")
print("  - The primary condition should show a positive effect repeatedly, not only pooled pre-2025.")
print("  - Year-by-year persistence matters more than the largest pooled mean.")
print("  - The STRONG_POS + ABOVE condition is the key within-state control.")
print("  - A positive 2025+ result strengthens the hypothesis; a negative result weakens it.")
print("  - Wide CIs or very small yearly samples mean the evidence is inconclusive, not predictive.")
print("  - No final-test result is used to change the state boundaries or model rules.")
print("  - This version is an evidence test, not a new trading filter or confidence layer.")

print("\n================================")
print("V2.15 CONDITIONAL EFFECT TEST COMPLETE")
print("================================")
