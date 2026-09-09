import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import spearmanr

# ==========================================
# VERSION 2.12
# SIGNAL DISCOVERY ENGINE
# ==========================================
# This version deliberately does NOT try to build another complex predictor.
# Its job is to answer a prior question:
#   "Do our historical features contain a stable, out-of-sample signal?"
#
# Design principles:
# - AAPL excess return versus SPY
# - 1D / 3D / 5D / 10D horizons
# - strict chronological walk-forward analysis
# - target-overlap purge
# - all feature binning/thresholds learned from historical data only
# - no ensemble, consensus, confidence, tradeability filter, or final model
# - untouched final test is used only as a confirmation, never for discovery

START_DATE = "2015-01-01"
END_DATE = "2026-08-09"
TRAIN_END = "2025-01-01"
HORIZONS = [1, 3, 5, 10]
PURGE_DAYS = max(HORIZONS)
N_BINS = 5
MIN_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 20
MIN_BIN_SAMPLES = 20
TOP_DISCOVERY_FEATURES = 20

# Fixed diagnostic effect thresholds. These are NOT optimized on OOS data.
EFFECT_THRESHOLDS = [0.0025, 0.0050, 0.0100]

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
df[["SPY_Close", "QQQ_Close", "VIX_Close"]] = df[["SPY_Close", "QQQ_Close", "VIX_Close"]].ffill()

# ==========================================
# 2. FUTURE TARGETS
# ==========================================
for h in HORIZONS:
    df[f"Raw_Future_Return_{h}D"] = df["Close"].shift(-h) / df["Close"] - 1
    df[f"SPY_Future_Return_{h}D"] = df["SPY_Close"].shift(-h) / df["SPY_Close"] - 1
    df[f"Target_Return_{h}D"] = (
        df[f"Raw_Future_Return_{h}D"] - df[f"SPY_Future_Return_{h}D"]
    )

# ==========================================
# 3. CAUSAL FEATURES
# ==========================================
df["Daily_Return"] = df["Close"].pct_change()
for n in [3, 5, 10, 20, 60]:
    df[f"Return_{n}D"] = df["Close"].pct_change(n)

for n in [5, 20, 50, 200]:
    df[f"SMA_{n}"] = df["Close"].rolling(n).mean()
    df[f"Close_vs_SMA{n}"] = df["Close"] / df[f"SMA_{n}"] - 1

df["Volatility_5D"] = df["Daily_Return"].rolling(5).std()
df["Volatility_20D"] = df["Daily_Return"].rolling(20).std()
df["High_Low_Range"] = (df["High"] - df["Low"]) / df["Close"]
df["Open_Close_Change"] = (df["Close"] - df["Open"]) / df["Open"]

for n in [5, 20]:
    df[f"Volume_Avg_{n}"] = df["Volume"].rolling(n).mean()
    df[f"Volume_Ratio_{n}"] = df["Volume"] / df[f"Volume_Avg_{n}"]

delta = df["Close"].diff()
gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
df["RSI_14"] = 100 - (100 / (1 + avg_gain / avg_loss))

ema12 = df["Close"].ewm(span=12, adjust=False).mean()
ema26 = df["Close"].ewm(span=26, adjust=False).mean()
df["MACD"] = ema12 - ema26
df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

prev_close = df["Close"].shift(1)
tr = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - prev_close).abs(),
    (df["Low"] - prev_close).abs(),
], axis=1).max(axis=1)
df["ATR_14"] = tr.rolling(14).mean()
df["ATR_Percent"] = df["ATR_14"] / df["Close"]

mid = df["Close"].rolling(20).mean()
std = df["Close"].rolling(20).std()
upper = mid + 2 * std
lower = mid - 2 * std
df["Bollinger_Position"] = (df["Close"] - lower) / (upper - lower)

# Market features
for name, col in [("SPY", "SPY_Close"), ("QQQ", "QQQ_Close")]:
    for n in [5, 20, 60]:
        df[f"{name}_Return_{n}D"] = df[col].pct_change(n)
    sma50 = df[col].rolling(50).mean()
    sma200 = df[col].rolling(200).mean()
    df[f"{name}_vs_SMA50"] = df[col] / sma50 - 1
    df[f"{name}_vs_SMA200"] = df[col] / sma200 - 1

df["VIX_Change_1D"] = df["VIX_Close"].pct_change()
df["VIX_Change_5D"] = df["VIX_Close"].pct_change(5)
df["VIX_SMA20"] = df["VIX_Close"].rolling(20).mean()
df["VIX_vs_SMA20"] = df["VIX_Close"] / df["VIX_SMA20"] - 1

# Relative strength
for n in [5, 20, 60]:
    df[f"Relative_SPY_{n}D"] = df[f"Return_{n}D"] - df[f"SPY_Return_{n}D"]
    df[f"Relative_QQQ_{n}D"] = df[f"Return_{n}D"] - df[f"QQQ_Return_{n}D"]

# Lagged features
lag_sources = [
    "Daily_Return", "Return_5D", "Return_20D", "RSI_14", "MACD_Histogram",
    "ATR_Percent", "Bollinger_Position", "SPY_Return_5D", "SPY_Return_20D",
    "QQQ_Return_5D", "QQQ_Return_20D", "VIX_Change_1D", "VIX_Change_5D",
    "VIX_vs_SMA20", "Relative_SPY_5D", "Relative_QQQ_5D"
]
for col in lag_sources:
    df[f"{col}_Lag1"] = df[col].shift(1)
for n in [1, 2, 3, 5]:
    df[f"Daily_Return_Lag{n}"] = df["Daily_Return"].shift(n)

# Regimes
_df_spy = df["SPY_Close"]
df["SPY_Bull"] = ((df["SPY_vs_SMA200"] > 0) & (df["SPY_Return_60D"] > 0)).astype(int)
df["SPY_Bear"] = ((df["SPY_vs_SMA200"] < 0) & (df["SPY_Return_60D"] < 0)).astype(int)
df["SPY_Sideways"] = 1 - df["SPY_Bull"] - df["SPY_Bear"]
df["High_Volatility"] = (df["VIX_Close"] > df["VIX_SMA20"] * 1.20).astype(int)
df["Low_Volatility"] = (df["VIX_Close"] < df["VIX_SMA20"] * 0.80).astype(int)
df["AAPL_Bull_Trend"] = ((df["Close"] > df["SMA_200"]) & (df["Return_60D"] > 0)).astype(int)
df["AAPL_Bear_Trend"] = ((df["Close"] < df["SMA_200"]) & (df["Return_60D"] < 0)).astype(int)

features = [
    "Daily_Return", "Return_3D", "Return_5D", "Return_10D", "Return_20D", "Return_60D",
    "Close_vs_SMA5", "Close_vs_SMA20", "Close_vs_SMA50", "Close_vs_SMA200",
    "Volatility_5D", "Volatility_20D", "High_Low_Range", "Open_Close_Change",
    "Volume_Ratio_5", "Volume_Ratio_20", "RSI_14", "MACD", "MACD_Signal",
    "MACD_Histogram", "ATR_Percent", "Bollinger_Position",
    "SPY_Return_5D", "SPY_Return_20D", "SPY_Return_60D", "SPY_vs_SMA50", "SPY_vs_SMA200",
    "QQQ_Return_5D", "QQQ_Return_20D", "QQQ_Return_60D", "QQQ_vs_SMA50", "QQQ_vs_SMA200",
    "VIX_Close", "VIX_Change_1D", "VIX_Change_5D", "VIX_vs_SMA20",
    "Relative_SPY_5D", "Relative_SPY_20D", "Relative_SPY_60D",
    "Relative_QQQ_5D", "Relative_QQQ_20D", "Relative_QQQ_60D",
]
features += [f"{c}_Lag1" for c in lag_sources]
features += [f"Daily_Return_Lag{n}" for n in [1, 2, 3, 5]]
features += ["SPY_Bull", "SPY_Bear", "SPY_Sideways", "High_Volatility", "Low_Volatility", "AAPL_Bull_Trend", "AAPL_Bear_Trend"]
features = list(dict.fromkeys(features))

# Keep only columns that exist (some lagged columns overlap the explicit lag block).
features = [f for f in features if f in df.columns]

df = df.dropna(subset=features + [f"Target_Return_{h}D" for h in HORIZONS]).copy()

# ==========================================
# 4. HELPERS
# ==========================================
def regime_of(row):
    if row["SPY_Bull"] == 1:
        return "BULL"
    if row["SPY_Bear"] == 1:
        return "BEAR"
    return "SIDEWAYS"


def target_signal(y, threshold):
    y = np.asarray(y)
    return np.where(y >= threshold, "UP", np.where(y <= -threshold, "DOWN", "HOLD"))


def spearman_ic(x, y):
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 10 or np.nanstd(x[mask]) == 0 or np.nanstd(y[mask]) == 0:
        return np.nan
    return float(spearmanr(x[mask], y[mask]).statistic)


def quantile_edges(train_x):
    values = pd.Series(train_x).dropna()
    if values.nunique() < N_BINS:
        return None
    edges = values.quantile(np.linspace(0, 1, N_BINS + 1)).to_numpy()
    edges = np.unique(edges)
    return edges if len(edges) >= 3 else None


def assign_bins(values, edges):
    if edges is None:
        return np.full(len(values), -1, dtype=int)
    return np.clip(np.digitize(values, edges[1:-1], right=True), 0, len(edges) - 2)


def discover_rule(train_x, train_y, threshold):
    """Learn only from train: quintile conditional means + direction."""
    edges = quantile_edges(train_x)
    if edges is None:
        return None
    bins = assign_bins(train_x, edges)
    table = {}
    for b in range(len(edges) - 1):
        mask = bins == b
        if mask.sum() < MIN_BIN_SAMPLES:
            continue
        mean = float(np.mean(train_y[mask]))
        median = float(np.median(train_y[mask]))
        up_rate = float(np.mean(train_y[mask] > 0))
        table[b] = {"mean": mean, "median": median, "up_rate": up_rate, "n": int(mask.sum())}
    if len(table) < 3:
        return None
    # No OOS information is used here. A bin is active only if its historical
    # conditional mean exceeds the fixed diagnostic effect threshold.
    return {"edges": edges, "table": table, "threshold": threshold}


def apply_rule(rule, x):
    bins = assign_bins(np.asarray(x), rule["edges"])
    pred = np.zeros(len(bins), dtype=float)
    for i, b in enumerate(bins):
        info = rule["table"].get(int(b))
        if info is None:
            pred[i] = 0.0
        elif info["mean"] >= rule["threshold"]:
            pred[i] = abs(info["mean"])
        elif info["mean"] <= -rule["threshold"]:
            pred[i] = -abs(info["mean"])
        else:
            pred[i] = 0.0
    return pred


def diagnostic_metrics(y, pred, effect_threshold):
    y = np.asarray(y)
    pred = np.asarray(pred)
    active = pred != 0
    sign_accuracy = float(np.mean((y > 0) == (pred > 0)))
    active_accuracy = float(np.mean(np.sign(y[active]) == np.sign(pred[active]))) if active.any() else np.nan
    mean_active = float(np.mean(y[active])) if active.any() else np.nan
    return {
        "direction": sign_accuracy,
        "active_direction": active_accuracy,
        "coverage": float(active.mean()),
        "mean_active_return": mean_active,
        "mae": float(np.mean(np.abs(y - pred))),
        "signal_accuracy": float(np.mean(target_signal(y, effect_threshold) == target_signal(pred, effect_threshold))),
    }


# ==========================================
# 5. BASELINES / TARGET DISTRIBUTION
# ==========================================
print("\n================================")
print("       STOCK PREDICTOR 2.12")
print("       SIGNAL DISCOVERY")
print("================================")
print(f"\nStock: {ticker}")
print(f"Latest trading day: {df.index[-1].date()}")
print(f"Latest closing price: ${float(df['Close'].iloc[-1]):.2f}")
print(f"Feature count: {len(features)}")
print(f"Horizon set: {HORIZONS}")
print(f"Quantile bins: {N_BINS}")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("Models: NONE — this is a signal-discovery experiment")

print("\n--------------------------------")
print("TARGET DISTRIBUTION")
print("--------------------------------")
for h in HORIZONS:
    y = df[f"Target_Return_{h}D"].to_numpy()
    print(
        f"{h:>2}D: mean={np.mean(y):+.2%} | median={np.median(y):+.2%} | "
        f"std={np.std(y):.2%} | positive={np.mean(y > 0):.2%}"
    )

# ==========================================
# 6. WALK-FORWARD UNIVARIATE SIGNAL DISCOVERY
# ==========================================
test_periods = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01"),
]

# Results are stored per feature/horizon/effect threshold.
wf_rows = []

print("\nRunning strict walk-forward signal discovery...")
for test_start, test_end in test_periods:
    test_start_ts = pd.Timestamp(test_start)
    purge_start = test_start_ts - pd.Timedelta(days=PURGE_DAYS + 5)
    train = df[df.index < purge_start].copy()
    test = df[(df.index >= test_start_ts) & (df.index < pd.Timestamp(test_end))].copy()
    if len(train) < MIN_TRAIN_SAMPLES or len(test) < MIN_TEST_SAMPLES:
        continue
    print(f"  Testing {test_start[:4]} | train={len(train)} | test={len(test)} | purge={PURGE_DAYS} days")

    for h in HORIZONS:
        target_col = f"Target_Return_{h}D"
        y_train = train[target_col].to_numpy()
        y_test = test[target_col].to_numpy()
        for feature in features:
            x_train = train[feature].to_numpy()
            x_test = test[feature].to_numpy()
            for effect in EFFECT_THRESHOLDS:
                rule = discover_rule(x_train, y_train, effect)
                if rule is None:
                    continue
                pred = apply_rule(rule, x_test)
                m = diagnostic_metrics(y_test, pred, effect)
                ic = spearman_ic(x_test, y_test)
                # Top-bottom conditional spread, learned only from training bins,
                # evaluated on test using the train-defined extreme bins.
                test_bins = assign_bins(x_test, rule["edges"])
                low_bins = [min(rule["table"].keys())]
                high_bins = [max(rule["table"].keys())]
                low_mask = np.isin(test_bins, low_bins)
                high_mask = np.isin(test_bins, high_bins)
                spread = (
                    float(np.mean(y_test[high_mask]) - np.mean(y_test[low_mask]))
                    if low_mask.any() and high_mask.any() else np.nan
                )
                wf_rows.append({
                    "year": int(test_start[:4]), "horizon": h, "feature": feature,
                    "effect": effect, "ic": ic, "spread": spread, **m
                })

wf = pd.DataFrame(wf_rows)
if wf.empty:
    print("No discovery results were generated.")
    raise SystemExit

# ==========================================
# 7. AGGREGATE STABILITY SCORE
# ==========================================
summary_rows = []
for (h, feature, effect), g in wf.groupby(["horizon", "feature", "effect"]):
    active = g["active_direction"].dropna()
    ic = g["ic"].dropna()
    spread = g["spread"].dropna()
    # Stability is descriptive, not a trained prediction score.
    mean_active = float(active.mean()) if len(active) else np.nan
    years_positive = float(np.mean(active > 0.50)) if len(active) else np.nan
    mean_ic = float(ic.mean()) if len(ic) else np.nan
    ic_consistency = float(np.mean(ic > 0)) if len(ic) else np.nan
    mean_spread = float(spread.mean()) if len(spread) else np.nan
    summary_rows.append({
        "horizon": h,
        "feature": feature,
        "effect": effect,
        "years": len(g),
        "mean_active_direction": mean_active,
        "years_active_direction_gt_50": years_positive,
        "mean_IC": mean_ic,
        "IC_positive_year_fraction": ic_consistency,
        "mean_top_bottom_spread": mean_spread,
        "mean_coverage": float(g["coverage"].mean()),
        "mean_signal_accuracy": float(g["signal_accuracy"].mean()),
        "mean_mae": float(g["mae"].mean()),
    })
summary = pd.DataFrame(summary_rows)

# Discovery ranking intentionally favors stability, not a single best year.
def discovery_rank(row):
    active = row["mean_active_direction"] if np.isfinite(row["mean_active_direction"]) else 0.5
    consistency = row["years_active_direction_gt_50"] if np.isfinite(row["years_active_direction_gt_50"]) else 0.0
    ic_cons = row["IC_positive_year_fraction"] if np.isfinite(row["IC_positive_year_fraction"]) else 0.0
    ic_mag = abs(row["mean_IC"]) if np.isfinite(row["mean_IC"]) else 0.0
    coverage = row["mean_coverage"] if np.isfinite(row["mean_coverage"]) else 0.0
    # No target/test information beyond the OOS observations already summarized.
    # This is a research ranking, not a deployable model score.
    return 0.45 * active + 0.30 * consistency + 0.15 * ic_cons + 0.10 * min(ic_mag / 0.10, 1.0) + 0.02 * coverage

summary["discovery_rank"] = summary.apply(discovery_rank, axis=1)

# ==========================================
# 8. BEST CANDIDATES BY HORIZON
# ==========================================
print("\n--------------------------------")
print("TOP SIGNAL CANDIDATES")
print("--------------------------------")
for h in HORIZONS:
    top = summary[summary.horizon == h].sort_values("discovery_rank", ascending=False).head(TOP_DISCOVERY_FEATURES)
    print(f"\n{h}D — strongest historically stable candidates")
    for _, r in top.iterrows():
        print(
            f"  {r.feature:30s} | effect=±{r.effect:.2%} | "
            f"active-dir={r.mean_active_direction:.2%} | "
            f">50% years={r.years_active_direction_gt_50:.2f} | "
            f"IC={r.mean_IC:+.3f} | IC+ years={r.IC_positive_year_fraction:.2f} | "
            f"coverage={r.mean_coverage:.2%} | spread={r.mean_top_bottom_spread:+.2%}"
        )

# ==========================================
# 9. YEAR-BY-YEAR STABILITY FOR THE BEST CANDIDATES
# ==========================================
print("\n--------------------------------")
print("YEAR-BY-YEAR STABILITY")
print("--------------------------------")
for h in HORIZONS:
    top_features = summary[summary.horizon == h].sort_values("discovery_rank", ascending=False)["feature"].drop_duplicates().head(5).tolist()
    print(f"\n{h}D")
    for feature in top_features:
        g = wf[(wf.horizon == h) & (wf.feature == feature)]
        # Show the fixed 0.50% diagnostic threshold because it is interpretable.
        g = g[np.isclose(g.effect, 0.005)]
        parts = []
        for _, r in g.sort_values("year").iterrows():
            ad = r.active_direction
            parts.append(f"{int(r.year)}:{ad:.0%} ({r.coverage:.0%})") if np.isfinite(ad) else parts.append(f"{int(r.year)}:NA")
        print(f"  {feature:30s} | " + " | ".join(parts))

# ==========================================
# 10. REGIME-SPECIFIC DISCOVERY (DESCRIPTIVE)
# ==========================================
print("\n--------------------------------")
print("REGIME-SPECIFIC SIGNAL CHECK")
print("--------------------------------")
# This section is intentionally descriptive. It does not train a separate model.
for h in HORIZONS:
    target = f"Target_Return_{h}D"
    print(f"\n{h}D target mean by current regime:")
    tmp = df.copy()
    tmp["Regime"] = tmp.apply(regime_of, axis=1)
    for regime in ["BULL", "SIDEWAYS", "BEAR"]:
        y = tmp.loc[tmp.Regime == regime, target]
        print(f"  {regime:9s}: mean={y.mean():+.2%} | median={y.median():+.2%} | positive={np.mean(y > 0):.2%} | n={len(y)}")

# ==========================================
# 11. UNTOUCHED FINAL TEST CONFIRMATION
# ==========================================
# Discovery is completed using 2021-2025 walk-forward periods.
# This final block is a one-time confirmation on data after TRAIN_END.
train_end = pd.Timestamp(TRAIN_END)
final_purge_start = train_end - pd.Timedelta(days=PURGE_DAYS + 5)
train = df[df.index < final_purge_start].copy()
final_test = df[df.index >= train_end].copy()

print("\n--------------------------------")
print("FINAL UNTOUCHED TEST — CONFIRMATION ONLY")
print("--------------------------------")
print(f"Historical training cutoff: {TRAIN_END}")
print(f"Untouched test observations: {len(final_test)}")

# Use only the top candidates discovered from the historical walk-forward period.
# IMPORTANT: candidate identity was determined before the final test.
for h in HORIZONS:
    historical_top = summary[summary.horizon == h].sort_values("discovery_rank", ascending=False).head(5)
    print(f"\n{h}D")
    for _, candidate in historical_top.iterrows():
        feature = candidate.feature
        effect = candidate.effect
        rule = discover_rule(train[feature].to_numpy(), train[f"Target_Return_{h}D"].to_numpy(), effect)
        if rule is None:
            continue
        pred = apply_rule(rule, final_test[feature].to_numpy())
        m = diagnostic_metrics(final_test[f"Target_Return_{h}D"].to_numpy(), pred, effect)
        print(
            f"  {feature:30s} | ±{effect:.2%} | "
            f"direction={m['direction']:.2%} | active={m['active_direction']:.2%} | "
            f"coverage={m['coverage']:.2%} | signal={m['signal_accuracy']:.2%}"
        )

# Baselines on final test.
print("\n--------------------------------")
print("NO-EDGE BASELINES — FINAL TEST")
print("--------------------------------")
for h in HORIZONS:
    y = final_test[f"Target_Return_{h}D"].to_numpy()
    zero_pred = np.zeros(len(y))
    hist_mean = float(train[f"Target_Return_{h}D"].mean())
    mean_pred = np.full(len(y), hist_mean)
    print(
        f"{h:>2}D: zero MAE={np.mean(np.abs(y-zero_pred)):.2%} | "
        f"historical-mean={hist_mean:+.2%} | "
        f"mean-baseline MAE={np.mean(np.abs(y-mean_pred)):.2%}"
    )

# ==========================================
# 12. CURRENT-DATE DISCOVERY REPORT
# ==========================================
latest = df.iloc[-1]
print("\n--------------------------------")
print("CURRENT SETUP — DISCOVERY ONLY")
print("--------------------------------")
print(f"Market regime: {regime_of(latest)}")
vol_regime = "HIGH VOLATILITY" if latest["High_Volatility"] == 1 else ("LOW VOLATILITY" if latest["Low_Volatility"] == 1 else "NORMAL VOLATILITY")
print(f"Volatility regime: {vol_regime}")
print(f"SPY 20D return: {latest['SPY_Return_20D']:+.2%}")
print(f"SPY vs 200D MA: {latest['SPY_vs_SMA200']:+.2%}")
print(f"VIX: {latest['VIX_Close']:.2f}")

print("\nThe current setup is NOT converted into a learned UP/DOWN/HOLD prediction in V2.12.")
print("Use the candidate tables above to decide which signals deserve a dedicated model in V2.13.")
print("\n================================")
print("V2.12 SIGNAL DISCOVERY COMPLETE")
print("================================")
