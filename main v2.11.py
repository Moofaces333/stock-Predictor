import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier
)

from sklearn.linear_model import LinearRegression, LogisticRegression

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# VERSION 2.5
# SIGNAL-AWARE STRICT WALK-FORWARD MODEL SELECTION
# ==========================================

PREDICTION_DAYS = 5

UP_THRESHOLD = 0.01
DOWN_THRESHOLD = -0.01

# V2.9 target redesign: predict AAPL excess return versus SPY.
# This focuses the model on stock-specific alpha rather than simply
# predicting the market direction shared by AAPL and SPY.
TARGET_MODE = "EXCESS_RETURN"

# V2.9.1: normalize 5-day excess return by current 5-day volatility.
# This expresses the target in units of expected 5-day risk (sigma).
TARGET_VOLATILITY_FLOOR = 0.005


START_DATE = "2015-01-01"
END_DATE = "2026-08-09"

TRAIN_END = "2025-01-01"


# ==========================================
# 1. ASK FOR STOCK
# ==========================================

ticker = input(
    "Enter stock ticker (example: AAPL): "
).upper().strip()


if not ticker:
    print("No ticker entered.")
    exit()


# ==========================================
# 2. DOWNLOAD STOCK
# ==========================================

print()
print(f"Downloading data for {ticker}...")

stock = yf.download(
    ticker,
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True
)


if stock.empty:
    print(
        f"Could not find data for {ticker}."
    )
    exit()


# ==========================================
# 3. DOWNLOAD MARKET DATA
# ==========================================

print("Downloading market data...")

spy = yf.download(
    "SPY",
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True
)

qqq = yf.download(
    "QQQ",
    start=START_DATE,
    end=END_DATE,
    auto_adjust=True
)

vix = yf.download(
    "^VIX",
    start=START_DATE,
    end=END_DATE,
    auto_adjust=False
)


if spy.empty or qqq.empty or vix.empty:
    print(
        "Could not download required market data."
    )
    exit()


# ==========================================
# 4. CLEAN MULTIINDEX COLUMNS
# ==========================================

def clean_columns(data):

    if isinstance(
        data.columns,
        pd.MultiIndex
    ):
        data.columns = (
            data.columns
            .get_level_values(0)
        )

    return data


stock = clean_columns(stock)
spy = clean_columns(spy)
qqq = clean_columns(qqq)
vix = clean_columns(vix)


# ==========================================
# 5. RENAME MARKET COLUMNS
# ==========================================

spy = spy.rename(
    columns={
        "Close": "SPY_Close"
    }
)

qqq = qqq.rename(
    columns={
        "Close": "QQQ_Close"
    }
)

vix = vix.rename(
    columns={
        "Close": "VIX_Close"
    }
)


# ==========================================
# 6. COMBINE DATA
# ==========================================

df = stock.join(
    spy[["SPY_Close"]],
    how="left"
)

df = df.join(
    qqq[["QQQ_Close"]],
    how="left"
)

df = df.join(
    vix[["VIX_Close"]],
    how="left"
)


df[
    [
        "SPY_Close",
        "QQQ_Close",
        "VIX_Close"
    ]
] = df[
    [
        "SPY_Close",
        "QQQ_Close",
        "VIX_Close"
    ]
].ffill()


# ==========================================
# 7. FUTURE RETURN TARGET
# ==========================================

df["Raw_Future_Return"] = (
    df["Close"].shift(-PREDICTION_DAYS)
    / df["Close"]
    - 1
)

df["SPY_Future_Return"] = (
    df["SPY_Close"].shift(-PREDICTION_DAYS)
    / df["SPY_Close"]
    - 1
)

# Target_Return is finalized after causal volatility features are built.
# The raw future returns above are kept unchanged for diagnostics and
# for reconstructing the implied price forecast later.
df["Raw_Excess_Return"] = (
    df["Raw_Future_Return"]
    - df["SPY_Future_Return"]
)

# V2.11: multi-horizon excess-return targets. These are all future targets;
# no future information is used as a feature. The longest horizon is 10 days,
# so the strict purge is increased to 10 trading days below.
for _h in [1, 3, 5, 10]:
    df[f"Raw_Future_Return_{_h}D"] = (
        df["Close"].shift(-_h) / df["Close"] - 1
    )
    df[f"SPY_Future_Return_{_h}D"] = (
        df["SPY_Close"].shift(-_h) / df["SPY_Close"] - 1
    )
    df[f"Target_Return_{_h}D"] = (
        df[f"Raw_Future_Return_{_h}D"]
        - df[f"SPY_Future_Return_{_h}D"]
    )


# ==========================================
# 8. STOCK RETURNS
# ==========================================

df["Daily_Return"] = (
    df["Close"].pct_change()
)

df["Return_3D"] = (
    df["Close"].pct_change(3)
)

df["Return_5D"] = (
    df["Close"].pct_change(5)
)

df["Return_10D"] = (
    df["Close"].pct_change(10)
)

df["Return_20D"] = (
    df["Close"].pct_change(20)
)

df["Return_60D"] = (
    df["Close"].pct_change(60)
)


# ==========================================
# 9. MOVING AVERAGES
# ==========================================

df["SMA_5"] = (
    df["Close"].rolling(5).mean()
)

df["SMA_20"] = (
    df["Close"].rolling(20).mean()
)

df["SMA_50"] = (
    df["Close"].rolling(50).mean()
)

df["SMA_200"] = (
    df["Close"].rolling(200).mean()
)


# ==========================================
# 10. PRICE VS MOVING AVERAGES
# ==========================================

df["Close_vs_SMA5"] = (
    df["Close"]
    / df["SMA_5"]
    - 1
)

df["Close_vs_SMA20"] = (
    df["Close"]
    / df["SMA_20"]
    - 1
)

df["Close_vs_SMA50"] = (
    df["Close"]
    / df["SMA_50"]
    - 1
)

df["Close_vs_SMA200"] = (
    df["Close"]
    / df["SMA_200"]
    - 1
)


# ==========================================
# 11. VOLATILITY
# ==========================================

df["Volatility_5D"] = (
    df["Daily_Return"]
    .rolling(5)
    .std()
)

df["Volatility_20D"] = (
    df["Daily_Return"]
    .rolling(20)
    .std()
)

# ==========================================
# 11A. V2.9.1 NORMALIZED TARGET
# ==========================================
# Use only volatility known at prediction time. The 5-day risk scale is
# the trailing daily volatility multiplied by sqrt(5). A floor prevents
# extremely small volatility from creating unstable target values.
df["Target_Volatility_5D"] = (
    df["Volatility_20D"]
    * np.sqrt(PREDICTION_DAYS)
)
df["Target_Volatility_5D"] = df["Target_Volatility_5D"].clip(
    lower=TARGET_VOLATILITY_FLOOR
)

if TARGET_MODE == "VOL_NORMALIZED_EXCESS_RETURN":
    df["Target_Return"] = (
        df["Raw_Excess_Return"]
        / df["Target_Volatility_5D"]
    )
elif TARGET_MODE == "EXCESS_RETURN":
    df["Target_Return"] = df["Raw_Excess_Return"]
elif TARGET_MODE == "ABSOLUTE_RETURN":
    df["Target_Return"] = df["Raw_Future_Return"]
else:
    raise ValueError(
        f"Unsupported TARGET_MODE: {TARGET_MODE}"
    )


df["High_Low_Range"] = (
    (df["High"] - df["Low"])
    / df["Close"]
)

df["Open_Close_Change"] = (
    (df["Close"] - df["Open"])
    / df["Open"]
)


# ==========================================
# 12. VOLUME
# ==========================================

df["Volume_Avg_5"] = (
    df["Volume"].rolling(5).mean()
)

df["Volume_Avg_20"] = (
    df["Volume"].rolling(20).mean()
)

df["Volume_Ratio_5"] = (
    df["Volume"]
    / df["Volume_Avg_5"]
)

df["Volume_Ratio_20"] = (
    df["Volume"]
    / df["Volume_Avg_20"]
)


# ==========================================
# 13. RSI
# ==========================================

delta = df["Close"].diff()

gain = delta.clip(lower=0)

loss = -delta.clip(upper=0)

average_gain = (
    gain.rolling(14).mean()
)

average_loss = (
    loss.rolling(14).mean()
)

rs = (
    average_gain
    / average_loss
)

df["RSI_14"] = (
    100
    - (100 / (1 + rs))
)


# ==========================================
# 14. MACD
# ==========================================

ema_12 = (
    df["Close"]
    .ewm(
        span=12,
        adjust=False
    )
    .mean()
)

ema_26 = (
    df["Close"]
    .ewm(
        span=26,
        adjust=False
    )
    .mean()
)

df["MACD"] = (
    ema_12 - ema_26
)

df["MACD_Signal"] = (
    df["MACD"]
    .ewm(
        span=9,
        adjust=False
    )
    .mean()
)

df["MACD_Histogram"] = (
    df["MACD"]
    - df["MACD_Signal"]
)


# ==========================================
# 15. ATR
# ==========================================

previous_close = (
    df["Close"].shift(1)
)

tr1 = (
    df["High"]
    - df["Low"]
)

tr2 = (
    abs(
        df["High"]
        - previous_close
    )
)

tr3 = (
    abs(
        df["Low"]
        - previous_close
    )
)

true_range = pd.concat(
    [
        tr1,
        tr2,
        tr3
    ],
    axis=1
).max(axis=1)

df["ATR_14"] = (
    true_range
    .rolling(14)
    .mean()
)

df["ATR_Percent"] = (
    df["ATR_14"]
    / df["Close"]
)


# ==========================================
# 16. BOLLINGER BANDS
# ==========================================

bollinger_middle = (
    df["Close"]
    .rolling(20)
    .mean()
)

bollinger_std = (
    df["Close"]
    .rolling(20)
    .std()
)

df["Bollinger_Upper"] = (
    bollinger_middle
    + 2 * bollinger_std
)

df["Bollinger_Lower"] = (
    bollinger_middle
    - 2 * bollinger_std
)

df["Bollinger_Position"] = (

    (
        df["Close"]
        - df["Bollinger_Lower"]
    )
    /
    (
        df["Bollinger_Upper"]
        - df["Bollinger_Lower"]
    )

)


# ==========================================
# 17. SPY FEATURES
# ==========================================

df["SPY_Return_5D"] = (
    df["SPY_Close"].pct_change(5)
)

df["SPY_Return_20D"] = (
    df["SPY_Close"].pct_change(20)
)

df["SPY_Return_60D"] = (
    df["SPY_Close"].pct_change(60)
)

df["SPY_SMA50"] = (
    df["SPY_Close"]
    .rolling(50)
    .mean()
)

df["SPY_SMA200"] = (
    df["SPY_Close"]
    .rolling(200)
    .mean()
)

df["SPY_vs_SMA50"] = (
    df["SPY_Close"]
    / df["SPY_SMA50"]
    - 1
)

df["SPY_vs_SMA200"] = (
    df["SPY_Close"]
    / df["SPY_SMA200"]
    - 1
)


# ==========================================
# 18. QQQ FEATURES
# ==========================================

df["QQQ_Return_5D"] = (
    df["QQQ_Close"].pct_change(5)
)

df["QQQ_Return_20D"] = (
    df["QQQ_Close"].pct_change(20)
)

df["QQQ_Return_60D"] = (
    df["QQQ_Close"].pct_change(60)
)

df["QQQ_SMA50"] = (
    df["QQQ_Close"]
    .rolling(50)
    .mean()
)

df["QQQ_SMA200"] = (
    df["QQQ_Close"]
    .rolling(200)
    .mean()
)

df["QQQ_vs_SMA50"] = (
    df["QQQ_Close"]
    / df["QQQ_SMA50"]
    - 1
)

df["QQQ_vs_SMA200"] = (
    df["QQQ_Close"]
    / df["QQQ_SMA200"]
    - 1
)


# ==========================================
# 19. VIX FEATURES
# ==========================================

df["VIX_Change_1D"] = (
    df["VIX_Close"].pct_change()
)

df["VIX_Change_5D"] = (
    df["VIX_Close"].pct_change(5)
)

df["VIX_SMA20"] = (
    df["VIX_Close"]
    .rolling(20)
    .mean()
)

df["VIX_vs_SMA20"] = (
    df["VIX_Close"]
    / df["VIX_SMA20"]
    - 1
)


# ==========================================
# 20. RELATIVE STRENGTH
# ==========================================

df["Relative_SPY_5D"] = (
    df["Return_5D"]
    - df["SPY_Return_5D"]
)

df["Relative_SPY_20D"] = (
    df["Return_20D"]
    - df["SPY_Return_20D"]
)

df["Relative_QQQ_5D"] = (
    df["Return_5D"]
    - df["QQQ_Return_5D"]
)

df["Relative_QQQ_20D"] = (
    df["Return_20D"]
    - df["QQQ_Return_20D"]
)


# ==========================================
# 21. LAGGED FEATURES — VERSION 2.2
# ==========================================
#
# These features describe what the market looked like on prior
# trading days. They are useful for tree models because they allow
# the model to distinguish the current setup from a single snapshot.
# All lags use information available before the prediction date.

df["Daily_Return_Lag1"] = df["Daily_Return"].shift(1)
df["Daily_Return_Lag2"] = df["Daily_Return"].shift(2)
df["Daily_Return_Lag3"] = df["Daily_Return"].shift(3)
df["Daily_Return_Lag5"] = df["Daily_Return"].shift(5)

df["Return_5D_Lag1"] = df["Return_5D"].shift(1)
df["Return_20D_Lag1"] = df["Return_20D"].shift(1)

df["RSI_14_Lag1"] = df["RSI_14"].shift(1)
df["MACD_Histogram_Lag1"] = df["MACD_Histogram"].shift(1)
df["ATR_Percent_Lag1"] = df["ATR_Percent"].shift(1)
df["Bollinger_Position_Lag1"] = df["Bollinger_Position"].shift(1)

df["SPY_Return_5D_Lag1"] = df["SPY_Return_5D"].shift(1)
df["SPY_Return_20D_Lag1"] = df["SPY_Return_20D"].shift(1)
df["QQQ_Return_5D_Lag1"] = df["QQQ_Return_5D"].shift(1)
df["QQQ_Return_20D_Lag1"] = df["QQQ_Return_20D"].shift(1)

df["VIX_Change_1D_Lag1"] = df["VIX_Change_1D"].shift(1)
df["VIX_Change_5D_Lag1"] = df["VIX_Change_5D"].shift(1)
df["VIX_vs_SMA20_Lag1"] = df["VIX_vs_SMA20"].shift(1)

df["Relative_SPY_5D_Lag1"] = df["Relative_SPY_5D"].shift(1)
df["Relative_QQQ_5D_Lag1"] = df["Relative_QQQ_5D"].shift(1)


# ==========================================
# 22. MARKET REGIME
# ==========================================

df["Bull_Regime"] = (
    (
        df["SPY_Close"]
        > df["SPY_SMA200"]
    )
    &
    (
        df["SPY_Return_60D"]
        > 0
    )
).astype(int)


df["Bear_Regime"] = (
    (
        df["SPY_Close"]
        < df["SPY_SMA200"]
    )
    &
    (
        df["SPY_Return_60D"]
        < 0
    )
).astype(int)


df["Sideways_Regime"] = (
    1
    - df["Bull_Regime"]
    - df["Bear_Regime"]
)


# ==========================================
# 23. VOLATILITY REGIME
# ==========================================

df["High_Volatility"] = (
    df["VIX_Close"]
    > df["VIX_SMA20"] * 1.20
).astype(int)


df["Low_Volatility"] = (
    df["VIX_Close"]
    < df["VIX_SMA20"] * 0.80
).astype(int)


# ==========================================
# 24. STOCK TREND
# ==========================================

df["AAPL_Bull_Trend"] = (
    (
        df["Close"]
        > df["SMA_200"]
    )
    &
    (
        df["Return_60D"]
        > 0
    )
).astype(int)


df["AAPL_Bear_Trend"] = (
    (
        df["Close"]
        < df["SMA_200"]
    )
    &
    (
        df["Return_60D"]
        < 0
    )
).astype(int)


# ==========================================
# 25. FEATURE LIST
# ==========================================

features = [

    "Daily_Return",
    "Return_3D",
    "Return_5D",
    "Return_10D",
    "Return_20D",
    "Return_60D",

    "Close_vs_SMA5",
    "Close_vs_SMA20",
    "Close_vs_SMA50",
    "Close_vs_SMA200",

    "Volatility_5D",
    "Volatility_20D",

    "High_Low_Range",
    "Open_Close_Change",

    "Volume_Ratio_5",
    "Volume_Ratio_20",

    "RSI_14",

    "MACD",
    "MACD_Signal",
    "MACD_Histogram",

    "ATR_Percent",

    "Bollinger_Position",

    "SPY_Return_5D",
    "SPY_Return_20D",
    "SPY_Return_60D",
    "SPY_vs_SMA50",
    "SPY_vs_SMA200",

    "QQQ_Return_5D",
    "QQQ_Return_20D",
    "QQQ_Return_60D",
    "QQQ_vs_SMA50",
    "QQQ_vs_SMA200",

    "VIX_Close",
    "VIX_Change_1D",
    "VIX_Change_5D",
    "VIX_vs_SMA20",

    "Relative_SPY_5D",
    "Relative_SPY_20D",
    "Relative_QQQ_5D",
    "Relative_QQQ_20D",

    # Version 2.2 lagged features
    "Daily_Return_Lag1",
    "Daily_Return_Lag2",
    "Daily_Return_Lag3",
    "Daily_Return_Lag5",

    "Return_5D_Lag1",
    "Return_20D_Lag1",

    "RSI_14_Lag1",
    "MACD_Histogram_Lag1",
    "ATR_Percent_Lag1",
    "Bollinger_Position_Lag1",

    "SPY_Return_5D_Lag1",
    "SPY_Return_20D_Lag1",
    "QQQ_Return_5D_Lag1",
    "QQQ_Return_20D_Lag1",

    "VIX_Change_1D_Lag1",
    "VIX_Change_5D_Lag1",
    "VIX_vs_SMA20_Lag1",

    "Relative_SPY_5D_Lag1",
    "Relative_QQQ_5D_Lag1",

    "Bull_Regime",
    "Bear_Regime",
    "Sideways_Regime",

    "High_Volatility",
    "Low_Volatility",

    "AAPL_Bull_Trend",
    "AAPL_Bear_Trend"

]


# ==========================================
# 26. REMOVE MISSING VALUES
# ==========================================

df = df.dropna()


# ==========================================
# VERSION 2.11
# MULTI-HORIZON CONSENSUS MODEL
# ==========================================

HORIZONS = [1, 3, 5, 10]
PRIMARY_HORIZON = 5
MOVE_THRESHOLDS = [0.005, 0.010, 0.015, 0.020]
MIN_MOVE_COVERAGE = 0.10
MIN_REGIME_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 20
MIN_VALIDATION_SAMPLES = 50
INTERNAL_VALIDATION_FRACTION = 0.20
# Longest target horizon determines the strict target-overlap purge.
PURGE_DAYS = max(HORIZONS)
TOP_FEATURE_COUNT = 25
DECAY_HALF_LIFE = 756

# ------------------------------------------
# 1. Evaluation helpers
# ------------------------------------------
def make_sample_weights(data):
    age = np.arange(len(data) - 1, -1, -1)
    return np.exp(-np.log(2) * age / DECAY_HALF_LIFE)


def evaluate_regression(y_true, predictions):
    return {
        "mae": mean_absolute_error(y_true, predictions),
        "rmse": np.sqrt(mean_squared_error(y_true, predictions)),
        "r2": r2_score(y_true, predictions),
        "direction": float(((y_true > 0) == (predictions > 0)).mean())
    }


def signal_labels(y, threshold):
    return np.where(y >= threshold, "UP", np.where(y <= -threshold, "DOWN", "HOLD"))


def signal_metrics(y_true, predictions, threshold):
    actual = signal_labels(np.asarray(y_true), threshold)
    predicted = signal_labels(np.asarray(predictions), threshold)
    active = predicted != "HOLD"
    return {
        "signal": float((actual == predicted).mean()),
        "coverage": float(active.mean()),
        "active_direction": float(
            ((np.sign(np.asarray(y_true)[active]) == np.sign(np.asarray(predictions)[active])).mean())
            if active.any() else 0.0
        ),
        "up_precision": float((actual[predicted == "UP"] == "UP").mean()) if np.any(predicted == "UP") else 0.0,
        "down_precision": float((actual[predicted == "DOWN"] == "DOWN").mean()) if np.any(predicted == "DOWN") else 0.0,
    }


def select_features_historical(data, target_col):
    selector = RandomForestRegressor(
        n_estimators=300, min_samples_split=10, random_state=42, n_jobs=-1
    )
    weights = make_sample_weights(data)
    selector.fit(data[features], data[target_col], sample_weight=weights)
    importance = pd.Series(selector.feature_importances_, index=features).sort_values(ascending=False)
    return importance.head(min(TOP_FEATURE_COUNT, len(features))).index.tolist()


# ------------------------------------------
# 2. Two-stage model, reused independently per horizon
# ------------------------------------------
class TwoStageModel:
    """Stage 1 meaningful-move classifier + Stage 2 conditional magnitude regressor."""
    def __init__(self, model_name, threshold):
        self.model_name = model_name
        self.threshold = threshold
        self.classifier = None
        self.regressor = None
        self.selected_features = None

    def _make_classifier(self):
        if self.model_name == "Linear Regression":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42))
            ])
        if self.model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=300, min_samples_split=10,
                random_state=42, n_jobs=-1
            )
        return GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, random_state=42
        )

    def _make_regressor(self):
        if self.model_name == "Linear Regression":
            return Pipeline([
                ("scaler", StandardScaler()),
                ("model", LinearRegression())
            ])
        if self.model_name == "Random Forest":
            return RandomForestRegressor(
                n_estimators=300, min_samples_split=10,
                random_state=42, n_jobs=-1
            )
        return GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.05,
            max_depth=3, loss="huber", random_state=42
        )

    def fit(self, X, y, sample_weights):
        y = np.asarray(y)
        labels = np.where(y >= self.threshold, 2, np.where(y <= -self.threshold, 0, 1))
        self.classifier = self._make_classifier()
        if self.model_name == "Linear Regression":
            self.classifier.fit(X, labels, model__sample_weight=sample_weights)
        else:
            self.classifier.fit(X, labels, sample_weight=sample_weights)

        active = labels != 1
        if active.sum() >= 30:
            self.regressor = self._make_regressor()
            if self.model_name == "Linear Regression":
                self.regressor.fit(
                    X.iloc[active], np.abs(y[active]),
                    model__sample_weight=sample_weights[active]
                )
            else:
                self.regressor.fit(
                    X.iloc[active], np.abs(y[active]),
                    sample_weight=sample_weights[active]
                )
        else:
            self.regressor = None
        return self

    def predict(self, X):
        classes = self.classifier.predict(X)
        if self.regressor is None:
            magnitude = np.full(len(X), self.threshold)
        else:
            magnitude = np.abs(self.regressor.predict(X))
        result = np.zeros(len(X), dtype=float)
        result[classes == 2] = magnitude[classes == 2]
        result[classes == 0] = -magnitude[classes == 0]
        return result

    def predict_stage1(self, X):
        return self.classifier.predict(X)


MODEL_NAMES = ["Linear Regression", "Random Forest", "Gradient Boosting"]


def fit_two_stage(model_name, threshold, train, selected_features, target_col):
    model = TwoStageModel(model_name, threshold)
    model.selected_features = selected_features
    model.fit(
        train[selected_features],
        train[target_col].to_numpy(),
        make_sample_weights(train)
    )
    return model


def choose_candidate(validation, model_name, threshold, model, target_col):
    predictions = model.predict(validation[model.selected_features])
    reg = evaluate_regression(validation[target_col].to_numpy(), predictions)
    sig = signal_metrics(validation[target_col].to_numpy(), predictions, threshold)
    return {
        "model_name": model_name,
        "threshold": threshold,
        "model": model,
        "predictions": predictions,
        **reg,
        **sig,
        "score": 0.0
    }


def rank_candidates(candidates):
    eligible = [c for c in candidates if c["coverage"] >= MIN_MOVE_COVERAGE]
    pool = eligible if eligible else candidates
    maes = np.array([c["mae"] for c in pool])
    if np.ptp(maes) > 0:
        mae_component = 1 - (maes - maes.min()) / np.ptp(maes)
    else:
        mae_component = np.ones(len(pool))
    for i, c in enumerate(pool):
        c["score"] = (
            0.40 * c["active_direction"]
            + 0.25 * c["direction"]
            + 0.25 * mae_component[i]
            + 0.10 * c["signal"]
        )
    return max(pool, key=lambda c: (c["active_direction"], c["score"], c["signal"], -c["mae"]))


def get_regime(row):
    if row["Bull_Regime"] == 1:
        return "BULL"
    if row["Bear_Regime"] == 1:
        return "BEAR"
    return "SIDEWAYS"


def train_selected_model(data, regime_name, target_col):
    selection_data = data[data.apply(get_regime, axis=1) == regime_name].copy()
    selection_type = "REGIME_MODEL"
    if len(selection_data) < MIN_REGIME_TRAIN_SAMPLES:
        selection_data = data.copy()
        selection_type = "GLOBAL_FALLBACK"
    if len(selection_data) < MIN_REGIME_TRAIN_SAMPLES:
        return None

    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(len(selection_data) * INTERNAL_VALIDATION_FRACTION)
    )
    split_point = len(selection_data) - validation_size - PURGE_DAYS
    if split_point < MIN_REGIME_TRAIN_SAMPLES // 2:
        return None

    internal_train = selection_data.iloc[:split_point]
    internal_validation = selection_data.iloc[split_point + PURGE_DAYS:]
    selected_features = select_features_historical(internal_train, target_col)

    candidates = []
    for model_name in MODEL_NAMES:
        for threshold in MOVE_THRESHOLDS:
            model = fit_two_stage(
                model_name, threshold, internal_train,
                selected_features, target_col
            )
            candidates.append(
                choose_candidate(
                    internal_validation, model_name, threshold,
                    model, target_col
                )
            )

    best = rank_candidates(candidates)
    final_model = fit_two_stage(
        best["model_name"], best["threshold"],
        selection_data, selected_features, target_col
    )

    return {
        "model": final_model,
        "model_name": best["model_name"],
        "threshold": best["threshold"],
        "selected_features": selected_features,
        "selection_type": selection_type,
        "training_samples": len(selection_data),
        "validation": best,
        "candidates": candidates,
        "target_col": target_col
    }


test_periods = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01")
]

# ------------------------------------------
# 3. Strict multi-horizon regime-aware walk-forward
# ------------------------------------------
print()
print("Running strict regime-aware multi-horizon walk-forward validation...")
all_oos = {h: [] for h in HORIZONS}
regime_results = {h: {"BULL": {}, "SIDEWAYS": {}, "BEAR": {}} for h in HORIZONS}

for test_start, test_end in test_periods:
    test_start_ts = pd.Timestamp(test_start)
    purge_start = test_start_ts - pd.Timedelta(days=PURGE_DAYS + 5)
    train = df[df.index < purge_start].copy()
    test = df[(df.index >= test_start_ts) & (df.index < pd.Timestamp(test_end))].copy()
    print(f"\nTesting period {test_start[:4]}...")
    print(f"  Purged training window: {PURGE_DAYS} target days before test start")

    for regime in ["BULL", "SIDEWAYS", "BEAR"]:
        test_regime = test[test.apply(get_regime, axis=1) == regime]
        if len(test_regime) < MIN_TEST_SAMPLES:
            continue

        for horizon in HORIZONS:
            target_col = f"Target_Return_{horizon}D"
            selected = train_selected_model(train, regime, target_col)
            if selected is None:
                continue

            preds = selected["model"].predict(test_regime[selected["selected_features"]])
            actual = test_regime[target_col].to_numpy()
            metrics = evaluate_regression(actual, preds)
            sig = signal_metrics(actual, preds, selected["threshold"])

            regime_results[horizon][regime][test_start[:4]] = {
                **metrics,
                **sig,
                "model": selected["model_name"],
                "threshold": selected["threshold"],
                "selection_type": selected["selection_type"]
            }

            for date, a, p in zip(test_regime.index, actual, preds):
                all_oos[horizon].append({
                    "date": date,
                    "actual": a,
                    "prediction": p,
                    "regime": regime,
                    "model": selected["model_name"],
                    "threshold": selected["threshold"],
                    "predicted_signal": signal_labels(
                        np.array([p]), selected["threshold"]
                    )[0]
                })

# Convert to dataframes and require the same dates across all horizons for consensus.
oos_by_horizon = {h: pd.DataFrame(rows) for h, rows in all_oos.items()}
if any(frame.empty for frame in oos_by_horizon.values()):
    print("Not enough data for multi-horizon walk-forward validation.")
    raise SystemExit

# 4. Fixed, non-learned cross-horizon consensus.
# A direction is accepted only when at least 3 of 4 horizons agree.
# Otherwise the model abstains (HOLD). The 5D model supplies magnitude.
def consensus_signal(signals):
    counts = pd.Series(signals).value_counts()
    up = int(counts.get("UP", 0))
    down = int(counts.get("DOWN", 0))
    if up >= 3:
        return "UP"
    if down >= 3:
        return "DOWN"
    return "HOLD"

merged = oos_by_horizon[PRIMARY_HORIZON][["date", "actual", "regime"]].rename(
    columns={"actual": "actual_5d"}
).copy()
for horizon in HORIZONS:
    frame = oos_by_horizon[horizon][["date", "prediction", "threshold"]].copy()
    frame = frame.rename(columns={
        "prediction": f"prediction_{horizon}d",
        "threshold": f"threshold_{horizon}d"
    })
    merged = merged.merge(frame, on="date", how="inner")

signal_cols = []
for horizon in HORIZONS:
    col = f"signal_{horizon}d"
    merged[col] = signal_labels(
        merged[f"prediction_{horizon}d"].to_numpy(),
        merged[f"threshold_{horizon}d"].to_numpy()
    )
    signal_cols.append(col)

merged["consensus_signal"] = merged[signal_cols].apply(
    lambda row: consensus_signal(row.tolist()), axis=1
)

# Use the independently selected 5D model for magnitude, but gate it only by
# the fixed cross-horizon direction consensus. This rule is not optimized on OOS.
merged["consensus_prediction"] = 0.0
up_mask = merged["consensus_signal"] == "UP"
down_mask = merged["consensus_signal"] == "DOWN"
merged.loc[up_mask, "consensus_prediction"] = np.abs(merged.loc[up_mask, "prediction_5d"])
merged.loc[down_mask, "consensus_prediction"] = -np.abs(merged.loc[down_mask, "prediction_5d"])

consensus_diag = signal_metrics(
    merged["actual_5d"].to_numpy(),
    merged["consensus_prediction"].to_numpy(),
    0.01
)
consensus_metrics = evaluate_regression(
    merged["actual_5d"].to_numpy(),
    merged["consensus_prediction"].to_numpy()
)

# ------------------------------------------
# 5. Final untouched test
# ------------------------------------------
train_end_timestamp = pd.Timestamp(TRAIN_END)
final_purge_start = train_end_timestamp - pd.Timedelta(days=PURGE_DAYS + 5)
train = df[df.index < final_purge_start].copy()
test = df[df.index >= train_end_timestamp].copy()
latest_row = df.iloc[-1]
current_regime = get_regime(latest_row)

print("\nSelecting final multi-horizon models using historical data only...")
final_models = {}
for horizon in HORIZONS:
    target_col = f"Target_Return_{horizon}D"
    selected = train_selected_model(train, current_regime, target_col)
    if selected is None:
        raise SystemExit(f"Not enough historical data for final {horizon}D model selection.")
    final_models[horizon] = selected

# Evaluate each horizon independently on the untouched final test.
final_horizon_metrics = {}
final_horizon_diags = {}
for horizon in HORIZONS:
    selected = final_models[horizon]
    target_col = f"Target_Return_{horizon}D"
    preds = selected["model"].predict(test[selected["selected_features"]])
    final_horizon_metrics[horizon] = evaluate_regression(test[target_col].to_numpy(), preds)
    final_horizon_diags[horizon] = signal_metrics(
        test[target_col].to_numpy(), preds, selected["threshold"]
    )
    final_models[horizon]["test_predictions"] = preds

# Final-test consensus, using only the independently selected historical models.
final_consensus = test[["Close"]].copy()
for horizon in HORIZONS:
    selected = final_models[horizon]
    target_col = f"Target_Return_{horizon}D"
    final_consensus[f"prediction_{horizon}d"] = selected["test_predictions"]
    final_consensus[f"threshold_{horizon}d"] = selected["threshold"]
    final_consensus[f"signal_{horizon}d"] = signal_labels(
        selected["test_predictions"], selected["threshold"]
    )
final_consensus["consensus_signal"] = final_consensus[
    [f"signal_{h}d" for h in HORIZONS]
].apply(lambda row: consensus_signal(row.tolist()), axis=1)
final_consensus["consensus_prediction"] = 0.0
up_mask = final_consensus["consensus_signal"] == "UP"
down_mask = final_consensus["consensus_signal"] == "DOWN"
final_consensus.loc[up_mask, "consensus_prediction"] = np.abs(
    final_consensus.loc[up_mask, "prediction_5d"]
)
final_consensus.loc[down_mask, "consensus_prediction"] = -np.abs(
    final_consensus.loc[down_mask, "prediction_5d"]
)

final_consensus_metrics = evaluate_regression(
    test["Target_Return_5D"].to_numpy(),
    final_consensus["consensus_prediction"].to_numpy()
)
final_consensus_diag = signal_metrics(
    test["Target_Return_5D"].to_numpy(),
    final_consensus["consensus_prediction"].to_numpy(),
    0.01
)

zero = np.zeros(len(test))
zero_metrics = evaluate_regression(test["Target_Return_5D"].to_numpy(), zero)
historical_average = train["Target_Return_5D"].mean()
avg = evaluate_regression(
    test["Target_Return_5D"].to_numpy(),
    np.full(len(test), historical_average)
)

# ------------------------------------------
# 6. Current multi-horizon prediction
# ------------------------------------------
latest_features_by_horizon = {
    h: df[final_models[h]["selected_features"]].iloc[-1:]
    for h in HORIZONS
}
current_predictions = {
    h: float(final_models[h]["model"].predict(latest_features_by_horizon[h])[0])
    for h in HORIZONS
}
current_signals = {
    h: signal_labels(
        np.array([current_predictions[h]]), final_models[h]["threshold"]
    )[0]
    for h in HORIZONS
}
current_consensus = consensus_signal(list(current_signals.values()))
predicted_excess = 0.0
if current_consensus == "UP":
    predicted_excess = abs(current_predictions[5])
elif current_consensus == "DOWN":
    predicted_excess = -abs(current_predictions[5])

latest_price = float(df["Close"].iloc[-1])
latest_spy = float(df["SPY_Close"].iloc[-1])
spy_5d = latest_spy / float(df["SPY_Close"].iloc[-6]) - 1 if len(df) >= 6 else 0.0
implied_return = predicted_excess + spy_5d
predicted_price = latest_price * (1 + implied_return)

# Confidence is derived from prior OOS consensus predictions only.
regime_oos = merged[merged.regime == current_regime]
prob_source = regime_oos if len(regime_oos) >= MIN_VALIDATION_SAMPLES else merged
hist_consensus_accuracy = float(
    (prob_source["consensus_signal"] == signal_labels(
        prob_source["actual_5d"].to_numpy(), 0.01
    )).mean()
)
if current_consensus == "HOLD":
    hold_mask = prob_source["consensus_signal"] == "HOLD"
    hist_conf = float(
        (signal_labels(prob_source.loc[hold_mask, "actual_5d"].to_numpy(), 0.01) == "HOLD").mean()
    ) if hold_mask.any() else hist_consensus_accuracy
else:
    active_mask = prob_source["consensus_signal"] == current_consensus
    hist_conf = float(
        (signal_labels(prob_source.loc[active_mask, "actual_5d"].to_numpy(), 0.01) == current_consensus).mean()
    ) if active_mask.any() else hist_consensus_accuracy

error_std = float(np.std(prob_source["actual_5d"].to_numpy() - prob_source["consensus_prediction"].to_numpy()))
pred_strength = abs(predicted_excess) / error_std if error_std > 0 else 0.0
strength_score = float(np.clip(1 - np.exp(-pred_strength), 0, 0.99))
agreement_score = float(sum(
    current_signals[h] == current_consensus for h in HORIZONS
) / len(HORIZONS)) if current_consensus != "HOLD" else float(
    sum(current_signals[h] == "HOLD" for h in HORIZONS) / len(HORIZONS)
)
confidence = float(np.clip(
    0.50 * hist_conf + 0.25 * strength_score + 0.25 * agreement_score,
    0, 0.99
))
level = "HIGH" if confidence >= 0.65 else ("MEDIUM" if confidence >= 0.50 else "LOW")

# ------------------------------------------
# 7. Display
# ------------------------------------------
print()
print("================================")
print("       STOCK PREDICTOR 2.11")
print("================================")
print(f"\nStock: {ticker}")
print(f"Latest trading day: {df.index[-1].date()}")
print(f"Latest closing price: ${latest_price:.2f}")
print("\n--------------------------------")
print("CURRENT MARKET REGIME")
print("--------------------------------")
print(f"Market regime: {current_regime}")
print(f"Volatility regime: {'HIGH VOLATILITY' if latest_row['High_Volatility'] == 1 else ('LOW VOLATILITY' if latest_row['Low_Volatility'] == 1 else 'NORMAL VOLATILITY')}")
print(f"SPY 20D return: {latest_row['SPY_Return_20D']:+.2%}")
print(f"SPY vs 200D MA: {latest_row['SPY_vs_SMA200']:+.2%}")
print(f"VIX: {latest_row['VIX_Close']:.2f}")
print("\n--------------------------------")
print("PREDICTION TARGET")
print("--------------------------------")
print("Horizons: 1D / 3D / 5D / 10D")
print("Target: AAPL excess return versus SPY at each horizon")
print("Architecture: two-stage meaningful-move model at each horizon + fixed cross-horizon consensus")
print("Consensus rule: UP/DOWN only when at least 3 of 4 horizons agree; otherwise HOLD")
print("Meaningful move thresholds tested per horizon: ±0.50%, ±1.00%, ±1.50%, ±2.00%")
print("\n--------------------------------")
print("VERSION 2.11 CHANGES")
print("--------------------------------")
print("Multi-horizon models: 1D / 3D / 5D / 10D")
print("Stage 1: meaningful UP / HOLD / DOWN classification per horizon")
print("Stage 2: conditional magnitude regression per horizon")
print("Cross-horizon consensus: FIXED / NOT LEARNED")
print("Consensus magnitude: independently selected 5D model")
print("Lagged market/technical features: ENABLED")
print(f"Top features used per horizon: up to {TOP_FEATURE_COUNT} / {len(features)}")
print(f"Recency half-life: {DECAY_HALF_LIFE} trading days")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("Walk-forward model selection: STRICT / HISTORICAL-ONLY")
print("Internal validation: HISTORICAL-ONLY / TIME-ORDERED / PURGED")
print("Tradeability filter: DISABLED")
print("\n--------------------------------")
print("STRICT MODEL SELECTION")
print("--------------------------------")
print(f"Current regime: {current_regime}")
for horizon in HORIZONS:
    selected = final_models[horizon]
    v = selected["validation"]
    print(
        f"{horizon:>2}D: {selected['model_name']} [{selected['selection_type']}] | "
        f"Training={selected['training_samples']} | Threshold=±{selected['threshold']:.2%} | "
        f"MAE={v['mae']:.2%} | Direction={v['direction']:.2%} | "
        f"Active Direction={v['active_direction']:.2%} | Coverage={v['coverage']:.2%} | Score={v['score']:.3f}"
    )
print("\n--------------------------------")
print("WALK-FORWARD PERFORMANCE")
print("--------------------------------")
print(f"Consensus 5D OOS MAE: {consensus_metrics['mae']:.2%}")
print(f"Consensus 5D OOS RMSE: {consensus_metrics['rmse']:.2%}")
print(f"Consensus 5D OOS R²: {consensus_metrics['r2']:.4f}")
print(f"Consensus 5D OOS Direction: {consensus_metrics['direction']:.2%}")
print(f"Consensus 5D OOS Signal accuracy (±1% diagnostic): {consensus_diag['signal']:.2%}")
print(f"Consensus 5D OOS coverage: {consensus_diag['coverage']:.2%}")
print(f"Consensus 5D OOS active-direction accuracy: {consensus_diag['active_direction']:.2%}")
print(f"Consensus OOS UP precision: {consensus_diag['up_precision']:.2%}")
print(f"Consensus OOS DOWN precision: {consensus_diag['down_precision']:.2%}")
print("\nPer-horizon OOS performance:")
for horizon in HORIZONS:
    frame = oos_by_horizon[horizon]
    m = evaluate_regression(frame.actual, frame.prediction)
    print(f"  {horizon:>2}D: MAE={m['mae']:.2%} | RMSE={m['rmse']:.2%} | Direction={m['direction']:.2%}")
print("\n--------------------------------")
print("REGIME MODEL HISTORY")
print("--------------------------------")
for horizon in HORIZONS:
    print(f"\n{horizon}D")
    for regime in ["BULL", "SIDEWAYS", "BEAR"]:
        print(f"  {regime}")
        for year, r in regime_results[horizon][regime].items():
            print(
                f"    {year}: {r['model']} | MAE={r['mae']:.2%} | "
                f"Direction={r['direction']:.2%} | Active Direction={r['active_direction']:.2%} | "
                f"Threshold=±{r['threshold']:.2%} | Coverage={r['coverage']:.2%} | "
                f"Selection={r['selection_type']}"
            )
print("\n--------------------------------")
print("BASELINE COMPARISON — 5D EXCESS RETURN")
print("--------------------------------")
print(f"Zero Return Baseline: MAE={zero_metrics['mae']:.2%}, RMSE={zero_metrics['rmse']:.2%}, R²={zero_metrics['r2']:.4f}")
print(f"Historical Average Baseline: expected={historical_average:.2%}, MAE={avg['mae']:.2%}, RMSE={avg['rmse']:.2%}, R²={avg['r2']:.4f}")
print("\n--------------------------------")
print("FINAL UNTOUCHED TEST")
print("--------------------------------")
for horizon in HORIZONS:
    m = final_horizon_metrics[horizon]
    d = final_horizon_diags[horizon]
    print(f"{horizon:>2}D: MAE={m['mae']:.2%} | RMSE={m['rmse']:.2%} | R²={m['r2']:.4f} | Direction={m['direction']:.2%} | Coverage={d['coverage']:.2%} | Active Direction={d['active_direction']:.2%}")
print("\n5D consensus:")
print(f"  MAE: {final_consensus_metrics['mae']:.2%}")
print(f"  RMSE: {final_consensus_metrics['rmse']:.2%}")
print(f"  R²: {final_consensus_metrics['r2']:.4f}")
print(f"  Directional accuracy: {final_consensus_metrics['direction']:.2%}")
print(f"  Coverage: {final_consensus_diag['coverage']:.2%}")
print(f"  Active-direction accuracy: {final_consensus_diag['active_direction']:.2%}")
print(f"  UP precision: {final_consensus_diag['up_precision']:.2%}")
print(f"  DOWN precision: {final_consensus_diag['down_precision']:.2%}")
print("\n--------------------------------")
print("NEXT 5 TRADING DAYS")
print("--------------------------------")
for horizon in HORIZONS:
    print(
        f"{horizon:>2}D: {current_signals[horizon]} | "
        f"Predicted excess return={current_predictions[horizon]:+.2%} | "
        f"Threshold=±{final_models[horizon]['threshold']:.2%}"
    )
print(f"Consensus signal: {current_consensus}")
print(f"Consensus 5D excess return: {predicted_excess:+.2%}")
print(f"SPY 5D momentum proxy: {spy_5d:+.2%}")
print(f"Implied AAPL return: {implied_return:+.2%}")
print(f"Current price: ${latest_price:.2f}")
print(f"Implied price: ${predicted_price:.2f}")
print("\n--------------------------------")
print("CONFIDENCE")
print("--------------------------------")
print(f"Historical consensus {current_consensus} accuracy: {hist_conf:.2%}")
print(f"Prediction strength: {strength_score:.2%}")
print(f"Cross-horizon agreement: {agreement_score:.2%}")
print(f"Confidence: {confidence:.2%}")
print(f"Confidence level: {level}")
print("\n================================")
