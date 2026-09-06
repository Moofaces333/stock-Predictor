import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    GradientBoostingRegressor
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

if TARGET_MODE == "EXCESS_RETURN":
    df["Target_Return"] = (
        df["Raw_Future_Return"]
        - df["SPY_Future_Return"]
    )
elif TARGET_MODE == "ABSOLUTE_RETURN":
    df["Target_Return"] = df["Raw_Future_Return"]
else:
    raise ValueError(
        f"Unsupported TARGET_MODE: {TARGET_MODE}"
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
# 27. MODEL FACTORY
# ==========================================

def create_models():

    return {

        "Linear Regression":

            Pipeline([
                (
                    "scaler",
                    StandardScaler()
                ),
                (
                    "model",
                    LinearRegression()
                )
            ]),

        "Random Forest":

            RandomForestRegressor(
                n_estimators=300,
                min_samples_split=10,
                random_state=42,
                n_jobs=-1
            ),

        "Gradient Boosting":

            GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=3,
                loss="huber",
                random_state=42
            )

    }


# ==========================================
# 28. REGIME FUNCTION
# ==========================================

def get_regime(row):

    if row["Bull_Regime"] == 1:
        return "BULL"

    if row["Bear_Regime"] == 1:
        return "BEAR"

    return "SIDEWAYS"


# ==========================================
# VERSION 2.5
# FEATURE SELECTION + TIME DECAY + ENSEMBLE
# ==========================================

# Version 2.5 keeps Version 2.2's leakage-safe walk-forward framework
# and adds three changes:
#
# 1. Historical-only feature selection using Random Forest importance.
# 2. Recency weighting so newer observations matter more than very old ones.
# 3. A validation-weighted ensemble instead of selecting only one model.
#
# Feature selection, model weighting, and model fitting are all performed
# independently inside each historical training window.

MIN_REGIME_TRAIN_SAMPLES = 250
MIN_TEST_SAMPLES = 20
MIN_VALIDATION_SAMPLES = 50
INTERNAL_VALIDATION_FRACTION = 0.20
PURGE_DAYS = PREDICTION_DAYS

TOP_FEATURE_COUNT = 25
DECAY_HALF_LIFE = 756

# V2.5 model-selection objective
MODEL_SELECTION_WEIGHTS = {
    "mae": 0.50,
    "direction": 0.25,
    "signal": 0.25
}
MIN_MODEL_WEIGHT = 0.05
MAX_MODEL_WEIGHT = 0.70

# ==========================================
# VERSION 2.6 STRATEGY CALIBRATION
# ==========================================
# V2.6 keeps V2.5 regression selection, then calibrates the signal layer
# independently inside each historical training window.
V27_STRATEGY_MODES = [
    "REGRESSION",
    "DIRECTIONAL",
    "SIGNAL_CLASSIFIER"
]
# V2.7.1 targeted signal calibration
V271_DIRECTION_THRESHOLDS = [0.55, 0.60, 0.65, 0.70, 0.75]
V271_SIGNAL_CONFIDENCE_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
V271_REGRESSION_GATE_MULTIPLIERS = [1.00, 1.25, 1.50, 2.00]
V271_COVERAGE_TARGETS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]
V271_MIN_SIGNAL_COVERAGE = 0.20
V271_ACTIVE_DIRECTION_TARGET = 0.50
V271_STRATEGY_WEIGHTS = {
    "direction": 0.60,
    "signal": 0.30,
    "coverage": 0.10
}

# ==========================================
# VERSION 2.8 TRADEABILITY FILTER
# ==========================================
# V2.8 changes the question from "How confident is the model?" to
# "When has this model historically been capable of being right?"
# The filter is calibrated only on historical validation predictions.
V28_TRADEABILITY_THRESHOLDS = [0.50, 0.55, 0.60, 0.65, 0.70]
V28_MIN_GATE_SAMPLES = 40
V28_MIN_GATE_COVERAGE = 0.20
V28_ACTIVE_DIRECTION_TARGET = 0.50
V28_GATE_FEATURES = [
    "predicted_return",
    "prediction_magnitude",
    "model_disagreement",
    "VIX_Close",
    "SPY_Return_20D",
    "SPY_vs_SMA200",
    "Close_vs_SMA50",
    "Close_vs_SMA200",
    "ATR_Percent",
    "Volatility_20D",
    "RSI_14"
]



# ==========================================
# 29. WALK-FORWARD PERIODS
# ==========================================

test_periods = [
    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01")
]


# ==========================================
# 30. HELPERS
# ==========================================

def evaluate_predictions(y_true, predictions):

    mae = mean_absolute_error(y_true, predictions)
    rmse = np.sqrt(mean_squared_error(y_true, predictions))
    r2 = r2_score(y_true, predictions)
    direction = (
        (y_true > 0) == (predictions > 0)
    ).mean()

    return {
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction": direction
    }


def make_sample_weights(data):
    """
    Give recent observations more influence while preserving all
    historical observations.

    The most recent observation receives weight 1.0. The weight of an
    observation 756 rows older is approximately 0.50.
    """

    age = np.arange(len(data) - 1, -1, -1)
    weights = np.exp(
        -np.log(2) * age / DECAY_HALF_LIFE
    )

    return weights


def fit_model(model_name, model, X, y, sample_weights):
    """Fit a model with recency weights."""

    if model_name == "Linear Regression":
        model.fit(
            X,
            y,
            model__sample_weight=sample_weights
        )
    else:
        model.fit(
            X,
            y,
            sample_weight=sample_weights
        )

    return model


def select_features_historical(data):
    """
    Select features using only the supplied historical training data.

    A Random Forest ranks features by importance. The selected feature
    list is then frozen and applied to the internal validation window
    and future OOS test window.
    """

    selector = RandomForestRegressor(
        n_estimators=300,
        min_samples_split=10,
        random_state=42,
        n_jobs=-1
    )

    X = data[features]
    y = data["Target_Return"]
    sample_weights = make_sample_weights(data)

    selector.fit(
        X,
        y,
        sample_weight=sample_weights
    )

    importance = pd.Series(
        selector.feature_importances_,
        index=features
    ).sort_values(ascending=False)

    count = min(TOP_FEATURE_COUNT, len(features))
    selected_features = importance.head(count).index.tolist()

    return selected_features, importance


def build_ensemble_models(data, selected_features, scores):
    """Fit all base models and create validation-weighted ensemble."""

    models = create_models()
    sample_weights = make_sample_weights(data)

    fitted_models = {}

    # Convert validation MAE into inverse-error weights.
    raw_weights = {
        name: 1.0 / max(values["mae"], 1e-8)
        for name, values in scores.items()
    }

    total = sum(raw_weights.values())
    weights = {
        name: raw_weights[name] / total
        for name in raw_weights
    }

    # Keep a single model from completely dominating the ensemble.
    weights = {
        name: min(MAX_MODEL_WEIGHT, max(MIN_MODEL_WEIGHT, weight))
        for name, weight in weights.items()
    }

    total = sum(weights.values())
    weights = {
        name: weight / total
        for name, weight in weights.items()
    }

    for model_name, model in models.items():
        fitted_models[model_name] = fit_model(
            model_name,
            model,
            data[selected_features],
            data["Target_Return"],
            sample_weights
        )

    return fitted_models, weights


class WeightedEnsemble:

    def __init__(self, models, weights, selected_features):
        self.models = models
        self.weights = weights
        self.selected_features = selected_features

    def predict(self, X):

        predictions = np.zeros(len(X))

        for model_name, model in self.models.items():
            predictions += (
                self.weights[model_name]
                * model.predict(X[self.selected_features])
            )

        return predictions


def evaluate_signal_accuracy(y_true, predictions, up_threshold=UP_THRESHOLD, down_threshold=DOWN_THRESHOLD):
    """Return UP/HOLD/DOWN classification accuracy for predictions."""

    actual = np.where(
        y_true > up_threshold,
        "UP",
        np.where(y_true < down_threshold, "DOWN", "HOLD")
    )

    predicted = np.where(
        predictions > up_threshold,
        "UP",
        np.where(predictions < down_threshold, "DOWN", "HOLD")
    )

    return (actual == predicted).mean()


def make_directional_model():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ])


def fit_directional_model(data, selected_features):
    model = make_directional_model()
    y = (data["Target_Return"] > 0).astype(int)
    model.fit(
        data[selected_features],
        y,
        model__sample_weight=make_sample_weights(data)
    )
    return model


def make_signal_classifier():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ])


def fit_signal_classifier(data, selected_features, threshold):
    labels = np.where(
        data["Target_Return"] >= threshold,
        2,
        np.where(data["Target_Return"] <= -threshold, 0, 1)
    )

    # A three-class classifier requires all three classes in training.
    if len(np.unique(labels)) < 3:
        return None

    model = make_signal_classifier()
    model.fit(
        data[selected_features],
        labels,
        model__sample_weight=make_sample_weights(data)
    )
    return model


def directional_signals(model, X, confidence_threshold):
    probabilities = model.predict_proba(X)[:, 1]
    return np.where(
        probabilities >= confidence_threshold,
        "UP",
        np.where(
            probabilities <= 1 - confidence_threshold,
            "DOWN",
            "HOLD"
        )
    )


def signal_classifier_signals(model, X, confidence_threshold):
    probabilities = model.predict_proba(X)
    classes = model.named_steps["model"].classes_
    best_indices = probabilities.argmax(axis=1)
    best_probabilities = probabilities[np.arange(len(X)), best_indices]

    labels = []
    for class_index, probability in zip(best_indices, best_probabilities):
        if probability < confidence_threshold:
            labels.append("HOLD")
        else:
            class_value = classes[class_index]
            labels.append({0: "DOWN", 1: "HOLD", 2: "UP"}[int(class_value)])

    return np.array(labels)


def signal_metrics(y_true, predicted_signals):
    actual_signals = np.where(
        y_true >= 0,
        "UP",
        "DOWN"
    )
    # For signal accuracy, values inside the dead zone are HOLD.
    # The caller supplies the actual labels when thresholding is required.
    coverage = np.mean(predicted_signals != "HOLD")
    active = predicted_signals != "HOLD"
    if active.any():
        active_direction = np.mean(
            actual_signals[active] == predicted_signals[active]
        )
    else:
        active_direction = 0.0
    return coverage, active_direction


def apply_consensus_signal(predicted_signal, regression_prediction, regression_threshold):
    """Require classifier and regression agreement before taking a position."""
    if predicted_signal == "UP" and regression_prediction >= regression_threshold:
        return "UP"
    if predicted_signal == "DOWN" and regression_prediction <= -regression_threshold:
        return "DOWN"
    return "HOLD"


def build_tradeability_features(data, regression_predictions, base_predictions=None):
    """Build causal context features for the V2.8 tradeability gate."""
    out = pd.DataFrame(index=data.index)
    out["predicted_return"] = np.asarray(regression_predictions)
    out["prediction_magnitude"] = np.abs(out["predicted_return"])

    if base_predictions is None:
        out["model_disagreement"] = 0.0
    else:
        base_predictions = np.asarray(base_predictions)
        if base_predictions.ndim == 1:
            out["model_disagreement"] = 0.0
        else:
            out["model_disagreement"] = base_predictions.std(axis=1)

    for column in V28_GATE_FEATURES:
        if column in out.columns:
            continue
        if column in data.columns:
            out[column] = data[column].to_numpy()
        else:
            out[column] = 0.0

    return out[V28_GATE_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def fit_tradeability_gate(X_train, y_train):
    """Fit a conservative historical-only classifier for trade success."""
    if len(X_train) < V28_MIN_GATE_SAMPLES or len(np.unique(y_train)) < 2:
        return None

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(
            n_estimators=250,
            min_samples_leaf=8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X_train, y_train)
    return model


def tradeability_probability(model, X):
    if model is None:
        return np.ones(len(X))
    probabilities = model.predict_proba(X)
    classes = model.named_steps["model"].classes_
    if 1 in classes:
        return probabilities[:, list(classes).index(1)]
    return np.zeros(len(X))


def apply_tradeability_gate(base_signals, gate_probabilities, threshold):
    """Abstain from active signals whose historical tradeability is weak."""
    base_signals = np.asarray(base_signals)
    gate_probabilities = np.asarray(gate_probabilities)
    return np.where(
        (base_signals != "HOLD") & (gate_probabilities >= threshold),
        base_signals,
        "HOLD"
    )


def calibrate_tradeability_gate(
    internal_validation,
    regression_predictions,
    base_predictions,
    selected_threshold
):
    """
    V2.8 nested historical-only tradeability calibration.

    The regression/base-model predictions are generated from data strictly
    before internal_validation. The validation block is then split again so
    gate parameters are chosen on a later historical segment, never on OOS.
    """
    active = (
        (np.asarray(regression_predictions) >= selected_threshold)
        | (np.asarray(regression_predictions) <= -selected_threshold)
    )
    if active.sum() < V28_MIN_GATE_SAMPLES * 2:
        return {
            "enabled": False,
            "threshold": None,
            "model": None,
            "calibration_source": "FALLBACK_INSUFFICIENT_HISTORY"
        }

    X_all = build_tradeability_features(
        internal_validation, regression_predictions, base_predictions
    )

    # Success means the active regression prediction chose the correct
    # direction. The gate is deliberately about *tradeability*, not about
    # repeating the return threshold decision.
    actual_returns = internal_validation["Target_Return"].to_numpy()
    y_success = (
        ((regression_predictions >= selected_threshold) & (actual_returns > 0))
        |
        ((regression_predictions <= -selected_threshold) & (actual_returns < 0))
    ).astype(int)

    active_idx = np.flatnonzero(active)
    split = int(len(active_idx) * 0.60)
    train_idx = active_idx[:split]
    val_idx = active_idx[split:]

    if len(train_idx) < V28_MIN_GATE_SAMPLES or len(val_idx) < V28_MIN_GATE_SAMPLES:
        return {
            "enabled": False,
            "threshold": None,
            "model": None,
            "calibration_source": "FALLBACK_INSUFFICIENT_HISTORY"
        }

    gate = fit_tradeability_gate(
        X_all.iloc[train_idx],
        y_success[train_idx]
    )
    if gate is None:
        return {
            "enabled": False,
            "threshold": None,
            "model": None,
            "calibration_source": "FALLBACK_GATE_FIT_FAILED"
        }

    validation_probabilities = tradeability_probability(
        gate, X_all.iloc[val_idx]
    )
    validation_base_signals = np.where(
        regression_predictions[val_idx] >= selected_threshold, "UP",
        np.where(regression_predictions[val_idx] <= -selected_threshold, "DOWN", "HOLD")
    )
    actual_signals = np.where(
        internal_validation["Target_Return"].to_numpy()[val_idx] >= selected_threshold, "UP",
        np.where(internal_validation["Target_Return"].to_numpy()[val_idx] <= -selected_threshold, "DOWN", "HOLD")
    )

    candidates = []
    for threshold in V28_TRADEABILITY_THRESHOLDS:
        filtered = apply_tradeability_gate(
            validation_base_signals, validation_probabilities, threshold
        )
        coverage = float(np.mean(filtered != "HOLD"))
        active_filtered = filtered != "HOLD"
        direction = (
            float(np.mean(actual_signals[active_filtered] == filtered[active_filtered]))
            if active_filtered.any() else 0.0
        )
        signal_accuracy = float(np.mean(actual_signals == filtered))
        score = 0.60 * direction + 0.30 * signal_accuracy + 0.10 * coverage
        if coverage < V28_MIN_GATE_COVERAGE:
            score *= 0.25
        candidates.append({
            "threshold": threshold,
            "coverage": coverage,
            "direction": direction,
            "signal": signal_accuracy,
            "score": score
        })

    target_hits = [
        c for c in candidates
        if c["coverage"] >= V28_MIN_GATE_COVERAGE
        and c["direction"] >= V28_ACTIVE_DIRECTION_TARGET
    ]
    eligible = [c for c in candidates if c["coverage"] >= V28_MIN_GATE_COVERAGE]
    pool = target_hits if target_hits else (eligible if eligible else candidates)
    best = max(pool, key=lambda c: (c["direction"], c["signal"], c["score"], -c["threshold"]))

    # Refit only after the threshold has been chosen.
    final_gate = fit_tradeability_gate(X_all.iloc[active_idx], y_success[active_idx])
    if final_gate is None:
        return {
            "enabled": False,
            "threshold": None,
            "model": None,
            "calibration_source": "FALLBACK_FINAL_GATE_FIT_FAILED"
        }

    return {
        "enabled": True,
        "threshold": best["threshold"],
        "model": final_gate,
        "coverage": best["coverage"],
        "direction": best["direction"],
        "signal": best["signal"],
        "score": best["score"],
        "calibration_source": "HISTORICAL_ONLY_NESTED"
    }


def evaluate_strategy(actual_signals, predicted_signals):
    coverage = float(np.mean(predicted_signals != "HOLD"))
    signal_accuracy = float(np.mean(actual_signals == predicted_signals))
    active = predicted_signals != "HOLD"
    if active.any():
        active_direction = float(
            np.mean(actual_signals[active] == predicted_signals[active])
        )
    else:
        active_direction = 0.0

    # V2.7.1 treats active-direction accuracy as the primary objective.
    # Coverage is a constraint so the calibration cannot "win" simply by
    # taking almost every sample or by abstaining on nearly everything.
    score = (
        V271_STRATEGY_WEIGHTS["direction"] * active_direction
        + V271_STRATEGY_WEIGHTS["signal"] * signal_accuracy
        + V271_STRATEGY_WEIGHTS["coverage"] * coverage
    )

    if coverage < V271_MIN_SIGNAL_COVERAGE:
        score *= 0.25

    # Assign each candidate to the smallest useful coverage target that can
    # contain it. This lets us report performance at approximately
    # 20/30/40/50/60/70% coverage without using OOS data.
    eligible_targets = [
        target for target in V271_COVERAGE_TARGETS
        if coverage <= target
    ]
    coverage_target = min(eligible_targets) if eligible_targets else max(V271_COVERAGE_TARGETS)

    return {
        "signal": signal_accuracy,
        "direction": active_direction,
        "coverage": coverage,
        "coverage_target": coverage_target,
        "score": float(score)
    }


def _candidate_rank(item):
    """V2.7.1 ranking: active direction first, then signal quality."""
    return (
        item["direction"],
        item["signal"],
        item["score"],
        -abs(item["coverage"] - item["coverage_target"])
    )


def calibrate_strategy(data, selected_model_name, selected_threshold, selected_features):
    """
    V2.7.1 targeted historical-only signal calibration.

    Main goals:
      1. Test stricter classifier confidence thresholds.
      2. Test stronger regression magnitude gates.
      3. Evaluate discrete coverage bands from 20% through 70%.
      4. Select primarily by active-direction accuracy, with coverage as a
         practical constraint and signal accuracy as a secondary criterion.

    No OOS data is used for calibration.
    """
    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(len(data) * INTERNAL_VALIDATION_FRACTION)
    )
    split_point = len(data) - validation_size - PURGE_DAYS
    if split_point < MIN_REGIME_TRAIN_SAMPLES // 2:
        return {
            "mode": "REGRESSION",
            "confidence_threshold": None,
            "regression_multiplier": 1.0,
            "effective_threshold": selected_threshold,
            "coverage": None,
            "score": None,
            "signal": None,
            "direction": None,
            "coverage_target": None,
            "signal_model": None,
            "calibration_source": "FALLBACK"
        }

    internal_train = data.iloc[:split_point].copy()
    internal_validation = data.iloc[split_point + PURGE_DAYS:].copy()
    calibrated_features, _ = select_features_historical(internal_train)

    if selected_model_name == "Ensemble":
        base_models = create_models()
        fitted_models = {}
        calibration_weights = {name: 1.0 / len(base_models) for name in base_models}
        sample_weights = make_sample_weights(internal_train)
        for model_name, model in base_models.items():
            fitted_models[model_name] = fit_model(
                model_name, model, internal_train[calibrated_features],
                internal_train["Target_Return"], sample_weights
            )
        regression_model = WeightedEnsemble(
            fitted_models, calibration_weights, calibrated_features
        )
    else:
        regression_model = fit_selected_candidate(
            internal_train, selected_model_name, calibrated_features, {}
        )

    regression_predictions = regression_model.predict(
        internal_validation[calibrated_features]
    )

    actual_signal = np.where(
        internal_validation["Target_Return"] >= selected_threshold, "UP",
        np.where(internal_validation["Target_Return"] <= -selected_threshold, "DOWN", "HOLD")
    )

    candidates = []

    # 1. Regression-only candidates at stricter magnitude gates.
    for multiplier in V271_REGRESSION_GATE_MULTIPLIERS:
        effective_threshold = selected_threshold * multiplier
        regression_signal = np.where(
            regression_predictions >= effective_threshold, "UP",
            np.where(regression_predictions <= -effective_threshold, "DOWN", "HOLD")
        )
        metrics = evaluate_strategy(actual_signal, regression_signal)
        candidates.append({
            "mode": "REGRESSION",
            "confidence_threshold": effective_threshold,
            "regression_multiplier": multiplier,
            "effective_threshold": effective_threshold,
            "consensus": False,
            **metrics,
            "signal_model": None
        })

    directional_model = fit_directional_model(internal_train, calibrated_features)
    if directional_model is not None:
        for confidence_threshold in V271_DIRECTION_THRESHOLDS:
            raw = directional_signals(
                directional_model,
                internal_validation[calibrated_features],
                confidence_threshold
            )
            for multiplier in V271_REGRESSION_GATE_MULTIPLIERS:
                effective_threshold = selected_threshold * multiplier
                predicted = np.array([
                    apply_consensus_signal(sig, pred, effective_threshold)
                    for sig, pred in zip(raw, regression_predictions)
                ])
                metrics = evaluate_strategy(actual_signal, predicted)
                candidates.append({
                    "mode": "DIRECTIONAL",
                    "confidence_threshold": confidence_threshold,
                    "regression_multiplier": multiplier,
                    "effective_threshold": effective_threshold,
                    "consensus": True,
                    **metrics,
                    "signal_model": directional_model
                })

    signal_model = fit_signal_classifier(
        internal_train, calibrated_features, selected_threshold
    )
    if signal_model is not None:
        for confidence_threshold in V271_SIGNAL_CONFIDENCE_THRESHOLDS:
            raw = signal_classifier_signals(
                signal_model,
                internal_validation[calibrated_features],
                confidence_threshold
            )
            for multiplier in V271_REGRESSION_GATE_MULTIPLIERS:
                effective_threshold = selected_threshold * multiplier
                predicted = np.array([
                    apply_consensus_signal(sig, pred, effective_threshold)
                    for sig, pred in zip(raw, regression_predictions)
                ])
                metrics = evaluate_strategy(actual_signal, predicted)
                candidates.append({
                    "mode": "SIGNAL_CLASSIFIER",
                    "confidence_threshold": confidence_threshold,
                    "regression_multiplier": multiplier,
                    "effective_threshold": effective_threshold,
                    "consensus": True,
                    **metrics,
                    "signal_model": signal_model
                })

    # Prefer candidates that reach the 50% active-direction target when the
    # historical validation window contains such an edge. Otherwise select
    # the strongest achievable active-direction result subject to >=20%
    # coverage. This directly tests the V2.7.1 research question.
    eligible = [
        c for c in candidates
        if c["coverage"] >= V271_MIN_SIGNAL_COVERAGE
    ]
    target_hits = [
        c for c in eligible
        if c["direction"] >= V271_ACTIVE_DIRECTION_TARGET
    ]

    pool = target_hits if target_hits else eligible
    if not pool:
        pool = candidates

    best = max(pool, key=_candidate_rank)

    # V2.8: learn when the selected model is historically tradeable.
    # Use the already causal regression predictions from internal validation.
    base_prediction_matrix = np.column_stack([
        validation_model.predict(internal_validation[calibrated_features])
        for validation_model in fitted_models.values()
    ]) if False else None

    base_prediction_matrix = []
    for model_name, base_model in create_models().items():
        fit_model(
            model_name,
            base_model,
            internal_train[calibrated_features],
            internal_train["Target_Return"],
            make_sample_weights(internal_train)
        )
        base_prediction_matrix.append(
            base_model.predict(internal_validation[calibrated_features])
        )
    base_prediction_matrix = np.column_stack(base_prediction_matrix)

    tradeability = calibrate_tradeability_gate(
        internal_validation,
        regression_predictions,
        base_prediction_matrix,
        selected_threshold
    )

    if best["mode"] == "DIRECTIONAL":
        fitted_signal_model = fit_directional_model(data, selected_features)
    elif best["mode"] == "SIGNAL_CLASSIFIER":
        fitted_signal_model = fit_signal_classifier(data, selected_features, selected_threshold)
        if fitted_signal_model is None:
            best = candidates[0]
            fitted_signal_model = None
    else:
        fitted_signal_model = None

    return {
        **best,
        "signal_model": fitted_signal_model,
        "calibration_source": "HISTORICAL_ONLY",
        "tradeability_enabled": tradeability.get("enabled", False),
        "tradeability_threshold": tradeability.get("threshold"),
        "tradeability_model": tradeability.get("model"),
        "tradeability_coverage": tradeability.get("coverage"),
        "tradeability_direction": tradeability.get("direction"),
        "tradeability_signal": tradeability.get("signal"),
        "tradeability_score": tradeability.get("score"),
        "tradeability_calibration_source": tradeability.get("calibration_source")
    }

def add_signal_metrics(y_true, predictions, scores):
    """Add signal accuracy to an existing model-score dictionary."""

    for model_name, values in scores.items():
        values["signal"] = evaluate_signal_accuracy(
            y_true,
            predictions[model_name]
        )


def calculate_composite_scores(scores):
    """
    Convert MAE, directional accuracy, and signal accuracy into a
    leakage-safe composite score. Lower MAE is better; higher direction
    and signal accuracy are better.
    """

    model_names = list(scores.keys())
    maes = np.array([scores[name]["mae"] for name in model_names], dtype=float)
    directions = np.array([scores[name]["direction"] for name in model_names], dtype=float)
    signals = np.array([scores[name]["signal"] for name in model_names], dtype=float)

    if np.ptp(maes) > 0:
        mae_component = 1 - (maes - maes.min()) / np.ptp(maes)
    else:
        mae_component = np.ones(len(model_names))

    # Direction and signal are kept on their natural 0-1 scale.
    direction_component = directions
    signal_component = signals

    composite = (
        MODEL_SELECTION_WEIGHTS["mae"] * mae_component
        + MODEL_SELECTION_WEIGHTS["direction"] * direction_component
        + MODEL_SELECTION_WEIGHTS["signal"] * signal_component
    )

    return {
        name: float(composite[i])
        for i, name in enumerate(model_names)
    }



# ==========================================
# 30A. HISTORICAL-ONLY SIGNAL THRESHOLD
# ==========================================

V25_THRESHOLDS = [0.005, 0.0075, 0.0100, 0.0125, 0.0150]


def find_best_threshold(y_true, predictions):
    """Select the signal threshold using internal historical validation only."""
    best = None

    for threshold in V25_THRESHOLDS:
        signal_accuracy = evaluate_signal_accuracy(
            y_true,
            predictions,
            up_threshold=threshold,
            down_threshold=-threshold
        )

        candidate = (
            signal_accuracy,
            threshold
        )

        if best is None or candidate > best["rank"]:
            best = {
                "threshold": threshold,
                "signal": signal_accuracy,
                "rank": candidate
            }

    return best


def calculate_joint_scores(scores):
    """Score model candidates using normalized MAE, direction, and signal."""
    names = list(scores.keys())

    maes = np.array([scores[name]["mae"] for name in names], dtype=float)
    directions = np.array([scores[name]["direction"] for name in names], dtype=float)
    signals = np.array([scores[name]["signal"] for name in names], dtype=float)

    if np.ptp(maes) > 0:
        mae_component = 1 - (maes - maes.min()) / np.ptp(maes)
    else:
        mae_component = np.ones(len(names))

    if np.ptp(directions) > 0:
        direction_component = (
            directions - directions.min()
        ) / np.ptp(directions)
    else:
        direction_component = np.ones(len(names))

    if np.ptp(signals) > 0:
        signal_component = (
            signals - signals.min()
        ) / np.ptp(signals)
    else:
        signal_component = np.ones(len(names))

    composite = (
        MODEL_SELECTION_WEIGHTS["mae"] * mae_component
        + MODEL_SELECTION_WEIGHTS["direction"] * direction_component
        + MODEL_SELECTION_WEIGHTS["signal"] * signal_component
    )

    return {
        name: float(composite[i])
        for i, name in enumerate(names)
    }


def select_model_and_threshold(data, regime_name=None, verbose=False):
    """
    Select model + signal threshold from a historical time-series split.

    The validation window is separated from the fitting window by a
    PREDICTION_DAYS purge. Neither the OOS test period nor future data
    is used in this decision.
    """
    if regime_name is not None:
        selection_data = data[
            data.apply(get_regime, axis=1) == regime_name
        ].copy()
    else:
        selection_data = data.copy()

    if len(selection_data) < MIN_REGIME_TRAIN_SAMPLES:
        return None, UP_THRESHOLD, {}, {}, None, "GLOBAL_FALLBACK"

    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(len(selection_data) * INTERNAL_VALIDATION_FRACTION)
    )

    split_point = len(selection_data) - validation_size - PURGE_DAYS

    if split_point < MIN_REGIME_TRAIN_SAMPLES // 2:
        return None, UP_THRESHOLD, {}, {}, None, "GLOBAL_FALLBACK"

    internal_train = selection_data.iloc[:split_point]
    internal_validation = selection_data.iloc[
        split_point + PURGE_DAYS:
    ]

    selected_features, _ = select_features_historical(internal_train)

    X_train = internal_train[selected_features]
    y_train = internal_train["Target_Return"]
    X_val = internal_validation[selected_features]
    y_val = internal_validation["Target_Return"]

    train_weights = make_sample_weights(internal_train)

    scores = {}
    validation_predictions = {}

    for model_name, model in create_models().items():
        fit_model(
            model_name,
            model,
            X_train,
            y_train,
            train_weights
        )

        predictions = model.predict(X_val)
        validation_predictions[model_name] = predictions

        threshold_results = []
        for threshold in V25_THRESHOLDS:
            signal = evaluate_signal_accuracy(
                y_val,
                predictions,
                up_threshold=threshold,
                down_threshold=-threshold
            )
            threshold_results.append((threshold, signal))

        best_threshold, best_signal = max(
            threshold_results,
            key=lambda item: (item[1], -item[0])
        )

        metrics = evaluate_predictions(y_val, predictions)
        metrics["signal"] = best_signal
        metrics["threshold"] = best_threshold
        scores[model_name] = metrics

    # Preserve V2.3/V2.4 validation-weighted ensemble as a candidate.
    raw_weights = {
        name: 1.0 / max(values["mae"], 1e-8)
        for name, values in scores.items()
    }
    total = sum(raw_weights.values())
    weights = {
        name: raw_weights[name] / total
        for name in raw_weights
    }
    weights = {
        name: min(MAX_MODEL_WEIGHT, max(MIN_MODEL_WEIGHT, weight))
        for name, weight in weights.items()
    }
    total = sum(weights.values())
    weights = {
        name: weight / total
        for name, weight in weights.items()
    }

    ensemble_prediction = np.zeros(len(y_val))
    for model_name, weight in weights.items():
        ensemble_prediction += (
            weight * validation_predictions[model_name]
        )

    ensemble_threshold_results = []
    for threshold in V25_THRESHOLDS:
        signal = evaluate_signal_accuracy(
            y_val,
            ensemble_prediction,
            up_threshold=threshold,
            down_threshold=-threshold
        )
        ensemble_threshold_results.append((threshold, signal))

    ensemble_threshold, ensemble_signal = max(
        ensemble_threshold_results,
        key=lambda item: (item[1], -item[0])
    )

    ensemble_metrics = evaluate_predictions(
        y_val,
        ensemble_prediction
    )
    ensemble_metrics["signal"] = ensemble_signal
    ensemble_metrics["threshold"] = ensemble_threshold

    scores["Ensemble"] = ensemble_metrics
    validation_predictions["Ensemble"] = ensemble_prediction

    composite_scores = calculate_joint_scores(scores)
    best_model_name = max(
        composite_scores,
        key=composite_scores.get
    )
    selected_threshold = scores[best_model_name]["threshold"]

    if verbose:
        scope_name = regime_name if regime_name else "GLOBAL"
        print(
            f"  Internal validation for {scope_name}: "
            f"{len(internal_train)} train / "
            f"{len(internal_validation)} validation"
        )
        print(
            f"    Selected features: "
            f"{len(selected_features)} / {len(features)}"
        )
        for model_name, values in scores.items():
            print(
                f"    {model_name}: "
                f"MAE={values['mae']:.2%}, "
                f"Direction={values['direction']:.2%}, "
                f"Signal={values['signal']:.2%}, "
                f"Threshold=±{values['threshold']:.2%}, "
                f"Score={composite_scores[model_name]:.3f}"
            )
        print(
            f"    Selected: {best_model_name} "
            f"at ±{selected_threshold:.2%}"
        )

    return (
        best_model_name,
        selected_threshold,
        scores,
        weights,
        composite_scores,
        "REGIME_MODEL"
    )


def fit_selected_candidate(data, model_name, selected_features, validation_scores):
    """Fit the selected V2.5 candidate on all permitted historical data."""

    sample_weights = make_sample_weights(data)

    if model_name != "Ensemble":
        model = create_models()[model_name]
        fit_model(
            model_name,
            model,
            data[selected_features],
            data["Target_Return"],
            sample_weights
        )
        return model

    fitted_models, weights = build_ensemble_models(
        data,
        selected_features,
        {name: values for name, values in validation_scores.items() if name != "Ensemble"}
    )
    return WeightedEnsemble(fitted_models, weights, selected_features)


def train_selected_model(train_data, regime_name):
    """Select and fit a model + frozen signal threshold using history only."""

    regime_train = train_data[
        train_data.apply(get_regime, axis=1) == regime_name
    ].copy()

    (
        selected_model_name,
        selected_threshold,
        regime_scores,
        validation_weights,
        composite_scores,
        selection_type
    ) = select_model_and_threshold(
        train_data,
        regime_name=regime_name,
        verbose=False
    )

    if selected_model_name is not None:
        final_features, _ = select_features_historical(regime_train)

        model = fit_selected_candidate(
            regime_train,
            selected_model_name,
            final_features,
            regime_scores
        )

        strategy = calibrate_strategy(
            regime_train,
            selected_model_name,
            selected_threshold,
            final_features
        )

        if hasattr(model, "models"):
            tradeability_base_models = model.models
        else:
            tradeability_base_models = create_models()
            history_weights = make_sample_weights(regime_train)
            for base_name, base_model in tradeability_base_models.items():
                fit_model(
                    base_name,
                    base_model,
                    regime_train[final_features],
                    regime_train["Target_Return"],
                    history_weights
                )

        return {
            "model": model,
            "tradeability_base_models": tradeability_base_models,
            "model_name": selected_model_name,
            "threshold": selected_threshold,
            "scores": regime_scores,
            "training_samples": len(regime_train),
            "selection_type": selection_type,
            "selected_features": final_features,
            "weights": validation_weights,
            "composite_scores": composite_scores,
            "strategy_mode": strategy["mode"],
            "strategy_threshold": strategy["confidence_threshold"],
            "strategy_regression_multiplier": strategy.get("regression_multiplier", 1.0),
            "strategy_effective_threshold": strategy.get("effective_threshold", selected_threshold),
            "strategy_score": strategy["score"],
            "strategy_signal_accuracy": strategy["signal"],
            "strategy_direction": strategy["direction"],
            "strategy_coverage": strategy["coverage"],
            "strategy_coverage_target": strategy.get("coverage_target"),
            "strategy_consensus": strategy.get("consensus", False),
            "signal_model": strategy["signal_model"],
            "calibration_source": strategy["calibration_source"],
            "tradeability_enabled": strategy.get("tradeability_enabled", False),
            "tradeability_threshold": strategy.get("tradeability_threshold"),
            "tradeability_model": strategy.get("tradeability_model"),
            "tradeability_coverage": strategy.get("tradeability_coverage"),
            "tradeability_direction": strategy.get("tradeability_direction"),
            "tradeability_signal": strategy.get("tradeability_signal"),
            "tradeability_score": strategy.get("tradeability_score"),
            "tradeability_calibration_source": strategy.get("tradeability_calibration_source")
        }

    (
        global_model_name,
        global_threshold,
        global_scores,
        global_weights,
        global_composite_scores,
        _
    ) = select_model_and_threshold(
        train_data,
        regime_name=None,
        verbose=False
    )

    global_features, _ = select_features_historical(train_data)

    model = fit_selected_candidate(
        train_data,
        global_model_name,
        global_features,
        global_scores
    )

    strategy = calibrate_strategy(
        train_data,
        global_model_name,
        global_threshold,
        global_features
    )

    if hasattr(model, "models"):
        tradeability_base_models = model.models
    else:
        tradeability_base_models = create_models()
        history_weights = make_sample_weights(train_data)
        for base_name, base_model in tradeability_base_models.items():
            fit_model(
                base_name,
                base_model,
                train_data[global_features],
                train_data["Target_Return"],
                history_weights
            )

    return {
        "model": model,
        "tradeability_base_models": tradeability_base_models,
        "model_name": global_model_name,
        "threshold": global_threshold,
        "scores": global_scores,
        "training_samples": len(train_data),
        "selection_type": "GLOBAL_FALLBACK",
        "selected_features": global_features,
        "weights": global_weights,
        "composite_scores": global_composite_scores,
        "strategy_mode": strategy["mode"],
        "strategy_threshold": strategy["confidence_threshold"],
        "strategy_score": strategy["score"],
        "strategy_signal_accuracy": strategy["signal"],
        "strategy_direction": strategy["direction"],
        "strategy_coverage": strategy["coverage"],
        "strategy_coverage_target": strategy.get("coverage_target"),
        "strategy_consensus": strategy.get("consensus", False),
        "signal_model": strategy["signal_model"],
        "calibration_source": strategy["calibration_source"],
        "tradeability_enabled": strategy.get("tradeability_enabled", False),
        "tradeability_threshold": strategy.get("tradeability_threshold"),
        "tradeability_model": strategy.get("tradeability_model"),
        "tradeability_coverage": strategy.get("tradeability_coverage"),
        "tradeability_direction": strategy.get("tradeability_direction"),
        "tradeability_signal": strategy.get("tradeability_signal"),
        "tradeability_score": strategy.get("tradeability_score"),
        "tradeability_calibration_source": strategy.get("tradeability_calibration_source")
    }


def get_tradeability_disagreement(row, selected):
    """Compute current model disagreement from models fit only on history."""
    models = selected.get("tradeability_base_models")
    if not models:
        return 0.0
    values = []
    for model in models.values():
        values.append(
            model.predict(row[selected["selected_features"]])[0]
        )
    return float(np.std(values)) if values else 0.0


def apply_strategy_signal(prediction, row, selected):
    """Apply V2.7.1 strategy first, then the V2.8 tradeability gate."""
    mode = selected["strategy_mode"]
    strategy_threshold = selected["strategy_threshold"]

    if mode == "DIRECTIONAL" and selected["signal_model"] is not None:
        raw = directional_signals(
            selected["signal_model"], row[selected["selected_features"]], strategy_threshold
        )[0]
        if selected.get("consensus", True):
            base_signal = apply_consensus_signal(
                raw, prediction, selected.get("strategy_effective_threshold", selected["threshold"])
            )
        else:
            base_signal = raw
    elif mode == "SIGNAL_CLASSIFIER" and selected["signal_model"] is not None:
        raw = signal_classifier_signals(
            selected["signal_model"], row[selected["selected_features"]], strategy_threshold
        )[0]
        base_signal = apply_consensus_signal(
            raw, prediction, selected.get("strategy_effective_threshold", selected["threshold"])
        )
    else:
        threshold = selected.get("strategy_effective_threshold", selected["threshold"])
        if prediction >= threshold:
            base_signal = "UP"
        elif prediction <= -threshold:
            base_signal = "DOWN"
        else:
            base_signal = "HOLD"

    if not selected.get("tradeability_enabled", False) or base_signal == "HOLD":
        return base_signal

    gate_model = selected.get("tradeability_model")
    gate_threshold = selected.get("tradeability_threshold")
    if gate_model is None or gate_threshold is None:
        return base_signal

    # The gate uses the same historical feature definition as calibration.
    # It sees the frozen model prediction and current market context only.
    disagreement = get_tradeability_disagreement(row, selected)
    X_gate = build_tradeability_features(
        row,
        np.array([prediction]),
        np.array([[
            prediction - disagreement,
            prediction,
            prediction + disagreement
        ]])
    )
    probability = tradeability_probability(gate_model, X_gate)[0]

    return base_signal if probability >= gate_threshold else "HOLD"


# ==========================================
# 31. STRICT REGIME-AWARE WALK-FORWARD
# ==========================================

print()
print("Running strict regime-aware walk-forward validation...")
print()

all_oos_predictions = []
regime_results = {
    "BULL": {},
    "SIDEWAYS": {},
    "BEAR": {}
}

for test_start, test_end in test_periods:

    # Purge the final PREDICTION_DAYS rows before the test period.
    # Their Target_Return targets would otherwise extend into the test
    # period, creating target leakage.
    test_start_timestamp = pd.Timestamp(test_start)
    purge_start = test_start_timestamp - pd.Timedelta(days=PURGE_DAYS + 5)

    train = df[df.index < purge_start].copy()
    test = df[
        (df.index >= test_start_timestamp)
        & (df.index < test_end)
    ].copy()

    print(f"Testing period {test_start[:4]}...")
    print(
        f"  Purged training window: "
        f"{PURGE_DAYS} target days before test start"
    )

    if train.empty or test.empty:
        print("  Skipped: insufficient data")
        print()
        continue

    for regime in ["BULL", "SIDEWAYS", "BEAR"]:

        test_regime = test[
            test.apply(get_regime, axis=1) == regime
        ]

        if len(test_regime) < MIN_TEST_SAMPLES:
            continue

        selected = train_selected_model(
            train,
            regime
        )

        prediction_data = test_regime

        predictions = selected["model"].predict(
            prediction_data[selected["selected_features"]]
        )

        metrics = evaluate_predictions(
            prediction_data["Target_Return"],
            predictions
        )

        print(
            f"  {regime}: "
            f"{selected['model_name']} "
            f"[{selected['selection_type']}] "
            f"(MAE={metrics['mae']:.2%}, "
            f"Direction={metrics['direction']:.2%})"
        )

        regime_results[regime][test_start[:4]] = {
            "model": selected["model_name"],
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r2": metrics["r2"],
            "direction": metrics["direction"],
            "threshold": selected["threshold"],
            "strategy_mode": selected["strategy_mode"],
            "strategy_threshold": selected["strategy_threshold"],
            "strategy_regression_multiplier": selected.get("strategy_regression_multiplier", 1.0),
            "strategy_effective_threshold": selected.get("strategy_effective_threshold", selected["threshold"]),
            "strategy_consensus": selected.get("strategy_consensus", False),
            "strategy_score": selected["strategy_score"],
            "strategy_signal_accuracy": selected["strategy_signal_accuracy"],
            "strategy_direction": selected["strategy_direction"],
            "strategy_coverage": selected["strategy_coverage"],
            "selection_type": selected["selection_type"],
            "threshold": selected["threshold"],
            "training_samples": selected["training_samples"],
            "selected_features": len(selected["selected_features"]),
            "weights": selected["weights"]
        }

        for i, date in enumerate(prediction_data.index):
            row = prediction_data.iloc[[i]]
            predicted_signal = apply_strategy_signal(
                predictions[i],
                row,
                selected
            )
            all_oos_predictions.append({
                "date": date,
                "actual": prediction_data["Target_Return"].iloc[i],
                "prediction": predictions[i],
                "regime": regime,
                "model": selected["model_name"],
                "selection_type": selected["selection_type"],
                "threshold": selected["threshold"],
                "strategy_mode": selected["strategy_mode"],
                "strategy_threshold": selected["strategy_threshold"],
                "predicted_signal": predicted_signal
            })

    print()

# ==========================================
# 32. OOS DATAFRAME
# ==========================================

oos = pd.DataFrame(all_oos_predictions)

if oos.empty:
    print("Not enough data for walk-forward validation.")
    exit()

# ==========================================
# 33. OVERALL OOS PERFORMANCE
# ==========================================

oos_mae = mean_absolute_error(
    oos["actual"],
    oos["prediction"]
)

oos_rmse = np.sqrt(
    mean_squared_error(
        oos["actual"],
        oos["prediction"]
    )
)

oos_r2 = r2_score(
    oos["actual"],
    oos["prediction"]
)

oos_direction = (
    (oos["actual"] > 0)
    == (oos["prediction"] > 0)
).mean()

# ==========================================
# 34. OOS SIGNAL LABELS
# ==========================================

oos["Actual_Signal"] = [
    "UP" if actual >= threshold else
    "DOWN" if actual <= -threshold else
    "HOLD"
    for actual, threshold in zip(oos["actual"], oos["threshold"])
]

oos["Predicted_Signal"] = oos["predicted_signal"]

# ==========================================
# 35. OOS SIGNAL ACCURACY
# ==========================================

signal_counts = {}
signal_correct = {}
probabilities = {}

for signal_name in ["UP", "DOWN", "HOLD"]:
    subset = oos[
        oos["Predicted_Signal"] == signal_name
    ]

    signal_counts[signal_name] = len(subset)

    if len(subset) > 0:
        signal_correct[signal_name] = (
            subset["Actual_Signal"] == signal_name
        ).sum()
        probabilities[signal_name] = (
            signal_correct[signal_name]
            / signal_counts[signal_name]
        )
    else:
        signal_correct[signal_name] = 0
        probabilities[signal_name] = 0.0

signal_accuracy = (
    oos["Actual_Signal"]
    == oos["Predicted_Signal"]
).mean()

signal_coverage = (oos["Predicted_Signal"] != "HOLD").mean()
active_oos = oos["Predicted_Signal"] != "HOLD"
active_direction_accuracy = (
    (oos.loc[active_oos, "Actual_Signal"] == oos.loc[active_oos, "Predicted_Signal"]).mean()
    if active_oos.any() else 0.0
)

# ==========================================
# 35A. THRESHOLD SENSITIVITY (DESCRIPTIVE)
# ==========================================
# These thresholds are NOT used for model selection. They are reported
# only to show how robust the OOS signal performance is to the threshold.
THRESHOLD_SENSITIVITY_LEVELS = [
    0.005,
    0.0075,
    0.010,
    0.0125,
    0.015
]

threshold_sensitivity = {}
for threshold in THRESHOLD_SENSITIVITY_LEVELS:
    actual = np.where(
        oos["actual"] > threshold,
        "UP",
        np.where(oos["actual"] < -threshold, "DOWN", "HOLD")
    )
    predicted = np.where(
        oos["prediction"] > threshold,
        "UP",
        np.where(oos["prediction"] < -threshold, "DOWN", "HOLD")
    )
    threshold_sensitivity[threshold] = (actual == predicted).mean()

# ==========================================
# 36. FINAL TRAIN / TEST SPLIT
# ==========================================

train_end_timestamp = pd.Timestamp(TRAIN_END)
final_purge_start = train_end_timestamp - pd.Timedelta(days=PURGE_DAYS + 5)

# Purge observations whose 5-day target can overlap the final test period.
train = df[df.index < final_purge_start].copy()
test = df[df.index >= train_end_timestamp].copy()

if train.empty or test.empty:
    print("Not enough data for final test.")
    exit()

# ==========================================
# 37. CURRENT REGIME
# ==========================================

latest_row = df.iloc[-1]
current_regime = get_regime(latest_row)

# ==========================================
# 38. FINAL MODEL SELECTION
# ==========================================

print()
print("Selecting final model using historical data only...")

final_selected = train_selected_model(
    train,
    current_regime
)

best_model = final_selected["model"]
best_model_name = final_selected["model_name"]
final_model_scores = final_selected["scores"]
train_regime_count = final_selected["training_samples"]
selection_type = final_selected["selection_type"]
selected_threshold = final_selected["threshold"]

print(
    f"Selected model: {best_model_name} "
    f"({selection_type})"
)

# ==========================================
# 39. FINAL TEST PERFORMANCE
# ==========================================

test_predictions = best_model.predict(
    test[final_selected["selected_features"]]
)

final_mae = mean_absolute_error(
    test["Target_Return"],
    test_predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        test["Target_Return"],
        test_predictions
    )
)

final_r2 = r2_score(
    test["Target_Return"],
    test_predictions
)

final_direction = (
    (test["Target_Return"] > 0)
    == (test_predictions > 0)
).mean()

# ==========================================
# 40. FINAL SIGNAL PERFORMANCE
# ==========================================

actual_test_signal = np.where(
    test["Target_Return"] >= selected_threshold,
    "UP",
    np.where(
        test["Target_Return"] <= -selected_threshold,
        "DOWN",
        "HOLD"
    )
)

predicted_test_signal = np.array([
    apply_strategy_signal(
        test_predictions[i],
        test.iloc[[i]],
        final_selected
    )
    for i in range(len(test))
])

final_signal_accuracy = (
    actual_test_signal == predicted_test_signal
).mean()

# ==========================================
# 41. BASELINES
# ==========================================

zero_predictions = np.zeros(len(test))

zero_mae = mean_absolute_error(
    test["Target_Return"],
    zero_predictions
)

zero_rmse = np.sqrt(
    mean_squared_error(
        test["Target_Return"],
        zero_predictions
    )
)

zero_r2 = r2_score(
    test["Target_Return"],
    zero_predictions
)

historical_average = train["Target_Return"].mean()
average_predictions = np.full(
    len(test),
    historical_average
)

average_mae = mean_absolute_error(
    test["Target_Return"],
    average_predictions
)

average_rmse = np.sqrt(
    mean_squared_error(
        test["Target_Return"],
        average_predictions
    )
)

average_r2 = r2_score(
    test["Target_Return"],
    average_predictions
)

# ==========================================
# 42. NEXT PREDICTION
# ==========================================

latest_features = df[final_selected["selected_features"]].iloc[-1:]

predicted_return = best_model.predict(
    latest_features
)[0]

latest_price = df["Close"].iloc[-1]

# V2.9 predicts excess return. For a price estimate, combine the
# predicted AAPL-vs-SPY excess return with recent SPY momentum as a
# transparent market proxy. The primary model signal remains based only
# on the excess-return target.
latest_spy = float(df["SPY_Close"].iloc[-1])
spy_5d_momentum = (
    latest_spy / float(df["SPY_Close"].iloc[-6]) - 1
    if len(df) >= 6 else 0.0
)
implied_aapl_return = predicted_return + spy_5d_momentum
predicted_price = latest_price * (1 + implied_aapl_return)

signal = apply_strategy_signal(
    predicted_return,
    df.iloc[[-1]],
    final_selected
)

# ==========================================
# 43. HISTORICAL SIGNAL PROBABILITIES
# ==========================================

regime_oos = oos[
    oos["regime"] == current_regime
].copy()

if len(regime_oos) < MIN_VALIDATION_SAMPLES:
    probability_source = oos
else:
    probability_source = regime_oos

regime_probabilities = {}

for signal_name in ["UP", "HOLD", "DOWN"]:
    subset = probability_source[
        probability_source["Predicted_Signal"] == signal_name
    ]

    if len(subset) > 0:
        regime_probabilities[signal_name] = (
            subset["Actual_Signal"] == signal_name
        ).mean()
    else:
        regime_probabilities[signal_name] = 0.0

# ==========================================
# 44. REALISTIC CONFIDENCE
# ==========================================

# Estimate prediction error using only OOS predictions that existed
# before the current prediction. Prefer the current regime when enough
# historical observations exist.
confidence_errors = (
    probability_source["actual"]
    - probability_source["prediction"]
)

if len(confidence_errors) >= MIN_VALIDATION_SAMPLES:
    error_std = confidence_errors.std()
else:
    error_std = (
        oos["actual"] - oos["prediction"]
    ).std()

if error_std > 0:
    prediction_strength = (
        abs(predicted_return) / error_std
    )
else:
    prediction_strength = 0.0

prediction_strength_score = np.clip(
    1 - np.exp(-prediction_strength),
    0,
    0.99
)

if signal == "HOLD":
    signal_historical_accuracy = probabilities.get(
        "HOLD", 0.0
    )
else:
    signal_historical_accuracy = probabilities.get(
        signal, 0.0
    )

# Model-agreement score: measure how closely the three base models agree
# with the selected model's current prediction. This is a confidence input,
# not a probability of future direction.
model_agreement_score = 0.0

if hasattr(best_model, "models"):
    # Ensemble: use its already-fitted base models.
    base_predictions = np.array([
        model.predict(latest_features)[0]
        for model in best_model.models.values()
    ])
else:
    # Single-model winner: independently fit the three candidate models
    # on the same historical feature set so agreement is measured fairly.
    agreement_models = create_models()
    agreement_weights = make_sample_weights(train)
    base_predictions = []
    for model_name, model in agreement_models.items():
        fit_model(
            model_name,
            model,
            train[final_selected["selected_features"]],
            train["Target_Return"],
            agreement_weights
        )
        base_predictions.append(
            model.predict(latest_features)[0]
        )
    base_predictions = np.array(base_predictions)

agreement_std = base_predictions.std()
scale = max(error_std, 1e-8)
model_agreement_score = float(
    np.clip(np.exp(-agreement_std / scale), 0, 1)
)

# Confidence is deliberately conservative. It is not a probability
# that the market will move in the predicted direction. It is a score
# combining historical signal accuracy and prediction strength.
confidence_score = (
    0.45 * signal_historical_accuracy
    + 0.30 * prediction_strength_score
    + 0.25 * model_agreement_score
)

confidence_score = np.clip(
    confidence_score,
    0,
    0.99
)

if confidence_score >= 0.65:
    confidence_level = "HIGH"
elif confidence_score >= 0.50:
    confidence_level = "MEDIUM"
else:
    confidence_level = "LOW"

# ==========================================
# 45. VOLATILITY REGIME
# ==========================================

if latest_row["High_Volatility"] == 1:
    volatility_regime = "HIGH VOLATILITY"
elif latest_row["Low_Volatility"] == 1:
    volatility_regime = "LOW VOLATILITY"
else:
    volatility_regime = "NORMAL VOLATILITY"

# ==========================================
# 46. DISPLAY
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 2.9")
print("================================")
print()
print(f"Stock: {ticker}")
print()
print(
    f"Latest trading day: "
    f"{df.index[-1].date()}"
)
print(
    f"Latest closing price: "
    f"${latest_price:.2f}"
)

print()
print("--------------------------------")
print("CURRENT MARKET REGIME")
print("--------------------------------")
print(f"Market regime: {current_regime}")
print(f"Volatility regime: {volatility_regime}")
print(
    f"SPY 20D return: "
    f"{latest_row['SPY_Return_20D']:+.2%}"
)
print(
    f"SPY vs 200D MA: "
    f"{latest_row['SPY_vs_SMA200']:+.2%}"
)
print(f"VIX: {latest_row['VIX_Close']:.2f}")

print()
print("--------------------------------")
print("PREDICTION TARGET")
print("--------------------------------")
print(f"Horizon: {PREDICTION_DAYS} trading days")
print(f"Target mode: {TARGET_MODE}")
print("Target: AAPL future return minus SPY future return (5-day excess return)")
print(f"Selected signal threshold: ±{selected_threshold:.2%}")
print("Threshold candidates: ±0.50%, ±0.75%, ±1.00%, ±1.25%, ±1.50%")

print()
print("--------------------------------")
print("VERSION 2.8 CHANGES")
print("--------------------------------")
print("Lagged market/technical features: ENABLED")
print(f"Top features used: {TOP_FEATURE_COUNT} / {len(features)}")
print(f"Recency half-life: {DECAY_HALF_LIFE} trading days")
print("Signal-aware model + threshold selection: ENABLED")
print("Threshold selection: HISTORICAL-ONLY")
print("Candidate models: Linear Regression / Random Forest / Gradient Boosting / Ensemble")
print(f"Selection weights: MAE={MODEL_SELECTION_WEIGHTS['mae']:.0%}, Direction={MODEL_SELECTION_WEIGHTS['direction']:.0%}, Signal={MODEL_SELECTION_WEIGHTS['signal']:.0%}")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("Walk-forward model selection: STRICT")
print("Regime-specific signal calibration: ENABLED")
print("Targeted calibration: ACTIVE-DIRECTION FIRST")
print("Consensus regression gate multipliers: 1.00x / 1.25x / 1.50x / 2.00x")
print("Coverage targets: 20% / 30% / 40% / 50% / 60% / 70%")
print("Strategy selection: REGRESSION / DIRECTIONAL / SIGNAL CLASSIFIER")
print("Coverage treated as a constraint, not a reward: ENABLED")
print("Confidence abstention + regression/classifier consensus: ENABLED")
print("Historical tradeability filter: ENABLED")
print("Tradeability features: regime / volatility / VIX / trend / prediction magnitude / model disagreement")
print("Tradeability calibration: NESTED HISTORICAL-ONLY")
print("Signal calibration: HISTORICAL-ONLY")
print()

print("--------------------------------")
print("STRICT MODEL SELECTION")
print("--------------------------------")
print(f"Current regime: {current_regime}")
print(f"Training samples: {train_regime_count}")
print(f"Selection method: {selection_type}")
print(f"Selected model: {best_model_name}")
print(f"Selected threshold: ±{selected_threshold:.2%}")
print(f"Selected signal strategy: {final_selected['strategy_mode']}")
if final_selected["strategy_threshold"] is not None:
    print(f"Signal confidence threshold: {final_selected['strategy_threshold']:.2f}")
print(f"Signal coverage in calibration: {final_selected['strategy_coverage']:.2%}")
print(f"Coverage target: {final_selected.get('strategy_coverage_target'):.0%}")
print(f"Regression gate multiplier: {final_selected.get('strategy_regression_multiplier', 1.0):.2f}x")
print(f"Effective regression gate: ±{final_selected.get('strategy_effective_threshold', selected_threshold):.2%}")
print(f"Tradeability filter: {'ENABLED' if final_selected.get('tradeability_enabled') else 'DISABLED'}")
if final_selected.get("tradeability_threshold") is not None:
    print(f"Tradeability probability threshold: {final_selected['tradeability_threshold']:.2f}")
print(f"Tradeability calibration source: {final_selected.get('tradeability_calibration_source')}")
if final_selected.get("tradeability_coverage") is not None:
    print(f"Tradeability validation coverage: {final_selected['tradeability_coverage']:.2%}")
if final_selected.get("tradeability_direction") is not None:
    print(f"Tradeability validation active-direction: {final_selected['tradeability_direction']:.2%}")
print(
    "Models selected using internal time-series validation; "
    "final test remains untouched."
)
print(f"Selected features: {len(final_selected['selected_features'])} / {len(features)}")
print("Composite selection scores:")
for model_name, score in final_selected["composite_scores"].items():
    print(f"  {model_name}: {score:.3f}")
if final_selected["model_name"] == "Ensemble":
    print("Ensemble weights:")
    for model_name, weight in final_selected["weights"].items():
        print(f"  {model_name}: {weight:.1%}")

print()
print("--------------------------------")
print("INTERNAL VALIDATION")
print("--------------------------------")
for model_name, values in final_model_scores.items():
    print(
        f"{model_name}: "
        f"MAE={values['mae']:.2%}, "
        f"Direction={values['direction']:.2%}, "
        f"Signal={values.get('signal', 0.0):.2%}, "
        f"Threshold=±{values.get('threshold', UP_THRESHOLD):.2%}, "
        f"Score={final_selected['composite_scores'].get(model_name, 0.0):.3f}"
    )

print()
print("--------------------------------")
print("WALK-FORWARD PERFORMANCE")
print("--------------------------------")
print(f"Overall OOS MAE: {oos_mae:.2%}")
print(f"Overall OOS RMSE: {oos_rmse:.2%}")
print(f"Overall OOS R²: {oos_r2:.4f}")
print(f"Overall OOS Direction: {oos_direction:.2%}")
print(f"Overall OOS Signal accuracy: {signal_accuracy:.2%}")
print(f"Overall OOS Signal coverage: {signal_coverage:.2%}")
print(f"Overall OOS active-direction accuracy: {active_direction_accuracy:.2%}")

print()
print("--------------------------------")
print("REGIME MODEL HISTORY")
print("--------------------------------")

for regime in ["BULL", "SIDEWAYS", "BEAR"]:
    print()
    print(regime)

    if not regime_results[regime]:
        print("  No sufficient data")
        continue

    for year, values in regime_results[regime].items():
        print(
            f"  {year}: {values['model']} | "
            f"MAE={values['mae']:.2%} | "
            f"Direction={values['direction']:.2%} | "
            f"Threshold=±{values['threshold']:.2%} | "
            f"Strategy={values.get('strategy_mode', 'REGRESSION')} | "
            f"Coverage={values.get('strategy_coverage', 0.0):.2%} | "
            f"Selection={values['selection_type']}"
        )

print()
print("--------------------------------")
print("REGIME SIGNAL STRATEGY HISTORY")
print("--------------------------------")
for regime in ["BULL", "SIDEWAYS", "BEAR"]:
    print()
    print(regime)
    for year, values in regime_results[regime].items():
        print(
            f"  {year}: {values.get('strategy_mode', 'REGRESSION')} | "
            f"Calibration coverage={values.get('strategy_coverage', 0.0):.2%} | "
            f"Calibration score={values.get('strategy_score', 0.0):.3f}"
        )

print()
print("--------------------------------")
print("BASELINE COMPARISON")
print("--------------------------------")
print()
print("Zero Return Baseline")
print(f"  MAE: {zero_mae:.2%}")
print(f"  RMSE: {zero_rmse:.2%}")
print(f"  R²: {zero_r2:.4f}")
print()
print("Historical Average Baseline")
print(f"  Expected return: {historical_average:.2%}")
print(f"  MAE: {average_mae:.2%}")
print(f"  RMSE: {average_rmse:.2%}")
print(f"  R²: {average_r2:.4f}")

print()
print("--------------------------------")
print("FINAL TEST")
print("--------------------------------")
print(f"MAE: {final_mae:.2%}")
print(f"RMSE: {final_rmse:.2%}")
print(f"R²: {final_r2:.4f}")
print(f"Directional accuracy: {final_direction:.2%}")
print(f"Signal accuracy: {final_signal_accuracy:.2%}")
final_signal_coverage = np.mean(predicted_test_signal != "HOLD")
print(f"Signal coverage: {final_signal_coverage:.2%}")

print()
print("--------------------------------")
print("SELECTED THRESHOLD HISTORY")
print("--------------------------------")
threshold_counts = oos["threshold"].value_counts().sort_index()
for threshold, count in threshold_counts.items():
    print(f"±{threshold:.2%}: {int(count)} OOS predictions")

print()
print("--------------------------------")
print("OOS THRESHOLD SENSITIVITY")
print("--------------------------------")
for threshold, accuracy in threshold_sensitivity.items():
    print(f"±{threshold:.2%}: Signal accuracy={accuracy:.2%}")

print()
print("--------------------------------")
print("HISTORICAL SIGNAL ACCURACY")
print("--------------------------------")
print(f"UP: {regime_probabilities['UP']:.2%}")
print(f"HOLD: {regime_probabilities['HOLD']:.2%}")
print(f"DOWN: {regime_probabilities['DOWN']:.2%}")

print()
print("--------------------------------")
print("NEXT 5 TRADING DAYS")
print("--------------------------------")
print(f"Signal strategy: {final_selected['strategy_mode']}")
if final_selected["strategy_threshold"] is not None:
    print(f"Signal confidence threshold: {final_selected['strategy_threshold']:.2f}")
print(f"Signal: {signal}")
print(f"Predicted excess return vs SPY: {predicted_return:+.2%}")
print(f"SPY 5D momentum proxy: {spy_5d_momentum:+.2%}")
print(f"Implied AAPL return: {implied_aapl_return:+.2%}")
print(f"Current price: ${latest_price:.2f}")
print(f"Implied price: ${predicted_price:.2f}")

print()
print("--------------------------------")
print("CONFIDENCE")
print("--------------------------------")
print(
    f"Historical {signal} accuracy: "
    f"{signal_historical_accuracy:.2%}"
)
print(
    f"Prediction strength: "
    f"{prediction_strength_score:.2%}"
)
print(
    f"Model agreement: "
    f"{model_agreement_score:.2%}"
)
print(f"Confidence: {confidence_score:.2%}")
print(f"Confidence level: {confidence_level}")

print()
print("================================")
