import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.linear_model import LinearRegression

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

df["Future_Return"] = (

    df["Close"].shift(-PREDICTION_DAYS)
    / df["Close"]
    - 1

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
    y = data["Future_Return"]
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
            data["Future_Return"],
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


def select_model_time_series(data, regime_name, verbose=False):
    """Select the model using MAE + direction + signal accuracy only from history."""

    regime_data = data[
        data.apply(get_regime, axis=1) == regime_name
    ].copy()

    if len(regime_data) < MIN_REGIME_TRAIN_SAMPLES:
        return None, {}, len(regime_data), "GLOBAL_FALLBACK", None, None, None

    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(len(regime_data) * INTERNAL_VALIDATION_FRACTION)
    )

    if len(regime_data) - validation_size < MIN_REGIME_TRAIN_SAMPLES // 2:
        return None, {}, len(regime_data), "GLOBAL_FALLBACK", None, None, None

    internal_train = regime_data.iloc[:-validation_size]
    internal_validation = regime_data.iloc[-validation_size:]

    selected_features, feature_importance = select_features_historical(
        internal_train
    )

    X_train = internal_train[selected_features]
    y_train = internal_train["Future_Return"]
    X_val = internal_validation[selected_features]
    y_val = internal_validation["Future_Return"]
    train_weights = make_sample_weights(internal_train)

    scores = {}
    validation_predictions = {}

    for model_name, model in create_models().items():
        fit_model(model_name, model, X_train, y_train, train_weights)
        predictions = model.predict(X_val)
        validation_predictions[model_name] = predictions
        scores[model_name] = evaluate_predictions(y_val, predictions)

    add_signal_metrics(y_val, validation_predictions, scores)

    # Build the V2.3 inverse-MAE ensemble as a candidate model.
    raw_weights = {
        name: 1.0 / max(values["mae"], 1e-8)
        for name, values in scores.items()
    }
    total = sum(raw_weights.values())
    weights = {name: raw_weights[name] / total for name in raw_weights}
    weights = {
        name: min(MAX_MODEL_WEIGHT, max(MIN_MODEL_WEIGHT, weight))
        for name, weight in weights.items()
    }
    total = sum(weights.values())
    weights = {name: weight / total for name, weight in weights.items()}

    ensemble_prediction = np.zeros(len(y_val))
    for model_name, weight in weights.items():
        ensemble_prediction += weight * validation_predictions[model_name]

    scores["Ensemble"] = evaluate_predictions(y_val, ensemble_prediction)
    scores["Ensemble"]["signal"] = evaluate_signal_accuracy(y_val, ensemble_prediction)
    validation_predictions["Ensemble"] = ensemble_prediction

    composite_scores = calculate_composite_scores(scores)
    best_model_name = max(composite_scores, key=composite_scores.get)

    if verbose:
        print(f"  Internal validation for {regime_name}: {len(internal_train)} train / {len(internal_validation)} validation")
        print(f"    Selected features: {len(selected_features)} / {len(features)}")
        print("    Model validation:")
        for model_name, values in scores.items():
            print(
                f"      {model_name}: MAE={values['mae']:.2%}, "
                f"Direction={values['direction']:.2%}, "
                f"Signal={values['signal']:.2%}, "
                f"Score={composite_scores[model_name]:.3f}"
            )
        print(f"    Selected: {best_model_name}")
        print("    Ensemble weights:")
        for model_name, weight in weights.items():
            print(f"      {model_name}: {weight:.1%}")

    return (
        best_model_name,
        scores,
        len(regime_data),
        "REGIME_MODEL",
        selected_features,
        weights,
        composite_scores
    )


def select_global_model_time_series(data, verbose=False):
    """Select a global candidate using only an internal time-ordered split."""

    if len(data) < MIN_REGIME_TRAIN_SAMPLES:
        raise ValueError("Not enough historical data for model selection.")

    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(len(data) * INTERNAL_VALIDATION_FRACTION)
    )

    internal_train = data.iloc[:-validation_size]
    internal_validation = data.iloc[-validation_size:]

    selected_features, feature_importance = select_features_historical(
        internal_train
    )

    X_train = internal_train[selected_features]
    y_train = internal_train["Future_Return"]
    X_val = internal_validation[selected_features]
    y_val = internal_validation["Future_Return"]
    train_weights = make_sample_weights(internal_train)

    scores = {}
    validation_predictions = {}

    for model_name, model in create_models().items():
        fit_model(model_name, model, X_train, y_train, train_weights)
        predictions = model.predict(X_val)
        validation_predictions[model_name] = predictions
        scores[model_name] = evaluate_predictions(y_val, predictions)

    add_signal_metrics(y_val, validation_predictions, scores)

    raw_weights = {
        name: 1.0 / max(values["mae"], 1e-8)
        for name, values in scores.items()
    }
    total = sum(raw_weights.values())
    weights = {name: raw_weights[name] / total for name in raw_weights}
    weights = {
        name: min(MAX_MODEL_WEIGHT, max(MIN_MODEL_WEIGHT, weight))
        for name, weight in weights.items()
    }
    total = sum(weights.values())
    weights = {name: weight / total for name, weight in weights.items()}

    ensemble_prediction = np.zeros(len(y_val))
    for model_name, weight in weights.items():
        ensemble_prediction += weight * validation_predictions[model_name]

    scores["Ensemble"] = evaluate_predictions(y_val, ensemble_prediction)
    scores["Ensemble"]["signal"] = evaluate_signal_accuracy(y_val, ensemble_prediction)
    validation_predictions["Ensemble"] = ensemble_prediction

    composite_scores = calculate_composite_scores(scores)
    best_model_name = max(composite_scores, key=composite_scores.get)

    if verbose:
        print(f"  Global internal validation: {len(internal_train)} train / {len(internal_validation)} validation")
        print(f"    Selected features: {len(selected_features)} / {len(features)}")
        for model_name, values in scores.items():
            print(
                f"    {model_name}: MAE={values['mae']:.2%}, "
                f"Direction={values['direction']:.2%}, "
                f"Signal={values['signal']:.2%}, "
                f"Score={composite_scores[model_name]:.3f}"
            )
        print(f"    Selected global model: {best_model_name}")

    return (
        best_model_name,
        scores,
        selected_features,
        weights,
        composite_scores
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
            data["Future_Return"],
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
    """Train the V2.5 signal-aware selected candidate, with global fallback."""

    regime_train = train_data[
        train_data.apply(get_regime, axis=1) == regime_name
    ].copy()

    (
        selected_model_name,
        regime_scores,
        regime_count,
        selection_type,
        selected_features,
        validation_weights,
        composite_scores
    ) = select_model_time_series(train_data, regime_name, verbose=False)

    if selected_model_name is not None:
        # Re-run feature selection using only the historical training window
        # now available for the final model fit.
        final_features, feature_importance = select_features_historical(regime_train)
        model = fit_selected_candidate(
            regime_train,
            selected_model_name,
            final_features,
            regime_scores
        )
        return {
            "model": model,
            "model_name": selected_model_name,
            "scores": regime_scores,
            "training_samples": regime_count,
            "selection_type": selection_type,
            "selected_features": final_features,
            "weights": validation_weights,
            "composite_scores": composite_scores
        }

    (
        global_model_name,
        global_scores,
        global_selected_features,
        global_validation_weights,
        global_composite_scores
    ) = select_global_model_time_series(train_data, verbose=False)

    model = fit_selected_candidate(
        train_data,
        global_model_name,
        global_selected_features,
        global_scores
    )

    return {
        "model": model,
        "model_name": global_model_name,
        "scores": global_scores,
        "training_samples": len(train_data),
        "selection_type": "GLOBAL_FALLBACK",
        "selected_features": global_selected_features,
        "weights": global_validation_weights,
        "composite_scores": global_composite_scores
    }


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
    # Their Future_Return targets would otherwise extend into the test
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
            prediction_data["Future_Return"],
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
            "selection_type": selected["selection_type"],
            "training_samples": selected["training_samples"],
            "selected_features": len(selected["selected_features"]),
            "weights": selected["weights"]
        }

        for i, date in enumerate(prediction_data.index):
            all_oos_predictions.append({
                "date": date,
                "actual": prediction_data["Future_Return"].iloc[i],
                "prediction": predictions[i],
                "regime": regime,
                "model": selected["model_name"],
                "selection_type": selected["selection_type"]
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

oos["Actual_Signal"] = np.where(
    oos["actual"] > UP_THRESHOLD,
    "UP",
    np.where(
        oos["actual"] < DOWN_THRESHOLD,
        "DOWN",
        "HOLD"
    )
)

oos["Predicted_Signal"] = np.where(
    oos["prediction"] > UP_THRESHOLD,
    "UP",
    np.where(
        oos["prediction"] < DOWN_THRESHOLD,
        "DOWN",
        "HOLD"
    )
)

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
    test["Future_Return"],
    test_predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        test["Future_Return"],
        test_predictions
    )
)

final_r2 = r2_score(
    test["Future_Return"],
    test_predictions
)

final_direction = (
    (test["Future_Return"] > 0)
    == (test_predictions > 0)
).mean()

# ==========================================
# 40. FINAL SIGNAL PERFORMANCE
# ==========================================

actual_test_signal = np.where(
    test["Future_Return"] > UP_THRESHOLD,
    "UP",
    np.where(
        test["Future_Return"] < DOWN_THRESHOLD,
        "DOWN",
        "HOLD"
    )
)

predicted_test_signal = np.where(
    test_predictions > UP_THRESHOLD,
    "UP",
    np.where(
        test_predictions < DOWN_THRESHOLD,
        "DOWN",
        "HOLD"
    )
)

final_signal_accuracy = (
    actual_test_signal == predicted_test_signal
).mean()

# ==========================================
# 41. BASELINES
# ==========================================

zero_predictions = np.zeros(len(test))

zero_mae = mean_absolute_error(
    test["Future_Return"],
    zero_predictions
)

zero_rmse = np.sqrt(
    mean_squared_error(
        test["Future_Return"],
        zero_predictions
    )
)

zero_r2 = r2_score(
    test["Future_Return"],
    zero_predictions
)

historical_average = train["Future_Return"].mean()
average_predictions = np.full(
    len(test),
    historical_average
)

average_mae = mean_absolute_error(
    test["Future_Return"],
    average_predictions
)

average_rmse = np.sqrt(
    mean_squared_error(
        test["Future_Return"],
        average_predictions
    )
)

average_r2 = r2_score(
    test["Future_Return"],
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

predicted_price = (
    latest_price * (1 + predicted_return)
)

if predicted_return >= UP_THRESHOLD:
    signal = "UP"
elif predicted_return <= DOWN_THRESHOLD:
    signal = "DOWN"
else:
    signal = "HOLD"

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
            train["Future_Return"],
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
print("       STOCK PREDICTOR 2.5")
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
print("Target: Future percentage return")
print(f"UP threshold: +{UP_THRESHOLD:.2%}")
print(f"DOWN threshold: {DOWN_THRESHOLD:.2%}")

print()
print("--------------------------------")
print("VERSION 2.5 CHANGES")
print("--------------------------------")
print("Lagged market/technical features: ENABLED")
print(f"Top features used: {TOP_FEATURE_COUNT} / {len(features)}")
print(f"Recency half-life: {DECAY_HALF_LIFE} trading days")
print("Signal-aware model selection: ENABLED")
print("Candidate models: Linear Regression / Random Forest / Gradient Boosting / Ensemble")
print(f"Selection weights: MAE={MODEL_SELECTION_WEIGHTS['mae']:.0%}, Direction={MODEL_SELECTION_WEIGHTS['direction']:.0%}, Signal={MODEL_SELECTION_WEIGHTS['signal']:.0%}")
print(f"Target-overlap purge: {PURGE_DAYS} trading days")
print("Walk-forward model selection: STRICT")
print()

print("--------------------------------")
print("STRICT MODEL SELECTION")
print("--------------------------------")
print(f"Current regime: {current_regime}")
print(f"Training samples: {train_regime_count}")
print(f"Selection method: {selection_type}")
print(f"Selected model: {best_model_name}")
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
            f"Selection={values['selection_type']}"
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
print(f"Signal: {signal}")
print(f"Expected return: {predicted_return:+.2%}")
print(f"Current price: ${latest_price:.2f}")
print(f"Predicted price: ${predicted_price:.2f}")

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

# ==========================================
# VERSION 2.5
# HISTORICAL-ONLY JOINT MODEL + THRESHOLD SELECTION
# ==========================================

# V2.5 keeps the V2.5 feature set, feature-selection logic, recency weighting,
# 5-day purge, and regime-aware walk-forward framework.
#
# The important change is that BOTH decisions are made historically:
#   1. Which model to use.
#   2. Which UP/DOWN threshold to use.
#
# The selected pair is frozen before the OOS period is evaluated.
#
# Threshold candidates are intentionally limited to the same values tested
# descriptively in V2.5. They are NOT chosen from OOS performance.

V25_THRESHOLDS = [0.005, 0.0075, 0.0100, 0.0125, 0.0150]


def v25_signal(predicted_return, threshold):
    if predicted_return >= threshold:
        return "UP"
    if predicted_return <= -threshold:
        return "DOWN"
    return "HOLD"


def v25_signal_accuracy(y_true, y_pred, threshold):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    actual = np.where(
        y_true >= threshold,
        "UP",
        np.where(y_true <= -threshold, "DOWN", "HOLD")
    )
    predicted = np.array(
        [v25_signal(x, threshold) for x in y_pred]
    )

    return float(np.mean(actual == predicted))


def v25_direction_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(
        np.mean(
            np.where(y_true >= 0, 1, -1)
            ==
            np.where(y_pred >= 0, 1, -1)
        )
    )


def v25_normalize_lower(values):
    values = np.asarray(values, dtype=float)
    low = np.min(values)
    high = np.max(values)

    if np.isclose(low, high):
        return np.ones_like(values)

    return (high - values) / (high - low)


def v25_normalize_higher(values):
    values = np.asarray(values, dtype=float)
    low = np.min(values)
    high = np.max(values)

    if np.isclose(low, high):
        return np.ones_like(values)

    return (values - low) / (high - low)


def v25_model_score(rows):
    """
    V2.5 selection objective:

        50% normalized MAE
        25% directional accuracy
        25% signal accuracy

    Normalization is across candidate models for the SAME internal
    validation window. This fixes the unintuitive V2.5 score behavior.
    """
    mae = v25_normalize_lower(
        [row["mae"] for row in rows]
    )

    direction = v25_normalize_higher(
        [row["direction"] for row in rows]
    )

    signal = v25_normalize_higher(
        [row["signal"] for row in rows]
    )

    scores = (
        0.50 * mae
        + 0.25 * direction
        + 0.25 * signal
    )

    return scores


def v25_make_models():
    """
    Uses the same model families as V2.5.
    """
    return create_models()


def v25_find_best_threshold(y_true, y_pred):
    """
    Threshold is selected ONLY from internal historical validation.

    Primary objective: signal accuracy.
    Tie-breakers:
      1. directional accuracy
      2. lower MAE
    """
    best = None

    for threshold in V25_THRESHOLDS:
        signal = v25_signal_accuracy(
            y_true,
            y_pred,
            threshold
        )

        direction = v25_direction_accuracy(
            y_true,
            y_pred
        )

        mae = mean_absolute_error(
            y_true,
            y_pred
        )

        candidate = (
            signal,
            direction,
            -mae,
            -threshold
        )

        if best is None or candidate > best["rank"]:
            best = {
                "threshold": threshold,
                "signal": signal,
                "direction": direction,
                "mae": mae,
                "rank": candidate
            }

    return best


def v25_select_model_and_threshold(
    X_train,
    y_train,
    sample_weights=None
):
    """
    Historical-only internal validation.

    The last INTERNAL_VALIDATION_FRACTION of the available historical
    training set is used for validation. A PURGE_DAYS gap is inserted
    before that validation period so the 5-day target cannot overlap.

    No OOS data is used here.
    """
    n = len(X_train)

    validation_size = max(
        MIN_VALIDATION_SAMPLES,
        int(n * INTERNAL_VALIDATION_FRACTION)
    )

    split_point = n - validation_size - PURGE_DAYS

    if split_point < MIN_REGIME_TRAIN_SAMPLES:
        # Safe fallback when the historical regime is too small.
        return (
            "Linear Regression",
            UP_THRESHOLD,
            [],
            "GLOBAL_FALLBACK"
        )

    X_fit = X_train.iloc[:split_point]
    y_fit = y_train.iloc[:split_point]

    X_val = X_train.iloc[
        split_point + PURGE_DAYS:
    ]
    y_val = y_train.iloc[
        split_point + PURGE_DAYS:
    ]

    weights_fit = None

    if sample_weights is not None:
        weights_fit = sample_weights[
            :split_point
        ]

    models = v25_make_models()

    rows = []
    fitted_models = {}

    for name, model in models.items():

        if weights_fit is not None:
            model.fit(
                X_fit,
                y_fit,
                sample_weight=np.asarray(
                    weights_fit
                )
            )
        else:
            model.fit(
                X_fit,
                y_fit
            )

        prediction = model.predict(
            X_val
        )

        threshold_result = (
            v25_find_best_threshold(
                y_val,
                prediction
            )
        )

        rows.append({
            "model": name,
            "mae": threshold_result["mae"],
            "direction": threshold_result["direction"],
            "signal": threshold_result["signal"],
            "threshold": threshold_result["threshold"]
        })

        fitted_models[name] = model

    # Build the ensemble from the three component predictions.
    ensemble_predictions = np.mean(
        np.vstack([
            fitted_models["Linear Regression"].predict(X_val),
            fitted_models["Random Forest"].predict(X_val),
            fitted_models["Gradient Boosting"].predict(X_val)
        ]),
        axis=0
    )

    ensemble_threshold = v25_find_best_threshold(
        y_val,
        ensemble_predictions
    )

    rows.append({
        "model": "Ensemble",
        "mae": ensemble_threshold["mae"],
        "direction": ensemble_threshold["direction"],
        "signal": ensemble_threshold["signal"],
        "threshold": ensemble_threshold["threshold"]
    })

    scores = v25_model_score(rows)

    for row, score in zip(rows, scores):
        row["score"] = float(score)

    # Deterministic ranking:
    # composite score -> signal -> direction -> lower MAE.
    rows.sort(
        key=lambda row: (
            row["score"],
            row["signal"],
            row["direction"],
            -row["mae"]
        ),
        reverse=True
    )

    selected = rows[0]

    return (
        selected["model"],
        selected["threshold"],
        rows,
        "REGIME_MODEL"
    )


def v25_fit_selected_model(
    model_name,
    X_train,
    y_train,
    sample_weights=None
):
    """
    After model + threshold selection, retrain the selected model on ALL
    permissible historical data.

    IMPORTANT:
    The threshold is not re-optimized here. It remains frozen from the
    historical internal validation window.
    """
    models = v25_make_models()

    if model_name == "Ensemble":
        fitted = {}

        for name in [
            "Linear Regression",
            "Random Forest",
            "Gradient Boosting"
        ]:
            model = models[name]

            if sample_weights is not None:
                model.fit(
                    X_train,
                    y_train,
                    sample_weight=np.asarray(
                        sample_weights
                    )
                )
            else:
                model.fit(
                    X_train,
                    y_train
                )

            fitted[name] = model

        return fitted

    model = models[model_name]

    if sample_weights is not None:
        model.fit(
            X_train,
            y_train,
            sample_weight=np.asarray(
                sample_weights
            )
        )
    else:
        model.fit(
            X_train,
            y_train
        )

    return model


def v25_predict(model, model_name, X):
    if model_name == "Ensemble":
        predictions = np.vstack([
            model["Linear Regression"].predict(X),
            model["Random Forest"].predict(X),
            model["Gradient Boosting"].predict(X)
        ])

        return np.mean(
            predictions,
            axis=0
        )

    return model.predict(X)


def v25_oos_signal_accuracy(
    y_true,
    y_pred,
    threshold
):
    return v25_signal_accuracy(
        y_true,
        y_pred,
        threshold
    )


def v25_threshold_sensitivity(
    y_true,
    y_pred
):
    """
    Descriptive diagnostic only.

    This function MUST NOT be used to select the production threshold,
    because OOS performance must remain untouched.
    """
    return {
        threshold: v25_signal_accuracy(
            y_true,
            y_pred,
            threshold
        )
        for threshold in V25_THRESHOLDS
    }


# ==========================================
# V2.5 DRIVER INTEGRATION NOTE
# ==========================================
#
# Replace the V2.5 model-selection step inside each historical regime
# training window with:
#
#     best_model_name, selected_threshold, model_scores, selection_type = (
#         v25_select_model_and_threshold(
#             X_train_regime,
#             y_train_regime,
#             sample_weights=sample_weights_regime
#         )
#     )
#
# Then purge the target-overlapping observations and retrain:
#
#     best_model = v25_fit_selected_model(
#         best_model_name,
#         X_train_regime,
#         y_train_regime,
#         sample_weights=sample_weights_regime
#     )
#
# And evaluate OOS with:
#
#     prediction = v25_predict(
#         best_model,
#         best_model_name,
#         X_test_regime
#     )
#
#     signal = v25_signal(
#         prediction_value,
#         selected_threshold
#     )
#
# This makes model selection AND threshold selection historical-only.