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
# SETTINGS
# ==========================================

PREDICTION_DAYS = 5

TRAIN_END = "2025-01-01"

# Signal thresholds
UP_THRESHOLD = 0.01
DOWN_THRESHOLD = -0.01


# ==========================================
# 1. ASK FOR STOCK TICKER
# ==========================================

ticker = input(
    "Enter stock ticker (example: AAPL): "
).upper().strip()


if not ticker:
    print("No ticker entered.")
    exit()


# ==========================================
# 2. DOWNLOAD STOCK DATA
# ==========================================

print()
print(f"Downloading data for {ticker}...")

stock = yf.download(
    ticker,
    start="2015-01-01",
    end="2026-08-09",
    auto_adjust=True
)


if stock.empty:
    print(
        f"Could not find stock data for {ticker}."
    )
    exit()


# ==========================================
# 3. DOWNLOAD MARKET DATA
# ==========================================

print("Downloading market data...")

spy = yf.download(
    "SPY",
    start="2015-01-01",
    end="2026-08-09",
    auto_adjust=True
)

qqq = yf.download(
    "QQQ",
    start="2015-01-01",
    end="2026-08-09",
    auto_adjust=True
)

vix = yf.download(
    "^VIX",
    start="2015-01-01",
    end="2026-08-09",
    auto_adjust=False
)


if spy.empty or qqq.empty or vix.empty:
    print(
        "Could not download required market data."
    )
    exit()


# ==========================================
# 4. CLEAN COLUMNS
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
# 7. FUTURE 5-DAY RETURN
# ==========================================

df["Future_Return"] = (

    df["Close"]
    .shift(-PREDICTION_DAYS)
    / df["Close"]
    - 1

)


# ==========================================
# 8. AAPL RETURNS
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
# 11. AAPL VOLATILITY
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
# 12. DAILY RANGE
# ==========================================

df["High_Low_Range"] = (
    (df["High"] - df["Low"])
    / df["Close"]
)

df["Open_Close_Change"] = (
    (df["Close"] - df["Open"])
    / df["Open"]
)


# ==========================================
# 13. VOLUME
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
# 14. RSI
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
# 15. MACD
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
# 16. ATR
# ==========================================

previous_close = (
    df["Close"].shift(1)
)

true_range_1 = (
    df["High"] - df["Low"]
)

true_range_2 = (
    abs(
        df["High"]
        - previous_close
    )
)

true_range_3 = (
    abs(
        df["Low"]
        - previous_close
    )
)

true_range = pd.concat(
    [
        true_range_1,
        true_range_2,
        true_range_3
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
# 17. BOLLINGER BANDS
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
# 18. SPY FEATURES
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
# 19. QQQ FEATURES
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
# 20. VIX FEATURES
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
# 21. RELATIVE STRENGTH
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
# 22. MARKET REGIME
# ==========================================

# Bull market:
# SPY above its 200-day average
# and positive 60-day return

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


# Bear market:
# SPY below its 200-day average
# and negative 60-day return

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


# Sideways / transition regime

df["Sideways_Regime"] = (
    1
    - df["Bull_Regime"]
    - df["Bear_Regime"]
)


# ==========================================
# 23. HIGH VOLATILITY REGIME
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
# 24. AAPL TREND REGIME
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
# 25. FEATURES
# ==========================================

features = [

    # AAPL momentum
    "Daily_Return",
    "Return_3D",
    "Return_5D",
    "Return_10D",
    "Return_20D",
    "Return_60D",

    # Moving averages
    "Close_vs_SMA5",
    "Close_vs_SMA20",
    "Close_vs_SMA50",
    "Close_vs_SMA200",

    # Volatility
    "Volatility_5D",
    "Volatility_20D",
    "High_Low_Range",
    "Open_Close_Change",

    # Volume
    "Volume_Ratio_5",
    "Volume_Ratio_20",

    # Technical indicators
    "RSI_14",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "ATR_Percent",
    "Bollinger_Position",

    # SPY
    "SPY_Return_5D",
    "SPY_Return_20D",
    "SPY_Return_60D",
    "SPY_vs_SMA50",
    "SPY_vs_SMA200",

    # QQQ
    "QQQ_Return_5D",
    "QQQ_Return_20D",
    "QQQ_Return_60D",
    "QQQ_vs_SMA50",
    "QQQ_vs_SMA200",

    # VIX
    "VIX_Close",
    "VIX_Change_1D",
    "VIX_Change_5D",
    "VIX_vs_SMA20",

    # Relative strength
    "Relative_SPY_5D",
    "Relative_SPY_20D",
    "Relative_QQQ_5D",
    "Relative_QQQ_20D",

    # Market regimes
    "Bull_Regime",
    "Bear_Regime",
    "Sideways_Regime",

    "High_Volatility",
    "Low_Volatility",

    # AAPL regime
    "AAPL_Bull_Trend",
    "AAPL_Bear_Trend"

]


# ==========================================
# 26. REMOVE MISSING VALUES
# ==========================================

df = df.dropna()


# ==========================================
# 27. WALK-FORWARD PERIODS
# ==========================================

test_periods = [

    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01")

]


# ==========================================
# 28. MODELS
# ==========================================

models = {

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
# 29. WALK-FORWARD RESULTS
# ==========================================

results = {
    model_name: []
    for model_name in models
}


print()
print(
    "Running walk-forward validation..."
)
print()


for test_start, test_end in test_periods:

    train = df[
        df.index < test_start
    ]

    test = df[
        (df.index >= test_start)
        &
        (df.index < test_end)
    ]


    X_train = train[features]
    y_train = train["Future_Return"]

    X_test = test[features]
    y_test = test["Future_Return"]


    print(
        f"Testing period "
        f"{test_start[:4]}..."
    )


    for model_name, model in models.items():

        model.fit(
            X_train,
            y_train
        )

        predictions = model.predict(
            X_test
        )


        mae = mean_absolute_error(
            y_test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                predictions
            )
        )

        r2 = r2_score(
            y_test,
            predictions
        )


        actual_direction = (
            y_test > 0
        )

        predicted_direction = (
            predictions > 0
        )


        directional_accuracy = (
            actual_direction
            == predicted_direction
        ).mean()


        # Signal accuracy using thresholds

        actual_signal = np.where(
            y_test > UP_THRESHOLD,
            1,
            np.where(
                y_test < DOWN_THRESHOLD,
                -1,
                0
            )
        )


        predicted_signal = np.where(
            predictions > UP_THRESHOLD,
            1,
            np.where(
                predictions < DOWN_THRESHOLD,
                -1,
                0
            )
        )


        signal_accuracy = (
            actual_signal
            == predicted_signal
        ).mean()


        results[
            model_name
        ].append({

            "mae": mae,

            "rmse": rmse,

            "r2": r2,

            "direction":
                directional_accuracy,

            "signal_accuracy":
                signal_accuracy

        })


        print(
            f"  {model_name}: "
            f"MAE={mae:.2%}, "
            f"RMSE={rmse:.2%}, "
            f"R²={r2:.4f}, "
            f"Direction="
            f"{directional_accuracy:.2%}, "
            f"Signal="
            f"{signal_accuracy:.2%}"
        )


    print()


# ==========================================
# 30. AVERAGE RESULTS
# ==========================================

average_results = {}


for model_name, scores in results.items():

    average_results[
        model_name
    ] = {

        "mae":
            np.mean([
                x["mae"]
                for x in scores
            ]),

        "rmse":
            np.mean([
                x["rmse"]
                for x in scores
            ]),

        "r2":
            np.mean([
                x["r2"]
                for x in scores
            ]),

        "direction":
            np.mean([
                x["direction"]
                for x in scores
            ]),

        "signal_accuracy":
            np.mean([
                x["signal_accuracy"]
                for x in scores
            ])

    }


# ==========================================
# 31. FINAL TRAIN / TEST
# ==========================================

train = df[
    df.index < TRAIN_END
]

test = df[
    df.index >= TRAIN_END
]


X_train = train[features]
y_train = train["Future_Return"]

X_test = test[features]
y_test = test["Future_Return"]


# ==========================================
# 32. BASELINES
# ==========================================

zero_predictions = np.zeros(
    len(y_test)
)


zero_mae = mean_absolute_error(
    y_test,
    zero_predictions
)

zero_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        zero_predictions
    )
)

zero_r2 = r2_score(
    y_test,
    zero_predictions
)

zero_direction = (
    (
        y_test > 0
    )
    ==
    (
        zero_predictions > 0
    )
).mean()


historical_average = (
    y_train.mean()
)


average_predictions = np.full(
    len(y_test),
    historical_average
)


average_mae = mean_absolute_error(
    y_test,
    average_predictions
)

average_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        average_predictions
    )
)

average_r2 = r2_score(
    y_test,
    average_predictions
)


# ==========================================
# 33. BEST MODEL
# ==========================================

best_model_name = min(
    average_results,
    key=lambda name:
        average_results[name]["mae"]
)


best_model = models[
    best_model_name
]


print(
    "Training final best model..."
)


best_model.fit(
    X_train,
    y_train
)


# ==========================================
# 34. FINAL TEST
# ==========================================

predictions = best_model.predict(
    X_test
)


final_mae = mean_absolute_error(
    y_test,
    predictions
)

final_rmse = np.sqrt(
    mean_squared_error(
        y_test,
        predictions
    )
)

final_r2 = r2_score(
    y_test,
    predictions
)

final_direction = (
    (
        y_test > 0
    )
    ==
    (
        predictions > 0
    )
).mean()


final_signals = np.where(
    y_test > UP_THRESHOLD,
    1,
    np.where(
        y_test < DOWN_THRESHOLD,
        -1,
        0
    )
)


predicted_signals = np.where(
    predictions > UP_THRESHOLD,
    1,
    np.where(
        predictions < DOWN_THRESHOLD,
        -1,
        0
    )
)


final_signal_accuracy = (
    final_signals
    == predicted_signals
).mean()


# ==========================================
# 35. LATEST DATA
# ==========================================

latest_data = (
    df[features]
    .iloc[-1:]
)


latest_date = df.index[-1]

latest_price = (
    df["Close"].iloc[-1]
)


# ==========================================
# 36. NEXT 5-DAY PREDICTION
# ==========================================

predicted_return = (

    best_model
    .predict(
        latest_data
    )[0]

)


predicted_price = (
    latest_price
    * (1 + predicted_return)
)


# ==========================================
# 37. SIGNAL
# ==========================================

if predicted_return >= UP_THRESHOLD:

    signal = "UP"

elif predicted_return <= DOWN_THRESHOLD:

    signal = "DOWN"

else:

    signal = "HOLD"


# ==========================================
# 38. CONFIDENCE
# ==========================================

# Estimate prediction confidence using
# historical training residual volatility.

training_predictions = (
    best_model.predict(
        X_train
    )
)


training_errors = (
    y_train.values
    - training_predictions
)


error_std = np.std(
    training_errors
)


if error_std > 0:

    signal_strength = (
        abs(predicted_return)
        / error_std
    )

else:

    signal_strength = 0


confidence = (

    1
    - np.exp(
        -signal_strength
    )

)


confidence = np.clip(
    confidence,
    0,
    0.99
)


# ==========================================
# 39. MARKET REGIME
# ==========================================

latest_row = df.iloc[-1]


if latest_row["Bull_Regime"] == 1:

    market_regime = "BULL"

elif latest_row["Bear_Regime"] == 1:

    market_regime = "BEAR"

else:

    market_regime = "SIDEWAYS"


if latest_row["High_Volatility"] == 1:

    volatility_regime = (
        "HIGH VOLATILITY"
    )

elif latest_row["Low_Volatility"] == 1:

    volatility_regime = (
        "LOW VOLATILITY"
    )

else:

    volatility_regime = (
        "NORMAL VOLATILITY"
    )


# ==========================================
# 40. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.9")
print("================================")

print(
    f"Stock: {ticker}"
)

print()

print(
    f"Latest trading day: "
    f"{latest_date.date()}"
)

print(
    f"Latest closing price: "
    f"${latest_price:.2f}"
)


# ==========================================
# MARKET REGIME
# ==========================================

print()
print("--------------------------------")
print("MARKET REGIME")
print("--------------------------------")

print(
    f"Market regime: "
    f"{market_regime}"
)

print(
    f"Volatility regime: "
    f"{volatility_regime}"
)

print(
    f"SPY 20D return: "
    f"{latest_row['SPY_Return_20D']:+.2%}"
)

print(
    f"SPY vs 200D MA: "
    f"{latest_row['SPY_vs_SMA200']:+.2%}"
)

print(
    f"VIX: "
    f"{latest_row['VIX_Close']:.2f}"
)


# ==========================================
# TARGET
# ==========================================

print()
print("--------------------------------")
print("PREDICTION TARGET")
print("--------------------------------")

print(
    f"Horizon: "
    f"{PREDICTION_DAYS} trading days"
)

print(
    "Target: Future percentage return"
)

print(
    f"UP threshold: "
    f"+{UP_THRESHOLD:.2%}"
)

print(
    f"DOWN threshold: "
    f"{DOWN_THRESHOLD:.2%}"
)


# ==========================================
# MODEL COMPARISON
# ==========================================

print()
print("--------------------------------")
print("MODEL COMPARISON")
print("--------------------------------")


for model_name, values in (
    average_results.items()
):

    print()

    print(model_name)

    print(
        f"  MAE: "
        f"{values['mae']:.2%}"
    )

    print(
        f"  RMSE: "
        f"{values['rmse']:.2%}"
    )

    print(
        f"  R²: "
        f"{values['r2']:.4f}"
    )

    print(
        f"  Direction: "
        f"{values['direction']:.2%}"
    )

    print(
        f"  Signal accuracy: "
        f"{values['signal_accuracy']:.2%}"
    )


# ==========================================
# BASELINES
# ==========================================

print()
print("--------------------------------")
print("BASELINE COMPARISON")
print("--------------------------------")

print()
print("Zero Return Baseline")

print(
    f"  MAE: "
    f"{zero_mae:.2%}"
)

print(
    f"  RMSE: "
    f"{zero_rmse:.2%}"
)

print(
    f"  R²: "
    f"{zero_r2:.4f}"
)

print()
print("Historical Average Baseline")

print(
    f"  Expected return: "
    f"{historical_average:.2%}"
)

print(
    f"  MAE: "
    f"{average_mae:.2%}"
)

print(
    f"  RMSE: "
    f"{average_rmse:.2%}"
)

print(
    f"  R²: "
    f"{average_r2:.4f}"
)


# ==========================================
# BEST MODEL
# ==========================================

print()
print("--------------------------------")
print("BEST MODEL")
print("--------------------------------")

print(
    f"Model: "
    f"{best_model_name}"
)


# ==========================================
# FINAL TEST
# ==========================================

print()
print("--------------------------------")
print("FINAL TEST")
print("--------------------------------")

print(
    f"MAE: "
    f"{final_mae:.2%}"
)

print(
    f"RMSE: "
    f"{final_rmse:.2%}"
)

print(
    f"R²: "
    f"{final_r2:.4f}"
)

print(
    f"Directional accuracy: "
    f"{final_direction:.2%}"
)

print(
    f"Signal accuracy: "
    f"{final_signal_accuracy:.2%}"
)


# ==========================================
# NEXT 5 DAYS
# ==========================================

print()
print("--------------------------------")
print("NEXT 5 TRADING DAYS")
print("--------------------------------")

print(
    f"Signal: "
    f"{signal}"
)

print(
    f"Expected return: "
    f"{predicted_return:+.2%}"
)

print(
    f"Current price: "
    f"${latest_price:.2f}"
)

print(
    f"Predicted price: "
    f"${predicted_price:.2f}"
)

print(
    f"Confidence: "
    f"{confidence:.2%}"
)


# ==========================================
# CONFIDENCE INTERPRETATION
# ==========================================

if confidence >= 0.70:

    confidence_label = "HIGH"

elif confidence >= 0.50:

    confidence_label = "MEDIUM"

else:

    confidence_label = "LOW"


print(
    f"Confidence level: "
    f"{confidence_label}"
)


print()
print("================================")