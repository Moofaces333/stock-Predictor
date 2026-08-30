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


# ==========================================
# 4. CHECK DATA
# ==========================================

if stock.empty:

    print(
        f"Could not find stock data for {ticker}."
    )

    exit()


if spy.empty or qqq.empty or vix.empty:

    print(
        "Could not download required market data."
    )

    exit()


# ==========================================
# 5. CLEAN COLUMNS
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
# 6. RENAME MARKET COLUMNS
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
# 7. COMBINE DATA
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


# ==========================================
# 8. FORWARD-FILL MARKET DATA
# ==========================================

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
# 9. FUTURE 5-DAY RETURN
# ==========================================

df["Future_Return"] = (

    df["Close"]
    .shift(-PREDICTION_DAYS)
    / df["Close"]
    - 1

)


# ==========================================
# 10. BASIC RETURNS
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


# ==========================================
# 11. MOVING AVERAGES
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


# ==========================================
# 12. PRICE VS MOVING AVERAGES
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


# ==========================================
# 13. VOLATILITY
# ==========================================

df["Volatility_5D"] = (

    df["Daily_Return"]
    .rolling(5)
    .std()

)


df["Volatility_10D"] = (

    df["Daily_Return"]
    .rolling(10)
    .std()

)


df["Volatility_20D"] = (

    df["Daily_Return"]
    .rolling(20)
    .std()

)


# ==========================================
# 14. DAILY RANGE
# ==========================================

df["High_Low_Range"] = (

    (df["High"] - df["Low"])
    / df["Close"]

)


# ==========================================
# 15. OPEN / CLOSE CHANGE
# ==========================================

df["Open_Close_Change"] = (

    (df["Close"] - df["Open"])
    / df["Open"]

)


# ==========================================
# 16. VOLUME
# ==========================================

df["Volume_Avg_5"] = (

    df["Volume"]
    .rolling(5)
    .mean()

)


df["Volume_Avg_20"] = (

    df["Volume"]
    .rolling(20)
    .mean()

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
# 17. RSI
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
# 18. MACD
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
# 19. ATR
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
# 20. BOLLINGER BANDS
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
# 21. MARKET RETURNS
# ==========================================

df["SPY_Return_5D"] = (
    df["SPY_Close"].pct_change(5)
)


df["SPY_Return_20D"] = (
    df["SPY_Close"].pct_change(20)
)


df["QQQ_Return_5D"] = (
    df["QQQ_Close"].pct_change(5)
)


df["QQQ_Return_20D"] = (
    df["QQQ_Close"].pct_change(20)
)


# ==========================================
# 22. VIX FEATURES
# ==========================================

df["VIX_Change_1D"] = (
    df["VIX_Close"].pct_change()
)


df["VIX_Change_5D"] = (
    df["VIX_Close"].pct_change(5)
)


df["VIX_20D_Change"] = (

    df["VIX_Close"]
    /
    df["VIX_Close"].rolling(20).mean()
    - 1

)


# ==========================================
# 23. RELATIVE STRENGTH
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
# 24. FEATURES
# ==========================================

features = [

    # Price / momentum

    "Daily_Return",
    "Return_3D",
    "Return_5D",
    "Return_10D",
    "Return_20D",

    "Close_vs_SMA5",
    "Close_vs_SMA20",
    "Close_vs_SMA50",

    # Volatility

    "Volatility_5D",
    "Volatility_10D",
    "Volatility_20D",

    "High_Low_Range",
    "Open_Close_Change",

    # Volume

    "Volume_Ratio_5",
    "Volume_Ratio_20",

    # RSI

    "RSI_14",

    # MACD

    "MACD",
    "MACD_Signal",
    "MACD_Histogram",

    # ATR

    "ATR_Percent",

    # Bollinger

    "Bollinger_Position",

    # Market

    "SPY_Return_5D",
    "SPY_Return_20D",

    "QQQ_Return_5D",
    "QQQ_Return_20D",

    # VIX

    "VIX_Close",
    "VIX_Change_1D",
    "VIX_Change_5D",
    "VIX_20D_Change",

    # Relative strength

    "Relative_SPY_5D",
    "Relative_SPY_20D",

    "Relative_QQQ_5D",
    "Relative_QQQ_20D"

]


# ==========================================
# 25. REMOVE MISSING DATA
# ==========================================

df = df.dropna()


# ==========================================
# 26. WALK-FORWARD PERIODS
# ==========================================

test_periods = [

    ("2021-01-01", "2022-01-01"),

    ("2022-01-01", "2023-01-01"),

    ("2023-01-01", "2024-01-01"),

    ("2024-01-01", "2025-01-01"),

    ("2025-01-01", "2026-01-01")

]


# ==========================================
# 27. MODELS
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
# 28. RESULTS
# ==========================================

results = {

    model_name: []

    for model_name in models

}


# ==========================================
# 29. WALK-FORWARD VALIDATION
# ==========================================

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


        results[
            model_name
        ].append({

            "mae": mae,

            "rmse": rmse,

            "r2": r2,

            "directional_accuracy":
                directional_accuracy

        })


        print(
            f"  {model_name}: "
            f"MAE={mae:.2%}, "
            f"RMSE={rmse:.2%}, "
            f"R²={r2:.4f}, "
            f"Direction="
            f"{directional_accuracy:.2%}"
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

        "directional_accuracy":
            np.mean([
                x["directional_accuracy"]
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
# 32. ZERO RETURN BASELINE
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


# ==========================================
# 33. HISTORICAL AVERAGE BASELINE
# ==========================================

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


average_direction = (
    (
        (
            historical_average > 0
        )
        ==
        (
            y_test > 0
        )
    )
).mean()


# ==========================================
# 34. BEST MODEL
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
# 35. FINAL TEST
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


# ==========================================
# 36. LATEST DATA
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
# 37. NEXT 5-DAY PREDICTION
# ==========================================

predicted_return = (

    best_model
    .predict(latest_data)[0]

)


predicted_price = (

    latest_price
    * (1 + predicted_return)

)


if predicted_return > 0:

    direction = "UP"

elif predicted_return < 0:

    direction = "DOWN"

else:

    direction = "FLAT"


# ==========================================
# 38. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.8")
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


# ==========================================
# FEATURE GROUPS
# ==========================================

print()
print("--------------------------------")
print("FEATURE GROUPS")
print("--------------------------------")

print(
    "Price / Momentum"
)

print(
    "Volatility"
)

print(
    "Volume"
)

print(
    "RSI / MACD"
)

print(
    "ATR / Bollinger Bands"
)

print(
    "SPY / QQQ Market Context"
)

print(
    "VIX Volatility Context"
)

print(
    "Relative Strength"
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
        f"  Directional accuracy: "
        f"{values['directional_accuracy']:.2%}"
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

print(
    f"  Directional accuracy: "
    f"{zero_direction:.2%}"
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

print(
    f"  Directional accuracy: "
    f"{average_direction:.2%}"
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


# ==========================================
# NEXT 5 DAYS
# ==========================================

print()
print("--------------------------------")
print("NEXT 5 TRADING DAYS")
print("--------------------------------")

print(
    f"Prediction: "
    f"{direction}"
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

print()

print("================================")