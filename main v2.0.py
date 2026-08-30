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
# VERSION 2.0
# REGIME-SPECIFIC MODELS + PROBABILITIES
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
# 21. MARKET REGIME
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
# 22. VOLATILITY REGIME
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
# 23. STOCK TREND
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
# 24. FEATURE LIST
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

    "Bull_Regime",
    "Bear_Regime",
    "Sideways_Regime",

    "High_Volatility",
    "Low_Volatility",

    "AAPL_Bull_Trend",
    "AAPL_Bear_Trend"

]


# ==========================================
# 25. REMOVE MISSING VALUES
# ==========================================

df = df.dropna()


# ==========================================
# 26. MODEL FACTORY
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
# 27. REGIME FUNCTION
# ==========================================

def get_regime(row):

    if row["Bull_Regime"] == 1:
        return "BULL"

    if row["Bear_Regime"] == 1:
        return "BEAR"

    return "SIDEWAYS"


# ==========================================
# 28. WALK-FORWARD PERIODS
# ==========================================

test_periods = [

    ("2021-01-01", "2022-01-01"),
    ("2022-01-01", "2023-01-01"),
    ("2023-01-01", "2024-01-01"),
    ("2024-01-01", "2025-01-01"),
    ("2025-01-01", "2026-01-01")

]


# ==========================================
# 29. WALK-FORWARD VALIDATION
# ==========================================

print()
print(
    "Running regime-aware walk-forward validation..."
)
print()


all_oos_predictions = []

regime_results = {

    "BULL": {},
    "SIDEWAYS": {},
    "BEAR": {}

}


for test_start, test_end in test_periods:

    train = df[
        df.index < test_start
    ]

    test = df[
        (df.index >= test_start)
        &
        (df.index < test_end)
    ].copy()


    print(
        f"Testing period "
        f"{test_start[:4]}..."
    )


    for regime in [
        "BULL",
        "SIDEWAYS",
        "BEAR"
    ]:

        train_regime = train[
            train.apply(
                get_regime,
                axis=1
            ) == regime
        ]

        test_regime = test[
            test.apply(
                get_regime,
                axis=1
            ) == regime
        ]


        if (
            len(train_regime) < 150
            or len(test_regime) < 20
        ):

            continue


        X_train = (
            train_regime[features]
        )

        y_train = (
            train_regime["Future_Return"]
        )

        X_test = (
            test_regime[features]
        )

        y_test = (
            test_regime["Future_Return"]
        )


        model_scores = {}


        for model_name, model in (
            create_models().items()
        ):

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


            direction = (
                (
                    y_test > 0
                )
                ==
                (
                    predictions > 0
                )
            ).mean()


            model_scores[
                model_name
            ] = {

                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "direction": direction

            }


        best_model_name = min(
            model_scores,
            key=lambda name:
                model_scores[name]["mae"]
        )


        best_model = create_models()[
            best_model_name
        ]


        best_model.fit(
            X_train,
            y_train
        )


        final_predictions = (
            best_model.predict(
                X_test
            )
        )


        for i, date in enumerate(
            test_regime.index
        ):

            all_oos_predictions.append({

                "date": date,

                "actual":
                    y_test.iloc[i],

                "prediction":
                    final_predictions[i],

                "regime":
                    regime,

                "model":
                    best_model_name

            })


        if regime not in regime_results:
            regime_results[
                regime
            ] = {}


        regime_results[
            regime
        ][
            test_start[:4]
        ] = {

            "model":
                best_model_name,

            "mae":
                model_scores[
                    best_model_name
                ]["mae"],

            "direction":
                model_scores[
                    best_model_name
                ]["direction"]

        }


        print(
            f"  {regime}: "
            f"{best_model_name} "
            f"(MAE="
            f"{model_scores[best_model_name]['mae']:.2%}, "
            f"Direction="
            f"{model_scores[best_model_name]['direction']:.2%})"
        )


    print()


# ==========================================
# 30. OOS DATAFRAME
# ==========================================

oos = pd.DataFrame(
    all_oos_predictions
)


if oos.empty:

    print(
        "Not enough data for regime validation."
    )

    exit()


# ==========================================
# 31. OVERALL OOS PERFORMANCE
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
    (
        oos["actual"] > 0
    )
    ==
    (
        oos["prediction"] > 0
    )
).mean()


# ==========================================
# 32. PROBABILITY CALIBRATION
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
# 33. PROBABILITY TABLE
# ==========================================

signal_counts = {

    "UP": 0,
    "DOWN": 0,
    "HOLD": 0

}

signal_correct = {

    "UP": 0,
    "DOWN": 0,
    "HOLD": 0

}


for signal in [
    "UP",
    "DOWN",
    "HOLD"
]:

    subset = oos[
        oos["Predicted_Signal"]
        == signal
    ]

    signal_counts[
        signal
    ] = len(subset)

    if len(subset) > 0:

        signal_correct[
            signal
        ] = (
            subset[
                "Actual_Signal"
            ]
            == signal
        ).sum()


probabilities = {}

for signal in [
    "UP",
    "DOWN",
    "HOLD"
]:

    if signal_counts[
        signal
    ] > 0:

        probabilities[
            signal
        ] = (

            signal_correct[
                signal
            ]
            /
            signal_counts[
                signal
            ]

        )

    else:

        probabilities[
            signal
        ] = 0.0


# ==========================================
# 34. FINAL TRAINING DATA
# ==========================================

train = df[
    df.index < TRAIN_END
]

test = df[
    df.index >= TRAIN_END
].copy()


# ==========================================
# 35. DETERMINE CURRENT REGIME
# ==========================================

latest_row = df.iloc[-1]

current_regime = get_regime(
    latest_row
)


# ==========================================
# 36. TRAIN REGIME-SPECIFIC FINAL MODEL
# ==========================================

train_regime = train[
    train.apply(
        get_regime,
        axis=1
    )
    ==
    current_regime
]


models = create_models()

final_model_scores = {}


for model_name, model in (
    models.items()
):

    model.fit(
        train_regime[features],
        train_regime["Future_Return"]
    )


    predictions = model.predict(
        train_regime[features]
    )


    mae = mean_absolute_error(
        train_regime["Future_Return"],
        predictions
    )


    final_model_scores[
        model_name
    ] = mae


best_model_name = min(
    final_model_scores,
    key=final_model_scores.get
)


best_model = create_models()[
    best_model_name
]


best_model.fit(
    train_regime[features],
    train_regime["Future_Return"]
)


# ==========================================
# 37. FINAL TEST PERFORMANCE
# ==========================================

test_predictions = (
    best_model.predict(
        test[features]
    )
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
    (
        test["Future_Return"] > 0
    )
    ==
    (
        test_predictions > 0
    )
).mean()


# ==========================================
# 38. FINAL SIGNAL PERFORMANCE
# ==========================================

actual_test_signal = np.where(

    test["Future_Return"]
    > UP_THRESHOLD,

    "UP",

    np.where(
        test["Future_Return"]
        < DOWN_THRESHOLD,

        "DOWN",

        "HOLD"
    )

)


predicted_test_signal = np.where(

    test_predictions
    > UP_THRESHOLD,

    "UP",

    np.where(
        test_predictions
        < DOWN_THRESHOLD,

        "DOWN",

        "HOLD"
    )

)


signal_accuracy = (
    actual_test_signal
    ==
    predicted_test_signal
).mean()


# ==========================================
# 39. BASELINES
# ==========================================

zero_predictions = np.zeros(
    len(test)
)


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


historical_average = (
    train["Future_Return"].mean()
)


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
# 40. NEXT PREDICTION
# ==========================================

latest_features = (
    df[features]
    .iloc[-1:]
)


predicted_return = (
    best_model.predict(
        latest_features
    )[0]
)


latest_price = (
    df["Close"].iloc[-1]
)


predicted_price = (
    latest_price
    * (1 + predicted_return)
)


if predicted_return >= UP_THRESHOLD:

    signal = "UP"

elif predicted_return <= DOWN_THRESHOLD:

    signal = "DOWN"

else:

    signal = "HOLD"


# ==========================================
# 41. CURRENT REGIME PROBABILITIES
# ==========================================

regime_oos = oos[
    oos["regime"]
    == current_regime
]


regime_probabilities = {}


for signal_name in [
    "UP",
    "DOWN",
    "HOLD"
]:

    subset = regime_oos[
        regime_oos[
            "Predicted_Signal"
        ]
        == signal_name
    ]


    if len(subset) > 0:

        regime_probabilities[
            signal_name
        ] = (

            (
                subset[
                    "Actual_Signal"
                ]
                == signal_name
            ).mean()

        )

    else:

        regime_probabilities[
            signal_name
        ] = 0.0


# ==========================================
# 42. PREDICTION STRENGTH
# ==========================================

regime_oos_errors = (

    regime_oos["actual"]
    - regime_oos["prediction"]

)


if len(regime_oos_errors) > 10:

    error_std = (
        regime_oos_errors.std()
    )

else:

    error_std = (
        oos["actual"]
        - oos["prediction"]
    ).std()


if error_std > 0:

    prediction_strength = (
        abs(predicted_return)
        / error_std
    )

else:

    prediction_strength = 0


prediction_strength_score = (

    1
    - np.exp(
        -prediction_strength
    )

)


prediction_strength_score = np.clip(
    prediction_strength_score,
    0,
    0.99
)


# ==========================================
# 43. VOLATILITY REGIME
# ==========================================

if latest_row[
    "High_Volatility"
] == 1:

    volatility_regime = (
        "HIGH VOLATILITY"
    )

elif latest_row[
    "Low_Volatility"
] == 1:

    volatility_regime = (
        "LOW VOLATILITY"
    )

else:

    volatility_regime = (
        "NORMAL VOLATILITY"
    )


# ==========================================
# 44. DISPLAY
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 2.0")
print("================================")

print(
    f"Stock: {ticker}"
)

print()

print(
    f"Latest trading day: "
    f"{df.index[-1].date()}"
)

print(
    f"Latest closing price: "
    f"${latest_price:.2f}"
)


# ==========================================
# REGIME
# ==========================================

print()
print("--------------------------------")
print("CURRENT MARKET REGIME")
print("--------------------------------")

print(
    f"Market regime: "
    f"{current_regime}"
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
# REGIME MODEL
# ==========================================

print()
print("--------------------------------")
print("REGIME-SPECIFIC MODEL")
print("--------------------------------")

print(
    f"Current regime: "
    f"{current_regime}"
)

print(
    f"Training samples: "
    f"{len(train_regime)}"
)

print(
    f"Selected model: "
    f"{best_model_name}"
)


# ==========================================
# WALK-FORWARD PERFORMANCE
# ==========================================

print()
print("--------------------------------")
print("WALK-FORWARD PERFORMANCE")
print("--------------------------------")

print(
    f"Overall OOS MAE: "
    f"{oos_mae:.2%}"
)

print(
    f"Overall OOS RMSE: "
    f"{oos_rmse:.2%}"
)

print(
    f"Overall OOS R²: "
    f"{oos_r2:.4f}"
)

print(
    f"Overall OOS Direction: "
    f"{oos_direction:.2%}"
)


# ==========================================
# REGIME MODEL HISTORY
# ==========================================

print()
print("--------------------------------")
print("REGIME MODEL HISTORY")
print("--------------------------------")


for regime in [
    "BULL",
    "SIDEWAYS",
    "BEAR"
]:

    print()
    print(regime)

    if regime not in regime_results:

        print(
            "  No sufficient data"
        )

        continue


    for year, values in (
        regime_results[
            regime
        ].items()
    ):

        print(
            f"  {year}: "
            f"{values['model']} | "
            f"MAE="
            f"{values['mae']:.2%} | "
            f"Direction="
            f"{values['direction']:.2%}"
        )


# ==========================================
# MODEL COMPARISON
# ==========================================

print()
print("--------------------------------")
print("CURRENT REGIME MODEL COMPARISON")
print("--------------------------------")


for model_name, mae in (
    final_model_scores.items()
):

    print(
        f"{model_name}: "
        f"MAE={mae:.2%}"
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
    f"{signal_accuracy:.2%}"
)


# ==========================================
# PROBABILITIES
# ==========================================

print()
print("--------------------------------")
print("CALIBRATED SIGNAL PROBABILITIES")
print("--------------------------------")

print(
    f"UP: "
    f"{regime_probabilities['UP']:.2%}"
)

print(
    f"HOLD: "
    f"{regime_probabilities['HOLD']:.2%}"
)

print(
    f"DOWN: "
    f"{regime_probabilities['DOWN']:.2%}"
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
    f"Prediction strength: "
    f"{prediction_strength_score:.2%}"
)


if prediction_strength_score >= 0.70:

    strength_label = "HIGH"

elif prediction_strength_score >= 0.50:

    strength_label = "MEDIUM"

else:

    strength_label = "LOW"


print(
    f"Prediction strength level: "
    f"{strength_label}"
)


print()
print("================================")