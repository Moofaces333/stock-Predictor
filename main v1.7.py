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
# 2. DOWNLOAD DATA
# ==========================================

print()
print(f"Downloading data for {ticker}...")


df = yf.download(
    ticker,
    start="2015-01-01",
    end="2026-08-09",
    auto_adjust=True
)


# ==========================================
# 3. CHECK DATA
# ==========================================

if df.empty:

    print()

    print(
        f"Could not find stock data for {ticker}."
    )

    print(
        "Check that the ticker symbol is correct."
    )

    exit()


# ==========================================
# 4. CLEAN COLUMN NAMES
# ==========================================

if isinstance(
    df.columns,
    pd.MultiIndex
):

    df.columns = (
        df.columns
        .get_level_values(0)
    )


# ==========================================
# 5. FUTURE 5-DAY RETURN
# ==========================================

df["Future_Return"] = (
    df["Close"].shift(-PREDICTION_DAYS)
    / df["Close"]
    - 1
)


# ==========================================
# 6. MOVING AVERAGES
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
# 7. RETURN FEATURES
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
# 8. PRICE VS MOVING AVERAGES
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
# 9. VOLATILITY FEATURES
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
# 10. DAILY RANGE
# ==========================================

df["High_Low_Range"] = (
    (df["High"] - df["Low"])
    / df["Close"]
)


# ==========================================
# 11. OPEN / CLOSE CHANGE
# ==========================================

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
# 13. FEATURES
# ==========================================

features = [

    "Daily_Return",

    "Return_3D",

    "Return_5D",

    "Return_10D",

    "Return_20D",

    "Close_vs_SMA5",

    "Close_vs_SMA20",

    "Close_vs_SMA50",

    "Volatility_5D",

    "Volatility_10D",

    "Volatility_20D",

    "High_Low_Range",

    "Open_Close_Change",

    "Volume_Ratio_5",

    "Volume_Ratio_20"

]


# ==========================================
# 14. REMOVE MISSING DATA
# ==========================================

df = df.dropna()


# ==========================================
# 15. WALK-FORWARD PERIODS
# ==========================================

test_periods = [

    ("2021-01-01", "2022-01-01"),

    ("2022-01-01", "2023-01-01"),

    ("2023-01-01", "2024-01-01"),

    ("2024-01-01", "2025-01-01"),

    ("2025-01-01", "2026-01-01")

]


# ==========================================
# 16. CREATE MODELS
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
# 17. RESULT STORAGE
# ==========================================

results = {

    model_name: []

    for model_name in models

}


# ==========================================
# 18. WALK-FORWARD VALIDATION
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


        # Directional accuracy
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
# 19. AVERAGE RESULTS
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
# 20. FINAL TRAIN / TEST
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
# 21. BASELINE 1
# ZERO RETURN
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
    y_test > 0
).mean()


# ==========================================
# 22. BASELINE 2
# HISTORICAL AVERAGE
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
        historical_average > 0
    )
    ==
    (
        y_test > 0
    )
).mean()


# ==========================================
# 23. SELECT BEST MODEL
# ==========================================

best_model_name = min(

    average_results,

    key=lambda name:
        average_results[name]["mae"]

)


# ==========================================
# 24. TRAIN FINAL MODEL
# ==========================================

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
# 25. FINAL PREDICTIONS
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
# 26. LATEST DATA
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
# 27. NEXT 5-DAY PREDICTION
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
# 28. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.7")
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