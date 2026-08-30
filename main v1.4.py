import yfinance as yf
import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.linear_model import LogisticRegression

from sklearn.preprocessing import StandardScaler

from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix
)


# ==========================================
# SETTINGS
# ==========================================

UP_THRESHOLD = 0.005
DOWN_THRESHOLD = -0.005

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
# 5. CALCULATE TOMORROW'S RETURN
# ==========================================

df["Tomorrow_Return"] = (
    df["Close"].shift(-1)
    / df["Close"]
    - 1
)


# ==========================================
# 6. CREATE THREE-CLASS TARGET
# ==========================================

def classify_return(return_value):

    if return_value > UP_THRESHOLD:

        return 2       # UP

    elif return_value < DOWN_THRESHOLD:

        return 0       # DOWN

    else:

        return 1       # NEUTRAL


df["Target"] = (
    df["Tomorrow_Return"]
    .apply(classify_return)
)


# ==========================================
# 7. MOVING AVERAGES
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
# 8. RETURN FEATURES
# ==========================================

df["Daily_Return"] = (
    df["Close"].pct_change()
)

df["Return_5D"] = (
    df["Close"].pct_change(5)
)

df["Return_10D"] = (
    df["Close"].pct_change(10)
)


# ==========================================
# 9. PRICE VS MOVING AVERAGES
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

df["Volume_Ratio"] = (
    df["Volume"]
    / df["Volume_Avg_5"]
)


# ==========================================
# 13. FEATURES
# ==========================================

features = [

    "Daily_Return",

    "Return_5D",

    "Return_10D",

    "Close_vs_SMA5",

    "Close_vs_SMA20",

    "Close_vs_SMA50",

    "High_Low_Range",

    "Open_Close_Change",

    "Volume_Ratio"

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
# 16. MODEL DEFINITIONS
# ==========================================

models = {

    "Logistic Regression": Pipeline([

        (
            "scaler",
            StandardScaler()
        ),

        (
            "model",
            LogisticRegression(
                max_iter=1000
            )
        )

    ]),


    "Random Forest":
        RandomForestClassifier(

            n_estimators=300,

            min_samples_split=10,

            random_state=42,

            n_jobs=-1

        ),


    "Gradient Boosting":
        GradientBoostingClassifier(

            n_estimators=200,

            learning_rate=0.05,

            max_depth=3,

            random_state=42

        )

}


# ==========================================
# 17. STORE RESULTS
# ==========================================

model_results = {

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

    y_train = train["Target"]


    X_test = test[features]

    y_test = test["Target"]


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


        accuracy = accuracy_score(
            y_test,
            predictions
        )


        model_results[
            model_name
        ].append(
            accuracy
        )


        print(
            f"  {model_name}: "
            f"{accuracy:.2%}"
        )


    print()


# ==========================================
# 19. CALCULATE AVERAGES
# ==========================================

average_results = {}


for model_name, scores in model_results.items():

    average_results[
        model_name
    ] = sum(scores) / len(scores)


# ==========================================
# 20. CLASS DISTRIBUTION
# ==========================================

class_counts = (
    df["Target"]
    .value_counts()
    .sort_index()
)


total = len(df)


down_percentage = (
    class_counts.get(0, 0)
    / total
)

neutral_percentage = (
    class_counts.get(1, 0)
    / total
)

up_percentage = (
    class_counts.get(2, 0)
    / total
)


# ==========================================
# 21. SELECT BEST MODEL
# ==========================================

best_model_name = max(

    average_results,

    key=average_results.get

)


# ==========================================
# 22. TRAIN BEST MODEL
# ==========================================

train = df[
    df.index < TRAIN_END
]


test = df[
    df.index >= TRAIN_END
]


X_train = train[features]

y_train = train["Target"]


X_test = test[features]

y_test = test["Target"]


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
# 23. FINAL TEST
# ==========================================

predictions = best_model.predict(
    X_test
)


final_accuracy = accuracy_score(
    y_test,
    predictions
)


# ==========================================
# 24. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(

    y_test,

    predictions,

    labels=[0, 1, 2]

)


# ==========================================
# 25. MOST RECENT DATA
# ==========================================

latest_data = (
    df[features]
    .iloc[-1:]
)


latest_date = df.index[-1]


latest_price = (
    df["Close"]
    .iloc[-1]
)


# ==========================================
# 26. NEXT-DAY PREDICTION
# ==========================================

prediction = best_model.predict(
    latest_data
)[0]


probabilities = (
    best_model
    .predict_proba(latest_data)[0]
)


# ==========================================
# 27. CONVERT PREDICTION
# ==========================================

if prediction == 0:

    direction = "DOWN"

    probability = probabilities[0]

elif prediction == 1:

    direction = "NEUTRAL"

    probability = probabilities[1]

else:

    direction = "UP"

    probability = probabilities[2]


# ==========================================
# 28. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.4")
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


print()
print("--------------------------------")
print("TARGET DISTRIBUTION")
print("--------------------------------")

print(
    f"DOWN: "
    f"{down_percentage:.2%}"
)

print(
    f"NEUTRAL: "
    f"{neutral_percentage:.2%}"
)

print(
    f"UP: "
    f"{up_percentage:.2%}"
)


print()
print("--------------------------------")
print("WALK-FORWARD RESULTS")
print("--------------------------------")


for model_name, average in (
    average_results.items()
):

    print(
        f"{model_name}: "
        f"{average:.2%}"
    )


print()

print(
    f"Best model: "
    f"{best_model_name}"
)


print()
print("--------------------------------")
print("FINAL TEST")
print("--------------------------------")

print(
    f"Accuracy: "
    f"{final_accuracy:.2%}"
)


print()
print("Confusion Matrix:")

print(matrix)


print()
print("--------------------------------")
print("NEXT TRADING DAY")
print("--------------------------------")

print(
    f"Prediction: "
    f"{direction}"
)

print(
    f"Probability: "
    f"{probability:.2%}"
)


print()
print("================================")