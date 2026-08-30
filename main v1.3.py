import yfinance as yf
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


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
    print(f"Could not find stock data for {ticker}.")
    print("Check that the ticker symbol is correct.")
    exit()


# ==========================================
# 4. CLEAN COLUMN NAMES
# ==========================================

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)


# ==========================================
# 5. CREATE TARGET
# ==========================================

df["Tomorrow"] = df["Close"].shift(-1)

df["Target"] = (
    df["Tomorrow"] > df["Close"]
).astype(int)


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
# 7. RELATIVE PRICE FEATURES
# ==========================================

# Daily percentage return
df["Daily_Return"] = (
    df["Close"].pct_change()
)


# 5-day percentage return
df["Return_5D"] = (
    df["Close"].pct_change(5)
)


# 10-day percentage return
df["Return_10D"] = (
    df["Close"].pct_change(10)
)


# Close relative to moving averages
df["Close_vs_SMA5"] = (
    df["Close"] / df["SMA_5"] - 1
)

df["Close_vs_SMA20"] = (
    df["Close"] / df["SMA_20"] - 1
)

df["Close_vs_SMA50"] = (
    df["Close"] / df["SMA_50"] - 1
)


# ==========================================
# 8. DAILY PRICE RANGE
# ==========================================

df["High_Low_Range"] = (
    (df["High"] - df["Low"])
    / df["Close"]
)


# ==========================================
# 9. OPEN / CLOSE MOVEMENT
# ==========================================

df["Open_Close_Change"] = (
    (df["Close"] - df["Open"])
    / df["Open"]
)


# ==========================================
# 10. VOLUME FEATURES
# ==========================================

df["Volume_Avg_5"] = (
    df["Volume"].rolling(5).mean()
)

df["Volume_Ratio"] = (
    df["Volume"] / df["Volume_Avg_5"]
)


# ==========================================
# 11. FEATURES FOR MODEL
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
# 12. REMOVE MISSING DATA
# ==========================================

df = df.dropna()


# ==========================================
# 13. WALK-FORWARD VALIDATION
# ==========================================

print()
print("Running walk-forward validation...")
print()


test_periods = [

    ("2021-01-01", "2022-01-01"),

    ("2022-01-01", "2023-01-01"),

    ("2023-01-01", "2024-01-01"),

    ("2024-01-01", "2025-01-01"),

    ("2025-01-01", "2026-01-01")

]


accuracies = []


for test_start, test_end in test_periods:

    train = df[
        df.index < test_start
    ]

    test = df[
        (df.index >= test_start)
        & (df.index < test_end)
    ]


    X_train = train[features]

    y_train = train["Target"]

    X_test = test[features]

    y_test = test["Target"]


    # Create model
    model = RandomForestClassifier(

        n_estimators=300,

        min_samples_split=10,

        random_state=42,

        n_jobs=-1

    )


    # Train
    model.fit(
        X_train,
        y_train
    )


    # Predict
    predictions = model.predict(
        X_test
    )


    # Accuracy
    accuracy = accuracy_score(
        y_test,
        predictions
    )


    accuracies.append(accuracy)


    print(
        f"{test_start[:4]}: "
        f"{accuracy:.2%}"
    )


# ==========================================
# 14. AVERAGE WALK-FORWARD ACCURACY
# ==========================================

average_accuracy = sum(
    accuracies
) / len(accuracies)


# ==========================================
# 15. FINAL TRAIN / TEST
# ==========================================

train = df[
    df.index < "2025-01-01"
]

test = df[
    df.index >= "2025-01-01"
]


X_train = train[features]

y_train = train["Target"]

X_test = test[features]

y_test = test["Target"]


# ==========================================
# 16. TRAIN FINAL MODEL
# ==========================================

model = RandomForestClassifier(

    n_estimators=300,

    min_samples_split=10,

    random_state=42,

    n_jobs=-1

)


print()
print("Training final model...")

model.fit(
    X_train,
    y_train
)


# ==========================================
# 17. FINAL TEST
# ==========================================

predictions = model.predict(
    X_test
)


final_accuracy = accuracy_score(
    y_test,
    predictions
)


# ==========================================
# 18. BASELINE
# ==========================================

baseline_predictions = [
    1
] * len(y_test)


baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)


# ==========================================
# 19. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    y_test,
    predictions
)


# ==========================================
# 20. MOST RECENT DATA
# ==========================================

latest_data = df[
    features
].iloc[-1:]


latest_date = df.index[-1]


latest_price = df[
    "Close"
].iloc[-1]


# ==========================================
# 21. NEXT-DAY PREDICTION
# ==========================================

next_prediction = model.predict(
    latest_data
)[0]


next_probability = model.predict_proba(
    latest_data
)[0]


if next_prediction == 1:

    direction = "UP"

    probability = next_probability[1]

else:

    direction = "DOWN"

    probability = next_probability[0]


# ==========================================
# 22. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.3")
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
print("WALK-FORWARD PERFORMANCE")
print("--------------------------------")

print(
    f"Average accuracy: "
    f"{average_accuracy:.2%}"
)

print()

print("--------------------------------")
print("FINAL TEST PERFORMANCE")
print("--------------------------------")

print(
    f"Random Forest accuracy: "
    f"{final_accuracy:.2%}"
)

print(
    f"Baseline accuracy: "
    f"{baseline_accuracy:.2%}"
)

print()

print("Confusion Matrix:")

print(matrix)

print()

print("--------------------------------")
print("NEXT TRADING DAY")
print("--------------------------------")

print(
    f"Prediction: {direction}"
)

print(
    f"Probability: {probability:.2%}"
)

print()

print("================================")