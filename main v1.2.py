import yfinance as yf
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix


# ==========================================
# 1. ASK FOR STOCK TICKER
# ==========================================

ticker = input("Enter stock ticker (example: AAPL): ").upper().strip()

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

# Tomorrow's closing price
df["Tomorrow"] = df["Close"].shift(-1)

# 1 = price goes up tomorrow
# 0 = price goes down tomorrow
df["Target"] = (
    df["Tomorrow"] > df["Close"]
).astype(int)


# ==========================================
# 6. CREATE NEW FEATURES
# ==========================================

# ------------------------------------------
# DAILY RETURN
# ------------------------------------------

df["Daily_Return"] = df["Close"].pct_change()


# ------------------------------------------
# 5-DAY RETURN
# ------------------------------------------

df["Return_5D"] = (
    df["Close"].pct_change(5)
)


# ------------------------------------------
# 10-DAY RETURN
# ------------------------------------------

df["Return_10D"] = (
    df["Close"].pct_change(10)
)


# ------------------------------------------
# MOVING AVERAGES
# ------------------------------------------

df["SMA_5"] = (
    df["Close"].rolling(5).mean()
)

df["SMA_20"] = (
    df["Close"].rolling(20).mean()
)

df["SMA_50"] = (
    df["Close"].rolling(50).mean()
)


# ------------------------------------------
# VOLUME AVERAGE
# ------------------------------------------

df["Volume_Avg_5"] = (
    df["Volume"].rolling(5).mean()
)


# ------------------------------------------
# VOLUME RATIO
# ------------------------------------------

df["Volume_Ratio"] = (
    df["Volume"] / df["Volume_Avg_5"]
)


# ==========================================
# 7. FEATURES USED BY THE MODEL
# ==========================================

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",

    "Daily_Return",
    "Return_5D",
    "Return_10D",

    "SMA_5",
    "SMA_20",
    "SMA_50",

    "Volume_Avg_5",
    "Volume_Ratio"
]


# ==========================================
# 8. REMOVE MISSING DATA
# ==========================================

df = df.dropna()


# ==========================================
# 9. TRAIN / TEST SPLIT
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
# 10. CREATE MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=300,
    min_samples_split=10,
    random_state=42,
    n_jobs=-1
)


# ==========================================
# 11. TRAIN MODEL
# ==========================================

print("Training model...")

model.fit(
    X_train,
    y_train
)


# ==========================================
# 12. TEST MODEL
# ==========================================

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)


# ==========================================
# 13. BASELINE
# ==========================================

# Predict UP every day
baseline_predictions = [1] * len(y_test)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_predictions
)


# ==========================================
# 14. CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    y_test,
    predictions
)


# ==========================================
# 15. GET MOST RECENT DATA
# ==========================================

latest_data = df[features].iloc[-1:]

latest_date = df.index[-1]

latest_price = df["Close"].iloc[-1]


# ==========================================
# 16. PREDICT NEXT TRADING DAY
# ==========================================

next_prediction = model.predict(
    latest_data
)[0]

next_probability = model.predict_proba(
    latest_data
)[0]


# ==========================================
# 17. DETERMINE RESULT
# ==========================================

if next_prediction == 1:

    direction = "UP"

    probability = next_probability[1]

else:

    direction = "DOWN"

    probability = next_probability[0]


# ==========================================
# 18. DISPLAY RESULTS
# ==========================================

print()
print("================================")
print("       STOCK PREDICTOR 1.2")
print("================================")

print(f"Stock: {ticker}")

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
print("MODEL PERFORMANCE")
print("--------------------------------")

print(
    f"Random Forest accuracy: "
    f"{accuracy:.2%}"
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