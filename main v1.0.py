import yfinance as yf
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# ==========================================
# 1. DOWNLOAD STOCK DATA
# ==========================================

ticker = "AAPL"

df = yf.download(
    ticker,
    start="2015-01-01",
    end="2026-01-01",
    auto_adjust=True
)


# ==========================================
# 2. CLEAN DATA
# ==========================================

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)


# ==========================================
# 3. CREATE TARGET
# ==========================================

df["Tomorrow"] = df["Close"].shift(-1)

df["Target"] = (
    df["Tomorrow"] > df["Close"]
).astype(int)


# ==========================================
# 4. FEATURES
# ==========================================

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume"
]


# ==========================================
# 5. REMOVE MISSING DATA
# ==========================================

df = df.dropna()


# ==========================================
# 6. TRAIN / TEST SPLIT
# ==========================================

train = df[df.index < "2025-01-01"]

test = df[df.index >= "2025-01-01"]


X_train = train[features]
y_train = train["Target"]

X_test = test[features]
y_test = test["Target"]


# ==========================================
# 7. CREATE MODEL
# ==========================================

model = RandomForestClassifier(
    n_estimators=200,
    min_samples_split=10,
    random_state=42
)


# ==========================================
# 8. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)


# ==========================================
# 9. MAKE PREDICTIONS
# ==========================================

predictions = model.predict(X_test)


# ==========================================
# 10. EVALUATE
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)

print()
print("==============================")
print(" STOCK PREDICTOR")
print("==============================")
print(f"Stock: {ticker}")
print(f"Training samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")
print(f"Accuracy: {accuracy:.2%}")
print("==============================")


# ==========================================
# 11. SHOW RECENT PREDICTIONS
# ==========================================

probabilities = model.predict_proba(X_test)

results = test[["Close", "Tomorrow", "Target"]].copy()

results["Prediction"] = predictions

results["Down Probability"] = probabilities[:, 0]

results["Up Probability"] = probabilities[:, 1]

print()
print(results.tail(10))
