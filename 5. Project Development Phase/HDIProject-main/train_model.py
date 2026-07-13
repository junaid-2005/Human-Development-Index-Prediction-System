import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# ===============================
# Load Dataset
# ===============================

df = pd.read_csv(
    "Dataset/Human Development Index and Components.csv",
    encoding="latin1"
)

# ===============================
# Clean Dataset
# ===============================

df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

df.columns = df.columns.str.strip()

df.rename(
    columns={
        "Human Development Index (HDI)": "HDI",
        "Gross national income (GNI) per capita": "GNI"
    },
    inplace=True
)

cols = [
    "HDI",
    "Life expectancy at birth",
    "Expected years of schooling",
    "Mean years of schooling",
    "GNI"
]

df = df[cols]

df["HDI"] = pd.to_numeric(df["HDI"], errors="coerce")
df["Life expectancy at birth"] = pd.to_numeric(
    df["Life expectancy at birth"], errors="coerce"
)
df["Expected years of schooling"] = pd.to_numeric(
    df["Expected years of schooling"], errors="coerce"
)
df["Mean years of schooling"] = pd.to_numeric(
    df["Mean years of schooling"], errors="coerce"
)

df["GNI"] = (
    df["GNI"]
    .astype(str)
    .str.replace(",", "", regex=False)
)

df["GNI"] = pd.to_numeric(df["GNI"], errors="coerce")

df.fillna(df.mean(numeric_only=True), inplace=True)

print("=" * 60)
print(df.head())
print("=" * 60)

print(df.info())

print(df.describe())

print("\nDataset Shape")
print(df.shape)

# ===============================
# Visualization
# ===============================

plt.figure(figsize=(8, 5))
sns.stripplot(
    x=df["Mean years of schooling"],
    y=df["HDI"]
)
plt.title("Mean Years of Schooling vs HDI")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
sns.stripplot(
    x=df["Life expectancy at birth"],
    y=df["HDI"]
)
plt.title("Life Expectancy vs HDI")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 6))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="Blues"
)
plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()

# ===============================
# Features
# ===============================

X = df[
    [
        "Life expectancy at birth",
        "Expected years of schooling",
        "Mean years of schooling",
        "GNI"
    ]
]

y = df["HDI"]

# ===============================
# Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# ===============================
# Model
# ===============================

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nPredictions")
print(y_pred)

print("\nActual")
print(y_test.values)

print("\nR2 Score")
print(r2_score(y_test, y_pred))

print("\nMAE")
print(mean_absolute_error(y_test, y_pred))

print("\nMSE")
print(mean_squared_error(y_test, y_pred))

sample = pd.DataFrame(
    [[72.4, 14.5, 10.2, 25000]],
    columns=X.columns
)

print("\nSample Prediction")
print(model.predict(sample))

# ===============================
# Save Model
# ===============================

os.makedirs("models", exist_ok=True)

with open("models/hdi_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel Saved Successfully")