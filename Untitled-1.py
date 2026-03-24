# ==============================
# TELCO CUSTOMER CHURN ANALYSIS
# ==============================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

print("="*50)
print("TELCO CUSTOMER CHURN ANALYSIS")
print("="*50)

# ==============================
# 1. LOAD DATA
# ==============================
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print("\n✅ Data Loaded")
print("Shape:", df.shape)

# ==============================
# 2. DATA CLEANING
# ==============================
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("\nMissing Values:\n", df.isnull().sum())

df = df.dropna()

print("\nShape after cleaning:", df.shape)

# Drop unnecessary column
df = df.drop("customerID", axis=1)

# ==============================
# 3. EDA (INSIGHTS)
# ==============================

print("\n=== CHURN DISTRIBUTION ===")
print(df["Churn"].value_counts())
print(df["Churn"].value_counts(normalize=True) * 100)

print("\n=== CHURN BY CONTRACT ===")
print(pd.crosstab(df["Contract"], df["Churn"], normalize="index") * 100)

# Tenure grouping (ONLY for analysis)
df["tenure_group"] = pd.cut(df["tenure"], bins=[0,12,24,48,60,100],
                           labels=["0-1yr","1-2yr","2-4yr","4-5yr","5+yr"])

print("\n=== CHURN BY TENURE ===")
print(pd.crosstab(df["tenure_group"], df["Churn"], normalize="index") * 100)

print("\n=== MONTHLY CHARGES BY CHURN ===")
print(df.groupby("Churn")["MonthlyCharges"].describe())

print("\n=== CHURN BY PAYMENT METHOD ===")
print(pd.crosstab(df["PaymentMethod"], df["Churn"], normalize="index") * 100)

# ==============================
# 4. PREPARE FOR MODEL
# ==============================

# ❗ REMOVE EDA column (IMPORTANT FIX)
if "tenure_group" in df.columns:
    df = df.drop("tenure_group", axis=1)

# Encode categorical variables
le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == "object":
        df[col] = le.fit_transform(df[col])

# ==============================
# 5. TRAIN TEST SPLIT
# ==============================
X = df.drop("Churn", axis=1)
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# 6. MODEL TRAINING
# ==============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# ==============================
# 7. MODEL EVALUATION
# ==============================
y_pred = model.predict(X_test)

print("\n=== MODEL PERFORMANCE ===")

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

roc = roc_auc_score(y_test, y_pred)
print("\nROC-AUC Score:", roc)

# ==============================
# 8. FEATURE IMPORTANCE
# ==============================
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.coef_[0]
})

importance = importance.sort_values(by="Importance", ascending=False)

print("\n=== TOP FEATURES DRIVING CHURN ===")
print(importance.head(10))

print("\n✅ PROJECT COMPLETED SUCCESSFULLY")





import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folder for images
os.makedirs("images", exist_ok=True)

# -----------------------------
# 1. Churn Distribution
# -----------------------------
sns.countplot(x="Churn", data=df)
plt.title("Churn Distribution")
plt.savefig("images/churn_distribution.png")
plt.clf()

# -----------------------------
# 2. Churn by Contract
# -----------------------------
contract_churn = pd.crosstab(df["Contract"], df["Churn"], normalize="index")
contract_churn.plot(kind="bar", stacked=True)
plt.title("Churn by Contract Type")
plt.ylabel("Percentage")
plt.savefig("images/churn_by_contract.png")
plt.clf()

# -----------------------------
# 3. Monthly Charges Distribution
# -----------------------------
sns.histplot(data=df, x="MonthlyCharges", hue="Churn", kde=True)
plt.title("Monthly Charges vs Churn")
plt.savefig("images/monthly_charges.png")
plt.clf()

# -----------------------------
# 4. Tenure vs Churn
# -----------------------------
sns.boxplot(x="Churn", y="tenure", data=df)
plt.title("Tenure vs Churn")
plt.savefig("images/tenure_vs_churn.png")
plt.clf()

# -----------------------------
# 5. Feature Importance
# -----------------------------
importance = importance.sort_values(by="Importance", ascending=False).head(10)

sns.barplot(x="Importance", y="Feature", data=importance)
plt.title("Top Features Driving Churn")
plt.savefig("images/feature_importance.png")
plt.clf()

print("✅ All charts saved in 'images/' folder")