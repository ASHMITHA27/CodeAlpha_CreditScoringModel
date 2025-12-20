import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

print("Starting Credit Scoring Model...\n")

# -----------------------------
# DATASET (Bigger & Balanced)
# -----------------------------
data = {
    "income": [50000,60000,35000,80000,20000,90000,40000,70000,55000,65000,30000,85000],
    "debts": [5000,10000,15000,2000,18000,3000,12000,4000,6000,8000,16000,2500],
    "payment_history": [1,1,0,1,0,1,0,1,1,1,0,1],
    "credit_score": [700,720,650,780,600,800,640,760,710,730,620,790],
    "loan_default": [0,0,1,0,1,0,1,0,0,0,1,0]
}

df = pd.DataFrame(data)
print("Dataset loaded successfully\n")

# -----------------------------
# FEATURE ENGINEERING
# -----------------------------
df["debt_income_ratio"] = df["debts"] / df["income"]

X = df.drop("loan_default", axis=1)
y = df["loan_default"]

# -----------------------------
# TRAIN TEST SPLIT (IMPORTANT FIX)
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# -----------------------------
# SCALING
# -----------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -----------------------------
# MODELS
# -----------------------------
models = [
    LogisticRegression(),
    DecisionTreeClassifier(max_depth=4),
    RandomForestClassifier(n_estimators=50, random_state=42)
]

# -----------------------------
# TRAIN & EVALUATE
# -----------------------------
for model in models:
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("Model:", model.__class__.__name__)
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall   :", recall_score(y_test, y_pred, zero_division=0))
    print("F1 Score :", f1_score(y_test, y_pred, zero_division=0))
    print("ROC-AUC  :", roc_auc_score(y_test, y_prob))
    print("-" * 40)

print("\nProgram finished successfully.")
