"""Advanced multi-model disease prediction experiment."""

import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def parse_symptoms(x):
    if pd.isna(x):
        return []

    return [
        s.strip().lower()
        for s in str(x).replace(";", "|").replace(",", "|").split("|")
        if s.strip()
    ]


parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--outdir", default="model/advanced_results")
args = parser.parse_args()

os.makedirs(args.outdir, exist_ok=True)

df = pd.read_csv(args.input)

required = {"disease", "symptoms"}

if not required.issubset(df.columns):
    raise ValueError("Input must contain disease and symptoms columns.")

df = df.dropna(subset=["disease"]).copy()

df["symptom_list"] = df["symptoms"].map(parse_symptoms)

# Convert symptoms to binary features
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df["symptom_list"])

# Encode disease labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["disease"].astype(str))

print("Dataset rows:", len(df))
print("Disease classes:", len(label_encoder.classes_))
print("Symptom features:", len(mlb.classes_))

print("\nFirst 30 symptom features:")
print(list(mlb.classes_)[:30])

Xtr, Xte, ytr, yte = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

models = {
    "Logistic Regression": Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        (
            "model",
            LogisticRegression(
                max_iter=3000,
                C=1.0,
                solver="liblinear",
            ),
        ),
    ]),

    "SVM": LinearSVC(
        C=1.0,
        max_iter=5000,
        random_state=42,
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=400,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
}

# XGBoost
try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        objective="multi:softprob",
        num_class=len(label_encoder.classes_),
    )

except Exception as e:
    print("XGBoost unavailable:", e)


results = []

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(Xtr, ytr)

    pred = model.predict(Xte)

    precision, recall, f1, _ = precision_recall_fscore_support(
        yte,
        pred,
        average="weighted",
        zero_division=0,
    )

    accuracy = accuracy_score(yte, pred)

    results.append({
        "model": name,
        "accuracy": accuracy,
        "precision_weighted": precision,
        "recall_weighted": recall,
        "f1_weighted": f1,
    })

    filename = name.lower().replace(" ", "_") + ".joblib"

    joblib.dump(
        model,
        os.path.join(args.outdir, filename),
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))


results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(args.outdir, "model_comparison.csv"),
    index=False,
)

joblib.dump(
    mlb,
    os.path.join(args.outdir, "symptom_binarizer.joblib"),
)

joblib.dump(
    label_encoder,
    os.path.join(args.outdir, "label_encoder.joblib"),
)

metadata = {
    "rows": int(len(df)),
    "classes": int(len(label_encoder.classes_)),
    "symptoms": int(len(mlb.classes_)),
    "models": list(results_df["model"]),
}

with open(
    os.path.join(args.outdir, "experiment_metadata.json"),
    "w",
) as f:
    json.dump(metadata, f, indent=2)


print("\n================ MODEL COMPARISON ================")
print(results_df.to_string(index=False))
print("===================================================")

print("\nSaved models to:", args.outdir)
