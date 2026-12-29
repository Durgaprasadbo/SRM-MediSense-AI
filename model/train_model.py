"""
Trains the v2 disease prediction model — now using symptom checkboxes PLUS
patient age, gender, and symptom duration as additional predictive features.

Saves: disease_model.pkl, label_encoder.pkl, feature_columns.pkl,
       symptom_columns.pkl, gender_encoder.pkl
"""

import pandas as pd
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "symptom_disease_data.csv")
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

df = pd.read_csv(DATA_PATH)

symptom_columns = [c for c in df.columns if c not in
                   ("age", "gender", "symptom_duration_days", "disease", "department")]

# Encode gender as a numeric feature
gender_encoder = LabelEncoder()
df["gender_encoded"] = gender_encoder.fit_transform(df["gender"])

feature_columns = symptom_columns + ["age", "gender_encoded", "symptom_duration_days"]

X = df[feature_columns]
y_raw = df["disease"]

le = LabelEncoder()
y = le.fit_transform(y_raw)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=120,
    max_depth=11,
    random_state=42,
    class_weight="balanced"
)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {acc:.4f}\n")
print("Classification Report (first few classes shown):")
report = classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0, output_dict=True)
macro_f1 = report["macro avg"]["f1-score"]
weighted_f1 = report["weighted avg"]["f1-score"]
print(f"Macro F1: {macro_f1:.4f} | Weighted F1: {weighted_f1:.4f}")

# Feature importance
importances = pd.Series(model.feature_importances_, index=feature_columns)
print("\nTop 15 most predictive features overall:")
print(importances.sort_values(ascending=False).head(15))

# Save artifacts
with open(os.path.join(MODEL_DIR, "disease_model.pkl"), "wb") as f:
    pickle.dump(model, f)
with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "wb") as f:
    pickle.dump(le, f)
with open(os.path.join(MODEL_DIR, "gender_encoder.pkl"), "wb") as f:
    pickle.dump(gender_encoder, f)
with open(os.path.join(MODEL_DIR, "symptom_columns.pkl"), "wb") as f:
    pickle.dump(symptom_columns, f)
with open(os.path.join(MODEL_DIR, "feature_columns.pkl"), "wb") as f:
    pickle.dump(feature_columns, f)

print("\nSaved: disease_model.pkl, label_encoder.pkl, gender_encoder.pkl, "
      "symptom_columns.pkl, feature_columns.pkl")
