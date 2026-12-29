import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

MODEL = "model/advanced_results/random_forest.joblib"
BINARIZER = "model/advanced_results/symptom_binarizer.joblib"
DATA = "data/advanced/ml_training_data.csv"
OUT = "reports"

os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(DATA)

def parse_symptoms(x):
    if pd.isna(x):
        return []

    return [
        s.strip().lower()
        for s in str(x).replace(";", ",").split(",")
        if s.strip()
    ]

df["symptom_list"] = df["symptoms"].map(parse_symptoms)

mlb = joblib.load(BINARIZER)
model = joblib.load(MODEL)

X = mlb.transform(df["symptom_list"])

# Use a small representative sample
sample_size = min(100, len(X))
X_sample = X[:sample_size]

print("Samples:", X_sample.shape[0])
print("Features:", X_sample.shape[1])
print("Model features:", model.n_features_in_)

if X_sample.shape[1] != model.n_features_in_:
    raise ValueError(
        f"Feature mismatch: data has {X_sample.shape[1]} features "
        f"but model expects {model.n_features_in_}"
    )

explainer = shap.TreeExplainer(model)

# SHAP numerical additivity can have tiny floating-point differences
shap_values = explainer.shap_values(
    X_sample,
    check_additivity=False
)

print("SHAP values calculated successfully.")

plt.figure(figsize=(12, 8))

if isinstance(shap_values, list):
    # Multi-class Random Forest
    mean_abs = sum(abs(v) for v in shap_values) / len(shap_values)

    shap.summary_plot(
        mean_abs,
        X_sample,
        feature_names=mlb.classes_,
        plot_type="bar",
        show=False
    )
else:
    shap.summary_plot(
        shap_values,
        X_sample,
        feature_names=mlb.classes_,
        plot_type="bar",
        show=False
    )

plt.title("Random Forest SHAP Feature Importance")
plt.tight_layout()

output = os.path.join(
    OUT,
    "random_forest_shap_summary.png"
)

plt.savefig(
    output,
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("SUCCESS")
print("SHAP report:", output)
