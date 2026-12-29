import os
import pandas as pd
import matplotlib.pyplot as plt

INPUT = "model/advanced_results/model_comparison.csv"
OUT = "reports"

os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(INPUT)

# Accuracy comparison
plt.figure(figsize=(10, 6))
plt.bar(df["model"], df["accuracy"] * 100)
plt.ylabel("Accuracy (%)")
plt.xlabel("Model")
plt.title("Disease Prediction Model Accuracy Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_accuracy_comparison.png"), dpi=200)
plt.close()

# F1 comparison
plt.figure(figsize=(10, 6))
plt.bar(df["model"], df["f1_weighted"] * 100)
plt.ylabel("Weighted F1-score (%)")
plt.xlabel("Model")
plt.title("Weighted F1-score Comparison")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "model_f1_comparison.png"), dpi=200)
plt.close()

print("Evaluation plots created successfully.")
print("Saved in:", OUT)
