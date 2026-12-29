import pandas as pd
import matplotlib.pyplot as plt

INPUT = "model/advanced_results/random_forest_confusion_matrix.csv"
OUTPUT = "reports/random_forest_confusion_matrix.png"

df = pd.read_csv(INPUT)

# Remove possible index column
if df.columns[0].lower() in ["", "unnamed: 0"]:
    df = df.iloc[:, 1:]

matrix = df.values

plt.figure(figsize=(14, 12))
plt.imshow(matrix, aspect="auto")
plt.colorbar(label="Count")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Random Forest Confusion Matrix")
plt.tight_layout()
plt.savefig(OUTPUT, dpi=200)
plt.close()

print("Saved:", OUTPUT)
