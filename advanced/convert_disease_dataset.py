import pandas as pd

INPUT = "data/advanced/Final_Augmented_dataset_Diseases_and_Symptoms.csv"
OUTPUT = "data/advanced/disease_catalog_773.csv"

print("Reading dataset...")
df = pd.read_csv(INPUT)

print("Rows:", len(df))
print("Columns:", len(df.columns))

symptom_cols = [c for c in df.columns if c != "diseases"]

def get_symptoms(row):
    symptoms = []

    for col in symptom_cols:
        value = row[col]

        if pd.notna(value):
            try:
                present = float(value) != 0
            except (ValueError, TypeError):
                present = str(value).strip().lower() not in {
                    "", "0", "false", "no", "nan"
                }

            if present:
                symptoms.append(col)

    return ", ".join(symptoms)

print("Converting symptoms...")
df["disease"] = df["diseases"].astype(str).str.strip()
df["symptoms"] = df.apply(get_symptoms, axis=1)

def merge_symptoms(series):
    all_symptoms = set()

    for value in series:
        for symptom in str(value).split(","):
            symptom = symptom.strip()
            if symptom:
                all_symptoms.add(symptom)

    return ", ".join(sorted(all_symptoms))

print("Combining duplicate diseases...")

catalog = (
    df.groupby(df["disease"].str.casefold(), as_index=False)
    .agg(
        disease=("disease", "first"),
        symptoms=("symptoms", merge_symptoms)
    )
)

catalog = catalog[["disease", "symptoms"]]

catalog.to_csv(OUTPUT, index=False)

print()
print("SUCCESS")
print("Output:", OUTPUT)
print("Unique diseases:", len(catalog))
