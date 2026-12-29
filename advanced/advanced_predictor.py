import os
import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model", "advanced_results")

MODEL = joblib.load(os.path.join(MODEL_DIR, "random_forest.joblib"))
BINARIZER = joblib.load(os.path.join(MODEL_DIR, "symptom_binarizer.joblib"))
LABEL_ENCODER = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))


def predict_diseases(symptoms, top_n=5):
    """
    Predict diseases from a list of symptom names.

    The advanced Random Forest model uses 107 symptom features.
    """

    if not symptoms:
        raise ValueError("At least one symptom is required.")

    symptoms = [str(s).strip() for s in symptoms]

    known_symptoms = set(BINARIZER.classes_)
    valid_symptoms = [s for s in symptoms if s in known_symptoms]

    if not valid_symptoms:
        raise ValueError("None of the supplied symptoms are recognized.")

    X = BINARIZER.transform([valid_symptoms])

    probabilities = MODEL.predict_proba(X)[0]
    class_ids = np.argsort(probabilities)[::-1][:top_n]

    predictions = []

    for class_id in class_ids:
        disease = LABEL_ENCODER.inverse_transform([class_id])[0]
        probability = float(probabilities[class_id])

        predictions.append({
            "disease": disease,
            "confidence": round(probability * 100, 2)
        })

    return predictions
