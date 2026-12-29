# Advanced MSc Data Science Layer

This folder contains the research/evaluation layer for the capstone.

## Included
- `evaluate_models.py`: Logistic Regression, SVM, Random Forest and optional XGBoost comparison.
- `train_model_advanced.py`: advanced experiment scaffold.
- `build_1000_disease_catalog.py`: validates and deduplicates external disease/symptom sources and refuses to fabricate a 1,000-class catalog.

## Required reporting
Accuracy, weighted and macro Precision/Recall/F1, 5-fold stratified cross-validation, confusion matrix, disease-wise metrics, and top-k accuracy where probabilities are available.

## Clinical data rule
The current Flask inference model remains the verified 63-disease synthetic baseline. The 1,000-disease target must only be activated after appropriately licensed or institutionally authorized data has been assembled, normalized, deduplicated and independently evaluated.
