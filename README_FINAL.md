# SRM AI Healthcare Symptom Analysis & Doctor Appointment System

## Final MSc Data Science Capstone
**Advanced MSc Data Science Capstone Project: AI-Based Healthcare Symptom Analysis, Disease Prediction, Specialist Recommendation and Doctor Appointment Management System**

### Current verified working baseline
- 107 symptoms
- 63 disease classes
- 16 departments
- 43 prototype doctors
- Patient age, gender and symptom duration
- Random Forest prediction
- Top-3 prediction candidates
- Feature-importance explanation
- Specialist recommendation
- Flask web interface
- SQLite appointment booking
- OPD-based slots
- Database-level double-booking protection
- AI chatbot integration from the existing project

### Advanced research layer
- Logistic Regression, SVM, Random Forest and optional XGBoost comparison
- Stratified cross-validation
- Accuracy, Precision, Recall and F1
- Disease-wise reports and confusion matrices
- SHAP dependency for deeper explainability
- 200 synthetic specialty/service directory entries
- 500 synthetic/demo doctor directory entries
- 1,000-disease catalog builder that refuses to fabricate disease relationships

### Important
The 1,000-disease target is a data-validation target, not a claim that the current model predicts 1,000 diseases. The current inference model remains the existing verified 63-class synthetic prototype until appropriately licensed or institutionally authorized data is assembled and independently evaluated.

The 500-doctor and 200-specialty directories are synthetic/demo data and must not be represented as real hospital staff or services.

## Run
```bash
python -m venv .venv
source .venv/bin/activate       # macOS/Linux
pip install -r requirements_final.txt
python app.py
```
Open `http://127.0.0.1:5000`.

## Main pages
- `/` symptom analysis
- `/doctors` specialist directory
- `/appointments` appointment records
- `/dashboard` analytics dashboard
- `/chat` existing chatbot interface

## Model evaluation
Example:
```bash
python advanced/evaluate_models.py --input data/symptom_disease_data.csv
```
If the dataset uses `disease,symptoms`, the evaluator uses the symptom-list format. If it is the existing wide format, it uses the 0/1 symptom columns.

## 1,000-disease expansion
Use:
```bash
python advanced/build_1000_disease_catalog.py --inputs SOURCE1.csv SOURCE2.csv --output data/advanced/disease_catalog_1000.csv
```
The script checks for at least 1,000 unique disease labels and stops instead of inventing missing clinical relationships.

## Academic accuracy statement
Do not write “100% accurate” or treat model confidence as medical certainty. Report held-out test performance, cross-validation, macro/weighted metrics, disease-wise performance and calibration/confidence analysis. The system is a decision-support prototype and does not replace professional diagnosis.

## Data governance
For real SRM Global Hospital data, obtain written institutional permission and the required ethics/privacy approvals, use de-identified data, restrict access, and document data provenance.
