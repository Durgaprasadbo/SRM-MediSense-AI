# SRM Symptom Checker & Doctor Recommendation System (v2 — Expanded)

A working prototype: a symptom-checklist webpage that predicts a likely disease
using a trained ML model, then recommends the right SRM Global Hospital doctor
based on the predicted disease's department.

This is a **fully functional starter build** using a synthetic dataset. Follow
Phase 2 below to swap in real, de-identified data from SRM Global Hospital.

## What's New in v2

- **107 symptoms** (up from 41), grouped into 12 body-system categories for a
  manageable checklist UI (General, Respiratory, Heart & Circulation,
  Neurological, Digestive, Urinary, Metabolic/Hormonal, Muscles/Bones/Joints,
  Skin, Ears & Eyes, Women's Health, Mental Health)
- **63 diseases** (up from 20) across **16 hospital departments**
- **Patient details as model inputs**: age, gender, and symptom duration (days)
  are now used alongside symptoms — each disease profile has a realistic
  typical age range, gender skew, and duration pattern, so the model learns
  patterns like "joint pain + swelling + duration in months + adult" → Rheumatoid
  Arthritis, vs. "joint pain + swelling + sudden onset" → Gout
- **43 doctors** across all 16 departments (up from 16 doctors / 5 departments)
- Model accuracy: **93.0%** test accuracy across 63 classes (down slightly from
  95% in v1 due to far more disease classes and more symptom overlap between
  related conditions — this is expected and realistic; report both the overall
  accuracy and the per-class breakdown in your thesis)

## Project Structure

```
disease_prediction_project/
├── app.py                        # Flask backend (routes, prediction logic)
├── data/
│   ├── generate_dataset.py       # Script that generated the synthetic dataset
│   ├── generate_doctors.py       # Script that generated the doctor directory
│   ├── symptom_disease_data.csv  # 3150 rows, 63 diseases, 107 symptoms + age/gender/duration
│   └── doctors.csv               # 43 doctors across 16 departments
├── model/
│   ├── train_model.py            # Trains RandomForest classifier
│   ├── disease_model.pkl         # Trained model (generated)
│   ├── label_encoder.pkl         # Disease label encoder (generated)
│   ├── gender_encoder.pkl        # Gender label encoder (generated)
│   ├── symptom_columns.pkl       # Ordered symptom column list (generated)
│   └── feature_columns.pkl       # Full feature list incl. age/gender/duration (generated)
├── templates/
│   ├── index.html                # Patient details + grouped symptom checklist form
│   └── result.html                # Prediction + doctor recommendation page
├── static/
│   └── style.css
└── requirements.txt
```

## How It Works

1. **`data/generate_dataset.py`** builds a synthetic dataset: 20 common diseases,
   each with realistic core + secondary symptoms, some random noise added to
   mimic real-world messy reporting (1200 rows total).
2. **`model/train_model.py`** trains a `RandomForestClassifier` (94.6% test
   accuracy on this synthetic data) and saves the model + label encoder +
   symptom column order.
3. **`app.py`** loads the trained model. When a user submits a symptom
   checklist:
   - Converts selections into a 0/1 feature vector matching training columns
   - Predicts the disease + shows top-3 candidates with confidence %
   - Looks up the disease → department mapping
   - Recommends the top doctors in that department (sorted by experience)
   - Shows which of the user's symptoms most influenced the prediction
     (explainability, using the model's feature importances)

## Running It Locally

```bash
cd disease_prediction_project
pip install -r requirements.txt

# (Model files are already trained and included, but to retrain:)
python model/train_model.py

# Start the web app
python app.py
```

Then open **http://localhost:5000** in your browser.

## IMPORTANT — Adapting This for Your Real SRM Project

This prototype uses **synthetic data** so it runs immediately. For your actual
MSc/BTech project using real SRM Global Hospital data, do the following:

### 1. Get institutional approval first
- Written permission/MoU from SRM Global Hospital administration
- SRM Institutional Ethics Committee approval if any patient data is involved

### 2. Replace the dataset
Ask the hospital records/IT team for de-identified data in this format:
- One row per patient visit
- Symptom columns as 0/1 (or a list you one-hot encode) — matching the 107
  symptom names in `symptom_disease_data.csv`, or your own real list
- `age` (integer), `gender` (Male/Female), `symptom_duration_days` (integer —
  how long the patient had symptoms before the visit)
- A `disease`/`diagnosis` column
- A `department` column (or derive it from the doctor who treated the case)

Save it as `data/symptom_disease_data.csv` with the **same column structure**,
then re-run `python model/train_model.py` — no other code changes needed.
If your real symptom list differs from the 107 used here, also update the
`SYMPTOM_GROUPS` dictionary in `app.py` so the checklist UI reflects your
actual symptom columns.

### 3. Replace the doctor directory
Update `data/doctors.csv` with real SRM Global Hospital doctors, departments,
and actual OPD timings (get this from hospital administration).

### 4. Strengthen the model (optional, for higher marks)
- Try Gradient Boosting / XGBoost and compare against Random Forest
- Add SHAP-based explainability (`pip install shap`) instead of basic feature
  importances, for a more rigorous per-prediction explanation
- Handle free-text symptom input using BioBERT if the hospital data is
  unstructured doctor notes rather than checkboxes

### 5. Have a doctor review it
Before your demo/viva, get a doctor at SRM Global Hospital to sanity-check a
sample of predictions — this is a strong point to mention in your report and
adds real credibility to the project.

## Model Performance (on synthetic data)

- **Test Accuracy:** 93.0% (across 63 disease classes)
- **Macro F1:** 0.929 | **Weighted F1:** 0.929
- `symptom_duration_days` and `age` turned out to be the two most predictive
  features overall (more predictive than any single symptom) — this is a
  strong point to highlight in your report: it shows *why* collecting patient
  demographics alongside symptoms genuinely improves prediction quality,
  rather than just adding complexity for its own sake.
- Evaluated with precision/recall/F1 per disease class (see console output of
  `train_model.py`) — report this breakdown in your thesis rather than just
  overall accuracy, since healthcare predictions need per-class scrutiny
  (recall matters most for serious conditions).

## Chat interfaces (new)

Alongside the original checklist form at `/`, this project now includes two
conversational front-ends to the same model:

- **`/chat`** — keyword/fuzzy-matching chatbot. Works out of the box, no API
  key needed. Collects symptoms, age, gender, and duration through natural
  conversation, and asks one adaptive follow-up question when the model's
  top two predictions are close.
- **`/chat-agent`** — ReAct-pattern agentic version, where Claude itself
  decides which tool to call next (record symptoms, record patient info,
  predict, recommend doctors) via the Anthropic API. Only enabled if
  `ANTHROPIC_API_KEY` is set — copy `.env.example` to `.env` and fill in your
  key to turn it on. If the key isn't set, the app runs fine without this
  route.

Both reuse the exact same trained model, encoders, and doctor lookup as the
checklist form — no retraining or data changes needed.

## Disclaimer

This tool is for educational/project purposes only and does not replace
professional medical diagnosis. Make sure this disclaimer stays visible in
your final deployed version.

## Appointment Booking Upgrade

This updated version adds:
- 96 synthetic specialist doctor records: 6 doctors in each of the existing 16 departments.
- Doctor IDs for reliable booking links.
- `/doctors` specialist directory with optional department filtering.
- `/book/<doctor_id>` appointment booking page.
- Doctor OPD-day validation and 30-minute time slots derived from the doctor's OPD timing.
- SQLite appointment storage at `data/appointments.db`.
- Duplicate protection for the same doctor, date and time slot.
- Booking confirmation with an appointment ID.
- `/appointments` project/admin view of saved bookings.
- Book Appointment buttons directly on the prediction result page.

### Important demo-data note
The doctor names, schedules, qualifications and experience in `data/doctors.csv` are synthetic placeholders for demonstration. The original project documentation also states that real SRM Global Hospital doctors and actual OPD timings should be obtained from hospital administration before using real hospital data. Do not present the synthetic directory as an official SRM doctor list.

### Run

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:5000`.
