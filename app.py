"""
SRM Symptom Checker & Doctor Recommendation System (v2)
Now includes patient age, gender, and symptom duration as prediction inputs,
alongside a much larger symptom checklist (100+ symptoms, 63 diseases,
16 hospital departments).
"""

import os
import pickle
import pandas as pd
import sqlite3
import uuid
from datetime import date, datetime, timedelta
from flask import Flask, render_template, request, redirect, url_for, flash, session
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_wtf.csrf import CSRFProtect
from dotenv import load_dotenv
from werkzeug.security import check_password_hash

# ---- Advanced ML predictor ----
from advanced.advanced_predictor import predict_diseases

load_dotenv()  # loads ANTHROPIC_API_KEY from .env, if present

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY")


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    return response


if not app.secret_key:
    raise RuntimeError("FLASK_SECRET_KEY is not configured.")

csrf = CSRFProtect(app)

limiter = Limiter(
    key_func=get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="redis://localhost:6379/0"
)

app.config.update(
    MAX_CONTENT_LENGTH=2 * 1024 * 1024,

    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.environ.get("FLASK_SESSION_SECURE", "0") == "1",
)

# ============================================================
# ADMIN AUTHENTICATION
# ============================================================

def admin_logged_in():
    return session.get("admin_authenticated") is True


@app.route("/admin/login", methods=["GET", "POST"])
@limiter.limit("5 per minute")
def admin_login():

    if admin_logged_in():
        return redirect(url_for("admin_dashboard"))

    error = None

    if request.method == "POST":

        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        expected_username = os.environ.get("ADMIN_USERNAME", "admin")
        password_hash = os.environ.get("ADMIN_PASSWORD_HASH", "")

        if (
            username == expected_username
            and password_hash
            and check_password_hash(password_hash, password)
        ):
            session.clear()
            session["admin_authenticated"] = True
            session["admin_username"] = username

            return redirect(url_for("admin_dashboard"))

        error = "Invalid username or password."

    return render_template("admin_login.html", error=error)


@app.route("/admin/logout")
def admin_logout():

    session.clear()

    return redirect(url_for("admin_login"))




# ---- Load model artifacts ----
with open(os.path.join(BASE_DIR, "model", "disease_model.pkl"), "rb") as f:
    model = pickle.load(f)
with open(os.path.join(BASE_DIR, "model", "label_encoder.pkl"), "rb") as f:
    label_encoder = pickle.load(f)
with open(os.path.join(BASE_DIR, "model", "gender_encoder.pkl"), "rb") as f:
    gender_encoder = pickle.load(f)
with open(os.path.join(BASE_DIR, "model", "symptom_columns.pkl"), "rb") as f:
    symptom_columns = pickle.load(f)
with open(os.path.join(BASE_DIR, "model", "feature_columns.pkl"), "rb") as f:
    feature_columns = pickle.load(f)

# ---- Load disease -> department mapping ----
disease_df = pd.read_csv(os.path.join(BASE_DIR, "data", "symptom_disease_data.csv"))
disease_to_department = (
    disease_df[["disease", "department"]].drop_duplicates().set_index("disease")["department"].to_dict()
)

# ---- Load doctors ----
doctors_df = pd.read_csv(os.path.join(BASE_DIR, "data", "doctors.csv"))

# ---- Appointment database ----
DB_PATH = os.path.join(BASE_DIR, "data", "appointments.db")
def init_appointment_db():
    with sqlite3.connect(DB_PATH) as con:
        con.execute("""CREATE TABLE IF NOT EXISTS appointments (
            appointment_id TEXT PRIMARY KEY, patient_name TEXT NOT NULL, phone TEXT NOT NULL,
            email TEXT, doctor_id TEXT NOT NULL, doctor_name TEXT NOT NULL, department TEXT NOT NULL,
            appointment_date TEXT NOT NULL, appointment_time TEXT NOT NULL, hospital TEXT NOT NULL,
            created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'BOOKED', UNIQUE(doctor_id, appointment_date, appointment_time)
        )""")
        con.commit()
init_appointment_db()

def _doctor_slots(opd_time):
    start, end = [datetime.strptime(x, "%H:%M") for x in opd_time.split("-")]
    slots=[]
    cur=start
    while cur < end:
        nxt=cur + timedelta(minutes=30)
        if nxt <= end:
            slots.append(f"{cur.strftime('%H:%M')}-{nxt.strftime('%H:%M')}")
        cur=nxt
    return slots

def _doctor_by_id(doctor_id):
    matches=doctors_df[doctors_df["doctor_id"].astype(str)==str(doctor_id)]
    return matches.iloc[0].to_dict() if not matches.empty else None

def _weekday_allowed(opd_days, appointment_date):
    wd=appointment_date.strftime("%a")
    if opd_days in ("Mon-Sat","Mon-Fri","Tue-Sat","Tue-Sun"):
        start,end=opd_days.split("-")
        names=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        return names.index(wd) >= names.index(start) and names.index(wd) <= names.index(end)
    return wd in opd_days.split(",")

# ---- Group symptoms by body system for a manageable checklist UI ----
SYMPTOM_GROUPS = {
    "General": ["fever", "chills", "night_sweats", "fatigue", "body_ache", "weight_loss",
                "weight_gain", "loss_of_appetite", "excessive_hunger", "malaise"],
    "Respiratory": ["cough", "persistent_cough", "blood_in_cough", "shortness_of_breath",
                    "wheezing", "chest_tightness", "nasal_congestion", "runny_nose",
                    "sneezing", "sore_throat", "hoarseness", "difficulty_swallowing", "snoring"],
    "Heart & Circulation": ["chest_pain", "palpitations", "irregular_heartbeat",
                             "high_blood_pressure_symptoms", "swelling_legs", "fainting"],
    "Neurological": ["headache", "migraine_aura", "dizziness", "vertigo", "confusion",
                      "memory_loss", "tremors", "numbness_tingling", "seizures",
                      "sensitivity_to_light", "loss_of_balance", "slurred_speech", "muscle_weakness"],
    "Digestive": ["nausea", "vomiting", "diarrhea", "constipation", "abdominal_pain",
                  "bloating", "heartburn", "acid_reflux", "blood_in_stool",
                  "abdominal_swelling", "yellowing_skin", "difficulty_digesting", "rectal_pain"],
    "Urinary": ["burning_urination", "frequent_urination", "blood_in_urine",
                "reduced_urine_output", "flank_pain", "difficulty_urinating", "urgency_urination"],
    "Metabolic / Hormonal": ["excessive_thirst", "blurred_vision", "cold_intolerance",
                              "heat_intolerance", "sweating", "hair_loss", "dry_skin",
                              "poor_wound_healing", "increased_appetite_with_weight_loss"],
    "Muscles, Bones & Joints": ["joint_pain", "joint_swelling", "back_pain", "neck_pain",
                                 "stiffness", "muscle_cramps", "bone_pain", "limited_movement",
                                 "sciatica_pain"],
    "Skin": ["rash", "itching", "hives", "dry_patches", "acne_breakout",
             "skin_redness", "blisters"],
    "Ears & Eyes": ["ear_pain", "ear_discharge", "hearing_loss", "watery_eyes", "eye_pain",
                     "eye_redness", "eye_discharge", "double_vision", "night_blindness", "tinnitus"],
    "Women's Health": ["menstrual_irregularity", "pelvic_pain", "heavy_menstrual_bleeding", "hot_flashes"],
    "Mental Health": ["anxiety_feeling", "low_mood", "insomnia", "irritability",
                       "difficulty_concentrating", "loss_of_interest"],
}

SYMPTOM_LABELS = {s: s.replace("_", " ").capitalize() for s in symptom_columns}

# ---- Chatbot blueprints (keyword-based + ReAct agent) ----
from chat_routes import chat_bp, init_chat

init_chat(
    model=model, label_encoder=label_encoder, gender_encoder=gender_encoder,
    symptom_columns=symptom_columns, feature_columns=feature_columns,
    disease_to_department=disease_to_department, doctors_df=doctors_df,
)
app.register_blueprint(chat_bp)

# The ReAct agent needs the `anthropic` package + ANTHROPIC_API_KEY set.
# Imported lazily inside this block so the app still runs fine without them
# (checklist form + keyword-based chatbot work regardless).
if os.environ.get("ANTHROPIC_API_KEY"):
    try:
        from chat_agent_routes import chat_agent_bp
        from chat_react_agent import init_agent

        init_agent(
            model=model, label_encoder=label_encoder, gender_encoder=gender_encoder,
            symptom_columns=symptom_columns, feature_columns=feature_columns,
            disease_to_department=disease_to_department, doctors_df=doctors_df,
        )
        app.register_blueprint(chat_agent_bp)
    except ImportError:
        print("NOTE: 'anthropic' package not installed — /chat-agent route disabled. "
              "Run: pip install anthropic")


def recommend_doctors(department, top_n=3):
    matches = doctors_df[doctors_df["department"] == department]
    matches = matches.sort_values("years_experience", ascending=False)
    return matches.head(top_n).to_dict(orient="records")


def get_top_symptoms(input_vector, top_k=5):
    importances = pd.Series(model.feature_importances_, index=feature_columns)
    reported = [s for s, v in zip(symptom_columns, input_vector) if v == 1]
    if not reported:
        return []
    relevant = importances.loc[reported].sort_values(ascending=False)
    return list(relevant.head(top_k).index)


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", groups=SYMPTOM_GROUPS, labels=SYMPTOM_LABELS)


@app.route("/predict", methods=["POST"])
def predict():
    selected = request.form.getlist("symptoms")
    age = request.form.get("age", "").strip()
    gender = request.form.get("gender", "Female")
    duration = request.form.get("duration", "").strip()

    errors = []

    # Validate symptoms against the application's approved symptom list.
    selected = list(dict.fromkeys(
        s for s in selected
        if s in symptom_columns
    ))

    if not selected:
        errors.append("Please select at least one valid symptom.")

    # Validate age.
    if not age.isdigit() or not (1 <= int(age) <= 119):
        errors.append("Please enter a valid age (1-119).")

    # Validate symptom duration.
    if not duration.isdigit() or int(duration) < 0 or int(duration) > 3650:
        errors.append("Please enter a valid symptom duration (0-3650 days).")

    # Validate gender against the trained encoder.
    valid_genders = list(gender_encoder.classes_)
    if gender not in valid_genders:
        errors.append("Please select a valid gender.")

    if errors:
        return render_template("index.html", groups=SYMPTOM_GROUPS, labels=SYMPTOM_LABELS,
                                error=" ".join(errors))

    symptom_vector = [1 if s in selected else 0 for s in symptom_columns]
    gender_encoded = gender_encoder.transform([gender])[0]

    full_input = symptom_vector + [int(age), gender_encoded, int(duration)]
    X_input = pd.DataFrame([full_input], columns=feature_columns)

    probs = model.predict_proba(X_input)[0]
    top_idx = probs.argsort()[::-1][:3]
    top_diseases = [
        {"disease": label_encoder.inverse_transform([i])[0], "confidence": round(probs[i] * 100, 1)}
        for i in top_idx
    ]

    predicted_disease = top_diseases[0]["disease"]
    department = disease_to_department.get(predicted_disease, "General Medicine")
    doctors = recommend_doctors(department)
    key_symptoms = get_top_symptoms(symptom_vector)

    # ---- Advanced ML Top-5 predictions ----
    try:
        advanced_symptoms = [s for s in selected if s in symptom_columns]
        advanced_top_diseases = predict_diseases(advanced_symptoms, top_n=5)
    except Exception as e:
        print(f"Advanced prediction error: {e}")
        advanced_top_diseases = []

    return render_template(
        "result.html",
        top_diseases=top_diseases,
        advanced_top_diseases=advanced_top_diseases,
        department=department,
        doctors=doctors,
        selected_symptoms=[SYMPTOM_LABELS[s] for s in selected],
        key_symptoms=[SYMPTOM_LABELS[s] for s in key_symptoms],
        patient_age=age,
        patient_gender=gender,
        patient_duration=duration,
    )



@app.route("/doctors")
def doctors_page():
    department = request.args.get("department", "").strip()
    df = doctors_df
    if department:
        df = df[df["department"] == department]
    doctors = df.sort_values(["department", "years_experience"], ascending=[True, False]).to_dict(orient="records")
    return render_template("doctors.html", doctors=doctors, department=department)

@app.route("/book/<doctor_id>", methods=["GET", "POST"])
def book_appointment(doctor_id):
    doctor = _doctor_by_id(doctor_id)
    if not doctor:
        return "Doctor not found", 404
    slots = _doctor_slots(doctor["opd_time"])
    error = None
    if request.method == "POST":
        patient_name = request.form.get("patient_name", "").strip()
        phone = request.form.get("phone", "").strip()
        email = request.form.get("email", "").strip()
        appointment_date = request.form.get("appointment_date", "").strip()
        appointment_time = request.form.get("appointment_time", "").strip()

        error = None

        if len(patient_name) > 100:
            error = "Patient name is too long."

        elif not patient_name or not all(
            ch.isalpha() or ch in " .'-"
            for ch in patient_name
        ):
            error = "Please enter a valid patient name."

        elif len(phone) > 25:
            error = "Phone number is too long."

        elif not phone or not all(
            ch.isdigit() or ch in "+ ()-"
            for ch in phone
        ) or sum(ch.isdigit() for ch in phone) < 10:
            error = "Please enter a valid phone number."

        elif len(email) > 150:
            error = "Email address is too long."

        elif email and (
            "@" not in email
            or "." not in email.split("@")[-1]
        ):
            error = "Please enter a valid email address."

        else:
            try:
                appt_date = datetime.strptime(
                    appointment_date,
                    "%Y-%m-%d"
                ).date()
            except ValueError:
                appt_date = None

            if not appointment_date or not appt_date:
                error = "Please select a valid appointment date."

            elif appt_date < date.today():
                error = "Please choose today or a future appointment date."

            elif appointment_time not in slots:
                error = "Please select a valid appointment time slot."

            elif not _weekday_allowed(
                str(doctor["opd_days"]),
                appt_date
            ):
                error = (
                    f"This doctor is not scheduled on "
                    f"{appt_date.strftime('%A')}. "
                    f"OPD days: {doctor['opd_days']}."
                )

        if error:
            return render_template(
                "book.html",
                doctor=doctor,
                slots=slots,
                error=error
            )

        appointment_id="APT-"+uuid.uuid4().hex[:8].upper()
        appointment_id="APT-"+uuid.uuid4().hex[:8].upper()
        try:
            with sqlite3.connect(DB_PATH) as con:
                con.execute("""INSERT INTO appointments VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (appointment_id, patient_name, phone, email, doctor["doctor_id"], doctor["doctor_name"],
                     doctor["department"], appointment_date, appointment_time, doctor["hospital"],
                     datetime.now().isoformat(timespec="seconds"), "BOOKED"))
                con.commit()
            return render_template("confirmation.html", appointment={
                "appointment_id": appointment_id,
                "patient_name": patient_name,
                "doctor_name": doctor["doctor_name"],
                "department": doctor["department"],
                "appointment_date": appointment_date,
                "appointment_time": appointment_time,
                "hospital": doctor["hospital"]
            })
        except sqlite3.IntegrityError:
            error="That time slot is already booked. Please choose another slot."
    return render_template("book.html", doctor=doctor, slots=slots, today=date.today().isoformat(), error=error)

@app.route("/appointments")
def appointments():
    # Demo/admin view for the project. In a production deployment, protect this route with authentication.
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory=sqlite3.Row
        rows=[dict(r) for r in con.execute("SELECT * FROM appointments ORDER BY appointment_date, appointment_time").fetchall()]
    return render_template("appointments.html", appointments=rows)

@app.route("/admin")
def admin_dashboard():

    if not admin_logged_in():
        return redirect(url_for("admin_login"))

    with sqlite3.connect(DB_PATH) as con:

        con.row_factory = sqlite3.Row

        total_appointments = con.execute(
            "SELECT COUNT(*) FROM appointments"
        ).fetchone()[0]

        booked_appointments = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status = 'BOOKED'"
        ).fetchone()[0]

        completed_appointments = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status = 'COMPLETED'"
        ).fetchone()[0]

        cancelled_appointments = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status = 'CANCELLED'"
        ).fetchone()[0]

        recent_appointments = con.execute(
            """
            SELECT *
            FROM appointments
            ORDER BY created_at DESC
            LIMIT 10
            """
        ).fetchall()

        department_counts = con.execute(
            """
            SELECT department, COUNT(*) AS count
            FROM appointments
            GROUP BY department
            ORDER BY count DESC
            """
        ).fetchall()

    return render_template(
        "admin_dashboard.html",

        admin_username=session.get("admin_username", "admin"),

        total_doctors=len(doctors_df),

        total_appointments=total_appointments,

        booked_appointments=booked_appointments,

        completed_appointments=completed_appointments,

        cancelled_appointments=cancelled_appointments,

        total_departments=int(
            disease_df["department"].nunique()
        ),

        model_diseases=len(label_encoder.classes_),

        model_symptoms=len(symptom_columns),

        recent_appointments=recent_appointments,

        department_counts=department_counts,
    )



if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)

# ================= ADVANCED MSc CAPSTONE EXTENSIONS =================

@app.route('/doctor-login', methods=['GET', 'POST'])
@limiter.limit("5 per minute")
def doctor_login():
    if session.get("doctor_authenticated"):
        return redirect(url_for("doctor_dashboard"))

    error = None

    if request.method == "POST":
        doctor_id = request.form.get("doctor_id", "").strip().upper()
        password = request.form.get("password", "")

        with sqlite3.connect(DB_PATH) as con:
            row = con.execute(
                "SELECT doctor_id, password_hash FROM doctor_users WHERE doctor_id=?",
                (doctor_id,)
            ).fetchone()

        if row and check_password_hash(row[1], password):
            session.clear()
            session["doctor_authenticated"] = True
            session["doctor_id"] = doctor_id
            return redirect(url_for("doctor_dashboard", doctor_id=doctor_id))

        error = "Invalid doctor ID or password."

    return render_template("doctor_login.html", error=error)


@app.route('/doctor-logout')
def doctor_logout():
    session.clear()
    return redirect(url_for("doctor_login"))


@app.route('/doctor-dashboard')
def doctor_dashboard():
    # Admin can view a selected doctor.
    if session.get("admin_authenticated"):
        doctor_id = request.args.get("doctor_id", "").strip()

    # Doctor can ONLY view their own dashboard.
    elif session.get("doctor_authenticated"):
        doctor_id = session.get("doctor_id", "").strip()

    else:
        return redirect(url_for("doctor_login"))

    doctor = _doctor_by_id(doctor_id) if doctor_id else None

    if not doctor:
        return redirect(url_for("doctor_login"))

    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row

        appointments = [
            dict(r)
            for r in con.execute(
                """
                SELECT *
                FROM appointments
                WHERE doctor_id=?
                ORDER BY appointment_date, appointment_time
                """,
                (doctor_id,)
            ).fetchall()
        ]

    return render_template(
        "doctor_dashboard.html",
        doctor=doctor,
        appointments=appointments
    )


@app.route('/dashboard')
def dashboard():
    with sqlite3.connect(DB_PATH) as con:
        con.row_factory = sqlite3.Row

        total_appointments = con.execute(
            "SELECT COUNT(*) FROM appointments"
        ).fetchone()[0]

        booked = con.execute(
            "SELECT COUNT(*) FROM appointments "
            "WHERE status IS NULL OR status='BOOKED'"
        ).fetchone()[0]

        completed = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status='COMPLETED'"
        ).fetchone()[0]

        cancelled = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status='CANCELLED'"
        ).fetchone()[0]

        rescheduled = con.execute(
            "SELECT COUNT(*) FROM appointments WHERE status='RESCHEDULED'"
        ).fetchone()[0]

        by_department = [
            dict(r)
            for r in con.execute(
                """
                SELECT department, COUNT(*) AS count
                FROM appointments
                GROUP BY department
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        by_day = [
            dict(r)
            for r in con.execute(
                """
                SELECT appointment_date, COUNT(*) AS count
                FROM appointments
                GROUP BY appointment_date
                ORDER BY appointment_date
                """
            ).fetchall()
        ]

        by_status = [
            dict(r)
            for r in con.execute(
                """
                SELECT COALESCE(status, 'BOOKED') AS status,
                       COUNT(*) AS count
                FROM appointments
                GROUP BY COALESCE(status, 'BOOKED')
                ORDER BY count DESC
                """
            ).fetchall()
        ]

        doctor_workload = [
            dict(r)
            for r in con.execute(
                """
                SELECT doctor_name, department, COUNT(*) AS count
                FROM appointments
                GROUP BY doctor_id, doctor_name, department
                ORDER BY count DESC
                LIMIT 10
                """
            ).fetchall()
        ]

    model_metrics = [
        {
            "model": "Random Forest",
            "accuracy": 88.10,
            "f1": 87.91
        },
        {
            "model": "Logistic Regression",
            "accuracy": 86.51,
            "f1": 86.28
        },
        {
            "model": "XGBoost",
            "accuracy": 86.51,
            "f1": 86.42
        },
        {
            "model": "SVM",
            "accuracy": 86.35,
            "f1": 86.11
        }
    ]

    return render_template(
        'dashboard.html',
        total_appointments=total_appointments,
        booked=booked,
        completed=completed,
        cancelled=cancelled,
        rescheduled=rescheduled,
        total_doctors=len(doctors_df),
        total_diseases=len(label_encoder.classes_),
        total_symptoms=len(symptom_columns),
        by_department=by_department,
        by_day=by_day,
        by_status=by_status,
        doctor_workload=doctor_workload,
        model_metrics=model_metrics
    )

@app.route('/appointment/<appointment_id>/cancel', methods=['POST'])
def cancel_appointment(appointment_id):
    with sqlite3.connect(DB_PATH) as con:
        con.execute("UPDATE appointments SET status='CANCELLED' WHERE appointment_id=?", (appointment_id,))
        con.commit()
    return redirect(url_for('appointments'))


@app.route('/appointment/<appointment_id>/complete', methods=['POST'])
def complete_appointment(appointment_id):
    with sqlite3.connect(DB_PATH) as con:
        con.execute(
            "UPDATE appointments SET status='COMPLETED' WHERE appointment_id=?",
            (appointment_id,)
        )
        con.commit()
    return redirect(url_for('appointments'))

@app.route('/appointment/<appointment_id>/reschedule', methods=['POST'])
def reschedule_appointment(appointment_id):
    new_date=request.form.get('appointment_date','').strip(); new_time=request.form.get('appointment_time','').strip()
    try: datetime.strptime(new_date,'%Y-%m-%d')
    except ValueError: return redirect(url_for('appointments'))
    with sqlite3.connect(DB_PATH) as con:
        try:
            con.execute("UPDATE appointments SET appointment_date=?, appointment_time=?, status='RESCHEDULED' WHERE appointment_id=?",(new_date,new_time,appointment_id))
            con.commit()
        except sqlite3.IntegrityError:
            pass
    return redirect(url_for('appointments'))
