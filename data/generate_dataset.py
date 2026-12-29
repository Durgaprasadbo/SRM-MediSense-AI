import os
"""
Generates the EXPANDED synthetic symptom-disease dataset (v2) for the SRM
Symptom Checker project.

v2 additions over the original prototype:
- ~100 symptoms (up from 41)
- 55 diseases across 15 departments (up from 20)
- Patient features: age, gender, symptom_duration_days — each disease has a
  realistic typical age range, gender skew, and duration pattern, which the
  model now uses as extra predictive signal (not just symptom checkboxes).

NOTE: Still synthetic/illustrative data built from general medical knowledge.
Replace with real, de-identified SRM Global Hospital data for the final
submission (see README.md).
"""

import random
import csv

random.seed(42)

# ---------------------------------------------------------------------------
# 1. MASTER SYMPTOM LIST (~100 symptoms across body systems)
# ---------------------------------------------------------------------------
SYMPTOMS = [
    # General / infectious
    "fever", "chills", "night_sweats", "fatigue", "body_ache", "weight_loss",
    "weight_gain", "loss_of_appetite", "excessive_hunger", "malaise",
    # Respiratory
    "cough", "persistent_cough", "blood_in_cough", "shortness_of_breath",
    "wheezing", "chest_tightness", "nasal_congestion", "runny_nose",
    "sneezing", "sore_throat", "hoarseness", "difficulty_swallowing",
    "snoring",
    # Cardio
    "chest_pain", "palpitations", "irregular_heartbeat",
    "high_blood_pressure_symptoms", "swelling_legs", "fainting",
    # Neuro
    "headache", "migraine_aura", "dizziness", "vertigo", "confusion",
    "memory_loss", "tremors", "numbness_tingling", "seizures",
    "sensitivity_to_light", "loss_of_balance", "slurred_speech",
    "muscle_weakness",
    # GI
    "nausea", "vomiting", "diarrhea", "constipation", "abdominal_pain",
    "bloating", "heartburn", "acid_reflux", "blood_in_stool",
    "abdominal_swelling", "yellowing_skin", "difficulty_digesting",
    "rectal_pain",
    # Uro / renal
    "burning_urination", "frequent_urination", "blood_in_urine",
    "reduced_urine_output", "flank_pain", "difficulty_urinating",
    "urgency_urination",
    # Endocrine / metabolic
    "excessive_thirst", "blurred_vision", "cold_intolerance",
    "heat_intolerance", "sweating", "hair_loss", "dry_skin",
    "poor_wound_healing", "increased_appetite_with_weight_loss",
    # Musculoskeletal
    "joint_pain", "joint_swelling", "back_pain", "neck_pain", "stiffness",
    "muscle_cramps", "bone_pain", "limited_movement", "sciatica_pain",
    # Skin
    "rash", "itching", "hives", "dry_patches", "acne_breakout",
    "skin_redness", "blisters",
    # ENT / eyes
    "ear_pain", "ear_discharge", "hearing_loss", "watery_eyes", "eye_pain",
    "eye_redness", "eye_discharge", "double_vision", "night_blindness",
    "tinnitus",
    # Gynecological
    "menstrual_irregularity", "pelvic_pain", "heavy_menstrual_bleeding",
    "hot_flashes",
    # Psychiatric
    "anxiety_feeling", "low_mood", "insomnia", "irritability",
    "difficulty_concentrating", "loss_of_interest",
]

# ---------------------------------------------------------------------------
# 2. DISEASE PROFILES
#    (core symptoms, secondary symptoms, department, age_range, male_bias 0-1,
#     duration_range_days)
# ---------------------------------------------------------------------------
DISEASE_PROFILES = {
    "Common Cold": (["runny_nose", "sneezing", "sore_throat", "nasal_congestion"], ["cough", "fever", "headache", "watery_eyes"], "General Medicine", (2, 90), 0.5, (1, 7)),
    "Influenza (Flu)": (["fever", "body_ache", "chills", "fatigue"], ["cough", "headache", "sore_throat", "runny_nose"], "General Medicine", (2, 90), 0.5, (2, 10)),
    "COVID-19": (["fever", "cough", "fatigue"], ["shortness_of_breath", "sore_throat", "body_ache", "loss_of_appetite"], "General Medicine", (10, 90), 0.5, (2, 14)),
    "Dengue Fever": (["fever", "body_ache", "joint_pain", "rash"], ["headache", "nausea", "fatigue", "chills"], "General Medicine", (5, 60), 0.5, (3, 10)),
    "Malaria": (["fever", "chills", "sweating", "headache"], ["nausea", "vomiting", "body_ache", "fatigue"], "General Medicine", (5, 70), 0.5, (3, 14)),
    "Typhoid Fever": (["fever", "abdominal_pain", "loss_of_appetite", "malaise"], ["headache", "constipation", "diarrhea", "rash"], "General Medicine", (5, 50), 0.5, (7, 21)),
    "Chikungunya": (["fever", "joint_pain", "joint_swelling"], ["rash", "headache", "fatigue"], "General Medicine", (10, 70), 0.5, (5, 14)),
    "Tuberculosis": (["persistent_cough", "night_sweats", "weight_loss"], ["fever", "blood_in_cough", "fatigue", "loss_of_appetite"], "Pulmonology", (15, 70), 0.6, (21, 90)),
    "Hepatitis A": (["yellowing_skin", "loss_of_appetite", "fatigue"], ["nausea", "abdominal_pain", "fever", "difficulty_digesting"], "Gastroenterology", (5, 40), 0.5, (7, 30)),
    "Food Poisoning": (["vomiting", "diarrhea", "abdominal_pain"], ["nausea", "fever", "malaise"], "Gastroenterology", (5, 80), 0.5, (1, 4)),
    "Asthma": (["shortness_of_breath", "wheezing", "chest_tightness"], ["persistent_cough", "fatigue"], "Pulmonology", (5, 60), 0.5, (1, 3650)),
    "Bronchitis": (["persistent_cough", "chest_tightness", "fatigue"], ["fever", "shortness_of_breath", "blood_in_cough"], "Pulmonology", (10, 70), 0.5, (7, 21)),
    "Pneumonia": (["fever", "cough", "chest_pain", "shortness_of_breath"], ["chills", "fatigue", "night_sweats", "blood_in_cough"], "Pulmonology", (2, 85), 0.5, (3, 14)),
    "COPD": (["shortness_of_breath", "persistent_cough", "wheezing"], ["chest_tightness", "fatigue", "swelling_legs"], "Pulmonology", (45, 85), 0.6, (365, 3650)),
    "Allergic Rhinitis": (["sneezing", "runny_nose", "itching", "watery_eyes"], ["nasal_congestion", "sore_throat"], "ENT", (5, 60), 0.5, (7, 3650)),
    "Sinusitis": (["nasal_congestion", "headache", "ear_pain"], ["fever", "sore_throat", "sneezing"], "ENT", (10, 65), 0.5, (5, 21)),
    "Pharyngitis": (["sore_throat", "difficulty_swallowing", "fever"], ["hoarseness", "cough", "malaise"], "ENT", (5, 60), 0.5, (3, 10)),
    "Otitis Media": (["ear_pain", "ear_discharge", "hearing_loss"], ["fever", "irritability"], "ENT", (1, 15), 0.5, (2, 10)),
    "Tonsillitis": (["sore_throat", "difficulty_swallowing", "fever"], ["hoarseness", "ear_pain"], "ENT", (3, 25), 0.5, (3, 10)),
    "Hypertension": (["headache", "dizziness", "high_blood_pressure_symptoms"], ["chest_pain", "shortness_of_breath", "irregular_heartbeat"], "Cardiology", (35, 80), 0.55, (30, 3650)),
    "Coronary Artery Disease": (["chest_pain", "shortness_of_breath", "fatigue"], ["palpitations", "sweating", "fainting"], "Cardiology", (40, 85), 0.6, (30, 3650)),
    "Arrhythmia": (["palpitations", "irregular_heartbeat", "dizziness"], ["fainting", "chest_pain", "fatigue"], "Cardiology", (30, 80), 0.5, (1, 3650)),
    "Heart Failure": (["shortness_of_breath", "swelling_legs", "fatigue"], ["irregular_heartbeat", "chest_pain", "reduced_urine_output"], "Cardiology", (50, 85), 0.55, (30, 3650)),
    "Migraine": (["headache", "sensitivity_to_light", "nausea"], ["dizziness", "vomiting", "migraine_aura"], "Neurology", (12, 55), 0.35, (0, 3)),
    "Tension Headache": (["headache", "neck_pain", "stiffness"], ["fatigue", "difficulty_concentrating"], "Neurology", (15, 65), 0.4, (0, 3)),
    "Epilepsy": (["seizures", "confusion", "muscle_weakness"], ["memory_loss", "loss_of_balance"], "Neurology", (2, 60), 0.5, (0, 3650)),
    "Transient Ischemic Attack": (["slurred_speech", "numbness_tingling", "confusion"], ["dizziness", "loss_of_balance", "muscle_weakness"], "Neurology", (50, 85), 0.5, (0, 1)),
    "Vertigo (BPPV)": (["vertigo", "dizziness", "loss_of_balance"], ["nausea", "vomiting"], "Neurology", (30, 75), 0.4, (0, 14)),
    "Type 2 Diabetes": (["frequent_urination", "excessive_thirst", "fatigue"], ["blurred_vision", "weight_loss", "poor_wound_healing"], "Endocrinology", (35, 75), 0.5, (30, 3650)),
    "Type 1 Diabetes": (["frequent_urination", "excessive_thirst", "increased_appetite_with_weight_loss"], ["fatigue", "blurred_vision"], "Endocrinology", (2, 25), 0.5, (14, 3650)),
    "Hypothyroidism": (["fatigue", "cold_intolerance", "weight_gain"], ["dry_skin", "hair_loss", "constipation"], "Endocrinology", (20, 65), 0.3, (60, 3650)),
    "Hyperthyroidism": (["weight_loss", "sweating", "irregular_heartbeat"], ["fatigue", "muscle_weakness", "excessive_thirst", "heat_intolerance"], "Endocrinology", (20, 60), 0.3, (30, 3650)),
    "Metabolic Syndrome": (["weight_gain", "fatigue", "excessive_hunger"], ["high_blood_pressure_symptoms", "excessive_thirst"], "Endocrinology", (35, 65), 0.5, (180, 3650)),
    "Gastroenteritis": (["diarrhea", "vomiting", "abdominal_pain"], ["nausea", "fever", "loss_of_appetite", "bloating"], "Gastroenterology", (2, 80), 0.5, (1, 5)),
    "GERD": (["heartburn", "acid_reflux", "chest_pain"], ["difficulty_swallowing", "hoarseness", "bloating"], "Gastroenterology", (25, 65), 0.5, (30, 3650)),
    "Peptic Ulcer": (["abdominal_pain", "heartburn", "loss_of_appetite"], ["nausea", "vomiting", "blood_in_stool"], "Gastroenterology", (30, 65), 0.55, (14, 90)),
    "Irritable Bowel Syndrome": (["abdominal_pain", "bloating", "constipation"], ["diarrhea", "nausea"], "Gastroenterology", (20, 55), 0.35, (60, 3650)),
    "Hemorrhoids": (["rectal_pain", "blood_in_stool", "itching"], ["constipation", "abdominal_swelling"], "Gastroenterology", (30, 65), 0.5, (14, 180)),
    "Appendicitis": (["abdominal_pain", "loss_of_appetite", "nausea"], ["fever", "vomiting", "abdominal_swelling"], "General Surgery", (10, 40), 0.5, (0, 2)),
    "Urinary Tract Infection": (["burning_urination", "frequent_urination", "urgency_urination"], ["abdominal_pain", "fever", "blood_in_urine"], "Urology", (15, 70), 0.2, (1, 7)),
    "Kidney Stones": (["flank_pain", "blood_in_urine", "nausea"], ["vomiting", "burning_urination", "urgency_urination"], "Urology", (25, 60), 0.6, (0, 5)),
    "Benign Prostatic Hyperplasia": (["difficulty_urinating", "frequent_urination", "urgency_urination"], ["reduced_urine_output", "flank_pain"], "Urology", (50, 85), 1.0, (180, 3650)),
    "Chickenpox": (["rash", "itching", "fever", "blisters"], ["fatigue", "loss_of_appetite", "headache"], "Dermatology", (2, 15), 0.5, (5, 10)),
    "Eczema": (["itching", "dry_patches", "skin_redness"], ["rash", "blisters"], "Dermatology", (1, 40), 0.5, (30, 3650)),
    "Psoriasis": (["dry_patches", "skin_redness", "itching"], ["joint_pain", "rash"], "Dermatology", (20, 60), 0.5, (60, 3650)),
    "Fungal Skin Infection": (["itching", "skin_redness", "rash"], ["dry_patches"], "Dermatology", (10, 60), 0.5, (7, 60)),
    "Acne": (["acne_breakout", "skin_redness"], ["itching"], "Dermatology", (12, 30), 0.45, (60, 3650)),
    "Osteoarthritis": (["joint_pain", "stiffness", "limited_movement"], ["joint_swelling", "bone_pain"], "Orthopedics", (45, 85), 0.4, (180, 3650)),
    "Rheumatoid Arthritis": (["joint_pain", "joint_swelling", "stiffness"], ["fatigue", "fever", "limited_movement"], "Orthopedics", (30, 65), 0.3, (90, 3650)),
    "Gout": (["joint_pain", "joint_swelling", "skin_redness"], ["fever", "limited_movement"], "Orthopedics", (35, 70), 0.75, (0, 7)),
    "Lower Back Pain (Sciatica)": (["back_pain", "sciatica_pain", "numbness_tingling"], ["muscle_weakness", "limited_movement"], "Orthopedics", (25, 65), 0.55, (7, 180)),
    "Osteoporosis": (["bone_pain", "back_pain", "limited_movement"], ["stiffness"], "Orthopedics", (50, 85), 0.2, (365, 3650)),
    "Conjunctivitis": (["eye_redness", "itching", "eye_discharge"], ["watery_eyes", "sensitivity_to_light"], "Ophthalmology", (2, 60), 0.5, (2, 10)),
    "Glaucoma": (["eye_pain", "blurred_vision", "night_blindness"], ["headache", "double_vision"], "Ophthalmology", (45, 85), 0.5, (90, 3650)),
    "Cataract": (["blurred_vision", "night_blindness", "double_vision"], ["eye_pain"], "Ophthalmology", (55, 90), 0.45, (180, 3650)),
    "Anemia": (["fatigue", "dizziness", "muscle_weakness"], ["shortness_of_breath", "loss_of_appetite", "irregular_heartbeat"], "Hematology", (10, 60), 0.3, (30, 3650)),
    "Dysmenorrhea": (["pelvic_pain", "abdominal_pain", "menstrual_irregularity"], ["low_mood", "fatigue"], "Gynecology", (13, 45), 0.0, (0, 5)),
    "PCOS": (["menstrual_irregularity", "weight_gain", "acne_breakout"], ["hair_loss", "excessive_hunger"], "Gynecology", (15, 40), 0.0, (90, 3650)),
    "Anxiety Disorder": (["anxiety_feeling", "irritability", "difficulty_concentrating"], ["insomnia", "palpitations", "fatigue"], "Psychiatry", (15, 50), 0.4, (30, 3650)),
    "Depression": (["low_mood", "loss_of_interest", "fatigue"], ["insomnia", "difficulty_concentrating", "loss_of_appetite"], "Psychiatry", (15, 60), 0.4, (30, 3650)),
    "Insomnia": (["insomnia", "fatigue", "irritability"], ["difficulty_concentrating", "anxiety_feeling"], "Psychiatry", (18, 65), 0.5, (14, 3650)),
    "Measles": (["fever", "rash", "cough"], ["watery_eyes", "sore_throat", "loss_of_appetite"], "Pediatrics", (1, 12), 0.5, (7, 14)),
    "Mumps": (["fever", "joint_swelling", "difficulty_swallowing"], ["headache", "loss_of_appetite", "ear_pain"], "Pediatrics", (2, 15), 0.5, (7, 14)),
}

N_SAMPLES_PER_DISEASE = 50  # ~2900 rows total


def sample_age(age_range):
    lo, hi = age_range
    return max(1, int(random.gauss((lo + hi) / 2, (hi - lo) / 4)))


def sample_gender(male_bias):
    return "Male" if random.random() < male_bias else "Female"


def sample_duration(duration_range):
    lo, hi = duration_range
    return max(0, int(random.gauss((lo + hi) / 2, (hi - lo) / 4 + 1)))


def generate_row(core, secondary):
    row = {s: 0 for s in SYMPTOMS}
    for s in core:
        if s in row:
            row[s] = 1 if random.random() < 0.85 else 0
    for s in secondary:
        if s in row:
            row[s] = 1 if random.random() < 0.45 else 0
    noise_candidates = [s for s in SYMPTOMS if s not in core and s not in secondary]
    for s in random.sample(noise_candidates, k=random.randint(0, 3)):
        row[s] = 1
    return row


def main():
    fieldnames = SYMPTOMS + ["age", "gender", "symptom_duration_days", "disease", "department"]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "symptom_disease_data.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for disease, (core, secondary, dept, age_range, male_bias, dur_range) in DISEASE_PROFILES.items():
            for _ in range(N_SAMPLES_PER_DISEASE):
                row = generate_row(core, secondary)
                row["age"] = sample_age(age_range)
                row["gender"] = sample_gender(male_bias)
                row["symptom_duration_days"] = sample_duration(dur_range)
                row["disease"] = disease
                row["department"] = dept
                writer.writerow(row)

    print(f"Generated dataset with {len(DISEASE_PROFILES)} diseases, "
          f"{len(DISEASE_PROFILES) * N_SAMPLES_PER_DISEASE} rows, "
          f"{len(SYMPTOMS)} symptom columns + age/gender/duration.")


if __name__ == "__main__":
    main()
