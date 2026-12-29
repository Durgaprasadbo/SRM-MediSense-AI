"""
chat_extractor.py
------------------
Turns free-text patient messages into structured data: symptom column
matches, age, gender, and symptom duration in days.

No external NLP dependencies — uses a synonym dictionary + difflib fuzzy
matching against the symptom_columns list already produced by
generate_dataset.py / train_model.py. Good enough for a checkbox-style
symptom set; swap in the Anthropic-API version (chat_extractor_llm.py) for
noisier real-world phrasing.
"""

import re
import difflib

# ---------------------------------------------------------------------------
# Common synonyms for the most frequently-mentioned symptoms. Extend this as
# you notice mismatches in testing — you don't need one entry per symptom,
# fuzzy matching on the label text (see below) catches most of the rest.
# ---------------------------------------------------------------------------
SYNONYMS = {
    "headache": ["head hurts", "head pain", "my head is pounding", "migraine"],
    "fever": ["temperature", "running a fever", "feel hot", "burning up"],
    "cough": ["coughing"],
    "sore_throat": ["throat hurts", "scratchy throat", "throat pain"],
    "nausea": ["feel sick", "queasy", "want to throw up", "nauseous"],
    "vomiting": ["throwing up", "puking", "been sick"],
    "diarrhea": ["loose motions", "loose stools", "runny stomach"],
    "abdominal_pain": ["stomach ache", "stomach pain", "tummy ache", "belly pain"],
    "fatigue": ["tired", "exhausted", "no energy", "low energy"],
    "dizziness": ["dizzy", "lightheaded", "light headed"],
    "shortness_of_breath": ["breathless", "can't breathe properly", "out of breath"],
    "chest_pain": ["chest hurts", "pain in my chest"],
    "joint_pain": ["joints hurt", "aching joints"],
    "back_pain": ["my back hurts", "backache"],
    "rash": ["skin rash", "red spots", "broken out"],
    "itching": ["itchy", "itches"],
    "runny_nose": ["nose is running", "runny nose"],
    "nasal_congestion": ["blocked nose", "stuffy nose", "congested"],
    "sneezing": ["sneezing a lot"],
    "insomnia": ["can't sleep", "trouble sleeping", "not sleeping"],
    "anxiety_feeling": ["anxious", "on edge", "panicky"],
    "low_mood": ["feeling down", "sad", "depressed mood"],
    "burning_urination": ["burning when i pee", "stings when i urinate"],
    "frequent_urination": ["peeing a lot", "urinating often"],
    "blurred_vision": ["vision is blurry", "can't see clearly"],
    "palpitations": ["heart racing", "heart pounding"],
    "swelling_legs": ["legs are swollen", "ankles swollen"],
    "weight_loss": ["losing weight", "lost weight"],
    "weight_gain": ["gaining weight", "put on weight"],
    "loss_of_appetite": ["not hungry", "don't want to eat", "no appetite"],
    "excessive_thirst": ["really thirsty", "very thirsty all the time"],
}


def _label(symptom_col: str) -> str:
    return symptom_col.replace("_", " ")


def extract_symptoms(text: str, symptom_columns: list[str], cutoff: float = 0.78) -> list[str]:
    """
    Match free text against known symptom columns.
    Strategy: (1) direct synonym phrase match, (2) direct label substring
    match, (3) fuzzy match on individual noun-phrase-ish chunks.
    Returns a list of matched symptom_columns (deduped, order of first mention).
    """
    text_lower = text.lower()
    found = []

    # 1 & 2: synonym + direct label substring matches
    for col in symptom_columns:
        label = _label(col)
        if label in text_lower:
            found.append(col)
            continue
        for phrase in SYNONYMS.get(col, []):
            if phrase in text_lower:
                found.append(col)
                break

    # 3: fuzzy match on comma/and-separated chunks, for symptoms phrased
    # slightly differently than their column label
    chunks = re.split(r",| and | also | plus |\.|\n", text_lower)
    labels = {_label(c): c for c in symptom_columns}
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk or len(chunk) < 3:
            continue
        close = difflib.get_close_matches(chunk, labels.keys(), n=1, cutoff=cutoff)
        if close:
            col = labels[close[0]]
            if col not in found:
                found.append(col)

    # dedupe, preserve order
    seen = set()
    ordered = []
    for c in found:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def extract_age(text: str):
    m = re.search(r"\b(\d{1,3})\s*(?:years?\s*old|yo|y/o)?\b", text.lower())
    if m:
        age = int(m.group(1))
        if 0 < age < 120:
            return age
    return None


def extract_gender(text: str):
    t = text.lower()
    if re.search(r"\b(female|woman|girl|f)\b", t):
        return "Female"
    if re.search(r"\b(male|man|boy|m)\b", t):
        return "Male"
    return None


def extract_duration_days(text: str):
    """
    Parses phrases like 'since this morning', '2 days', 'about a week',
    'three days ago' into an integer day count.
    """
    t = text.lower()

    word_to_num = {
        "a": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
        "six": 6, "seven": 7, "a couple": 2, "a couple of": 2, "few": 3,
    }

    if any(p in t for p in ["today", "this morning", "just started", "since morning"]):
        return 0
    if "yesterday" in t:
        return 1

    m = re.search(r"(\d+)\s*(day|week|month)s?", t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        return n * (7 if unit == "week" else 30 if unit == "month" else 1)

    for word, n in word_to_num.items():
        m = re.search(rf"\b{word}\b\s*(day|week|month)s?", t)
        if m:
            unit = m.group(1)
            return n * (7 if unit == "week" else 30 if unit == "month" else 1)

    if "week" in t:
        return 7
    if "month" in t:
        return 30

    return None


def wants_to_stop(text: str) -> bool:
    t = text.lower().strip()
    return t in {"that's it", "thats it", "that's all", "thats all", "no", "nothing else",
                 "done", "no more", "that's everything", "nope"}
