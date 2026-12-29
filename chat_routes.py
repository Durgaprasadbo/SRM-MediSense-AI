"""
chat_routes.py
--------------
Conversational front-end for the SRM Symptom Checker. Reuses the same
trained model, encoders, and doctor lookup as app.py — just collects the
inputs through a chat turn-by-turn instead of a single form.

Integration (see INTEGRATION.md):
    from chat_routes import chat_bp, init_chat
    init_chat(model, label_encoder, gender_encoder, symptom_columns,
               feature_columns, disease_to_department, doctors_df)
    app.register_blueprint(chat_bp)
    app.secret_key = "replace-with-something-random"   # needed for session
"""

import pandas as pd
from flask import Blueprint, render_template, request, session, jsonify

from chat_extractor import (
    extract_symptoms, extract_age, extract_gender,
    extract_duration_days, wants_to_stop,
)

chat_bp = Blueprint("chat", __name__)

# Populated by init_chat() so this module doesn't duplicate model loading
_ctx = {}


def init_chat(model, label_encoder, gender_encoder, symptom_columns,
              feature_columns, disease_to_department, doctors_df):
    _ctx.update(dict(
        model=model, label_encoder=label_encoder, gender_encoder=gender_encoder,
        symptom_columns=symptom_columns, feature_columns=feature_columns,
        disease_to_department=disease_to_department, doctors_df=doctors_df,
    ))


def _fresh_state():
    return {
        "stage": "collecting_symptoms",  # -> age -> gender -> duration -> follow_up -> done
        "symptoms": [],
        "age": None,
        "gender": None,
        "duration": None,
        "asked_followup": False,
    }


def _recommend_doctors(department, top_n=3):
    df = _ctx["doctors_df"]
    matches = df[df["department"] == department].sort_values(
        "years_experience", ascending=False)
    return matches.head(top_n).to_dict(orient="records")


def _predict(state):
    symptom_columns = _ctx["symptom_columns"]
    feature_columns = _ctx["feature_columns"]
    model = _ctx["model"]
    label_encoder = _ctx["label_encoder"]
    gender_encoder = _ctx["gender_encoder"]

    symptom_vector = [1 if s in state["symptoms"] else 0 for s in symptom_columns]
    gender_encoded = gender_encoder.transform([state["gender"]])[0]
    full_input = symptom_vector + [state["age"], gender_encoded, state["duration"]]
    X_input = pd.DataFrame([full_input], columns=feature_columns)

    probs = model.predict_proba(X_input)[0]
    top_idx = probs.argsort()[::-1][:3]
    top_diseases = [
        {"disease": label_encoder.inverse_transform([i])[0], "confidence": round(probs[i] * 100, 1)}
        for i in top_idx
    ]
    return top_diseases, probs, symptom_vector


def _pick_followup_question(state):
    """
    If the top-2 predictions are close, ask about a symptom that's core to
    one candidate but not the other, and that the patient hasn't reported
    yet. Returns (symptom_column, question_text) or None.
    """
    top_diseases, probs, _ = _predict(state)
    if len(top_diseases) < 2:
        return None
    gap = top_diseases[0]["confidence"] - top_diseases[1]["confidence"]
    if gap > 20:  # confident enough already, skip the follow-up
        return None

    # NOTE: for a richer version, load DISEASE_PROFILES-style core symptoms
    # per disease (e.g. from a small json exported alongside the model) and
    # diff the two candidates' core symptom sets. Kept minimal here: ask
    # about the single most importance-weighted symptom the patient hasn't
    # reported yet.
    importances = pd.Series(_ctx["model"].feature_importances_, index=_ctx["feature_columns"])
    unreported = [s for s in _ctx["symptom_columns"] if s not in state["symptoms"]]
    if not unreported:
        return None
    candidate = importances.loc[unreported].sort_values(ascending=False).index[0]
    question = f"Quick check — do you also have {candidate.replace('_', ' ')}?"
    return candidate, question


@chat_bp.route("/chat", methods=["GET"])
def chat_page():
    session["chat_state"] = _fresh_state()
    return render_template("chat.html")


@chat_bp.route("/chat/message", methods=["POST"])
def chat_message():
    state = session.get("chat_state") or _fresh_state()
    user_text = request.json.get("message", "").strip()
    symptom_columns = _ctx["symptom_columns"]

    reply = ""
    done = False
    result_payload = None

    if state["stage"] == "collecting_symptoms":
        newly_found = extract_symptoms(user_text, symptom_columns)
        for s in newly_found:
            if s not in state["symptoms"]:
                state["symptoms"].append(s)

        if wants_to_stop(user_text) or (newly_found and len(state["symptoms"]) >= 1
                                         and "that" in user_text.lower()):
            if not state["symptoms"]:
                reply = "I didn't catch any specific symptoms yet — could you describe how you're feeling?"
            else:
                state["stage"] = "age"
                shown = ", ".join(s.replace("_", " ") for s in state["symptoms"])
                reply = f"Noted: {shown}. How old are you?"
        elif newly_found:
            shown = ", ".join(s.replace("_", " ") for s in newly_found)
            reply = f"Got it — {shown}. Anything else, or is that everything?"
        else:
            reply = ("I couldn't match that to a specific symptom — try describing it "
                      "differently, or say 'that's all' if you're done.")

    elif state["stage"] == "age":
        age = extract_age(user_text)
        if age is None:
            reply = "Sorry, what's your age? (just the number is fine)"
        else:
            state["age"] = age
            state["stage"] = "gender"
            reply = "Thanks. Are you male or female?"

    elif state["stage"] == "gender":
        gender = extract_gender(user_text)
        if gender is None:
            reply = "Could you clarify — male or female?"
        else:
            state["gender"] = gender
            state["stage"] = "duration"
            reply = "Got it. How many days have you had these symptoms?"

    elif state["stage"] == "duration":
        duration = extract_duration_days(user_text)
        if duration is None:
            reply = "How long has this been going on — e.g. '2 days', 'a week', 'since this morning'?"
        else:
            state["duration"] = duration
            followup = _pick_followup_question(state)
            if followup and not state["asked_followup"]:
                state["stage"] = "follow_up"
                state["_pending_followup_symptom"] = followup[0]
                state["asked_followup"] = True
                reply = followup[1]
            else:
                state["stage"] = "done"

    elif state["stage"] == "follow_up":
        t = user_text.lower().strip()
        symptom = state.pop("_pending_followup_symptom", None)
        if symptom and t in {"yes", "yeah", "yep", "y", "sometimes"}:
            if symptom not in state["symptoms"]:
                state["symptoms"].append(symptom)
        state["stage"] = "done"

    if state["stage"] == "done" and result_payload is None:
        top_diseases, _, symptom_vector = _predict(state)
        predicted = top_diseases[0]["disease"]
        department = _ctx["disease_to_department"].get(predicted, "General Medicine")
        doctors = _recommend_doctors(department)
        result_payload = {
            "top_diseases": top_diseases,
            "department": department,
            "doctors": doctors,
            "symptoms": [s.replace("_", " ") for s in state["symptoms"]],
        }
        reply = (reply + " " if reply else "") + (
            f"Based on what you've told me, this looks most consistent with "
            f"**{predicted}** ({top_diseases[0]['confidence']}% confidence). "
            f"I'd recommend seeing someone in {department}."
        )
        done = True

    session["chat_state"] = state
    return jsonify({"reply": reply, "done": done, "result": result_payload})
