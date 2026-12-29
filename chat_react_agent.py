"""
chat_react_agent.py
--------------------
An agentic (ReAct-pattern) version of the symptom-checker chatbot. Instead
of a hardcoded state machine, Claude itself decides which tool to call next
each turn -- record a symptom, ask for missing patient info, run the model,
look up doctors -- based on a system prompt describing the intake flow.

Loop shape per user turn:
    Thought (implicit, in the model's reasoning)
    -> Action (tool_use block)
    -> Observation (we execute the tool, feed the result back)
    -> ...repeat until the model responds with plain text (nothing left to
       do this turn -- either a clarifying question or a final summary)

Requires: pip install anthropic
Set ANTHROPIC_API_KEY in your environment (.env + python-dotenv, already in
requirements.txt).
"""

import os
import json
import pandas as pd
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
MODEL_NAME = "claude-sonnet-4-6"
MAX_TOOL_ITERATIONS = 6  # safety cap so a confused loop can't run forever

# Populated by init_agent() -- avoids duplicating model-loading code from app.py
_ctx = {}


def init_agent(model, label_encoder, gender_encoder, symptom_columns,
               feature_columns, disease_to_department, doctors_df):
    _ctx.update(dict(
        model=model, label_encoder=label_encoder, gender_encoder=gender_encoder,
        symptom_columns=symptom_columns, feature_columns=feature_columns,
        disease_to_department=disease_to_department, doctors_df=doctors_df,
    ))


def _fresh_state():
    return {"symptoms": [], "age": None, "gender": None, "duration_days": None}


def _system_prompt():
    return f"""You are a medical intake assistant for the SRM Symptom Checker.
You help a patient describe their symptoms, then use tools to record
structured data and run a prediction model. You are NOT a doctor and never
give a diagnosis in your own words -- only report what the model's
prediction tool returns, and always recommend seeing the suggested
specialist.

Valid symptom codes (only use these with record_symptoms, matching by
meaning, not exact wording):
{json.dumps(_ctx['symptom_columns'])}

Flow:
1. As the patient describes how they feel, call record_symptoms with any
   matching codes you recognize.
2. Once you have at least one symptom, make sure you also have age, gender,
   and symptom duration -- call record_patient_info as soon as the patient
   mentions any of these, and ask in plain text for whichever is still
   missing (one question at a time, keep it natural).
3. Once symptoms + age + gender + duration are all recorded, call
   predict_disease.
4. If predict_disease reports the top two candidates are close in
   confidence, ask the patient ONE natural follow-up question in plain text
   about the suggested differentiating symptom, wait for their answer, then
   call record_symptoms again with their response and re-run predict_disease.
5. Once confident, call recommend_doctors with the predicted department,
   then call present_result with the final disease, confidence, and
   department.
6. End with a short, warm plain-text summary for the patient: the likely
   condition, confidence, and that you're recommending a specific
   department -- do NOT list doctor details in your text, the UI renders
   those separately from present_result.

Keep every plain-text message to the patient short, warm, and non-alarming.
Never invent symptom codes not in the list above."""


TOOLS = [
    {
        "name": "record_symptoms",
        "description": "Record one or more symptoms the patient has described, mapped to valid symptom codes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symptom_codes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Symptom codes from the valid list, matched by meaning to what the patient said.",
                }
            },
            "required": ["symptom_codes"],
        },
    },
    {
        "name": "record_patient_info",
        "description": "Record patient age, gender, and/or symptom duration as they become known. Omit fields not yet known.",
        "input_schema": {
            "type": "object",
            "properties": {
                "age": {"type": "integer"},
                "gender": {"type": "string", "enum": ["Male", "Female"]},
                "duration_days": {"type": "integer"},
            },
        },
    },
    {
        "name": "predict_disease",
        "description": "Run the trained model on all symptoms and patient info recorded so far. Requires at least one symptom and age/gender/duration all set, otherwise returns an error listing what's missing.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "recommend_doctors",
        "description": "Look up top doctors for a given hospital department.",
        "input_schema": {
            "type": "object",
            "properties": {"department": {"type": "string"}},
            "required": ["department"],
        },
    },
    {
        "name": "present_result",
        "description": "Finalize the result for the UI once you're confident in a prediction. Call this once, near the end.",
        "input_schema": {
            "type": "object",
            "properties": {
                "disease": {"type": "string"},
                "confidence": {"type": "number"},
                "department": {"type": "string"},
            },
            "required": ["disease", "confidence", "department"],
        },
    },
]


def _run_prediction(state):
    symptom_columns = _ctx["symptom_columns"]
    feature_columns = _ctx["feature_columns"]
    model = _ctx["model"]
    label_encoder = _ctx["label_encoder"]
    gender_encoder = _ctx["gender_encoder"]

    symptom_vector = [1 if s in state["symptoms"] else 0 for s in symptom_columns]
    gender_encoded = gender_encoder.transform([state["gender"]])[0]
    full_input = symptom_vector + [state["age"], gender_encoded, state["duration_days"]]
    X_input = pd.DataFrame([full_input], columns=feature_columns)

    probs = model.predict_proba(X_input)[0]
    top_idx = probs.argsort()[::-1][:3]
    return [
        {"disease": label_encoder.inverse_transform([i])[0], "confidence": round(probs[i] * 100, 1)}
        for i in top_idx
    ]


def _execute_tool(name, tool_input, state, result_payload):
    """Runs one tool call server-side. Returns (observation_dict, updated result_payload)."""
    if name == "record_symptoms":
        for s in tool_input.get("symptom_codes", []):
            if s in _ctx["symptom_columns"] and s not in state["symptoms"]:
                state["symptoms"].append(s)
        return {"recorded_symptoms": state["symptoms"]}, result_payload

    if name == "record_patient_info":
        for field in ("age", "gender", "duration_days"):
            if field in tool_input and tool_input[field] is not None:
                state[field] = tool_input[field]
        return {"patient_info": {k: state[k] for k in ("age", "gender", "duration_days")}}, result_payload

    if name == "predict_disease":
        missing = []
        if not state["symptoms"]:
            missing.append("symptoms")
        if state["age"] is None:
            missing.append("age")
        if state["gender"] is None:
            missing.append("gender")
        if state["duration_days"] is None:
            missing.append("duration_days")
        if missing:
            return {"error": f"Missing required info: {', '.join(missing)}"}, result_payload

        top_diseases = _run_prediction(state)
        gap = top_diseases[0]["confidence"] - top_diseases[1]["confidence"] if len(top_diseases) > 1 else 100
        observation = {
            "top_predictions": top_diseases,
            "confidence_gap": round(gap, 1),
            "note": ("Confidence gap is small -- consider asking one differentiating "
                     "follow-up question before finalizing." if gap < 20 else
                     "Confidence gap is large enough to finalize."),
        }
        return observation, result_payload

    if name == "recommend_doctors":
        df = _ctx["doctors_df"]
        matches = df[df["department"] == tool_input["department"]].sort_values(
            "years_experience", ascending=False)
        doctors = matches.head(3).to_dict(orient="records")
        return {"doctors": doctors}, result_payload

    if name == "present_result":
        department = tool_input["department"]
        df = _ctx["doctors_df"]
        matches = df[df["department"] == department].sort_values(
            "years_experience", ascending=False)
        doctors = matches.head(3).to_dict(orient="records")
        result_payload = {
            "disease": tool_input["disease"],
            "confidence": tool_input["confidence"],
            "department": department,
            "doctors": doctors,
        }
        return {"status": "recorded"}, result_payload

    return {"error": f"Unknown tool {name}"}, result_payload


def run_agent_turn(history, user_message, state):
    """
    history: list of prior {"role": ..., "content": ...} message dicts (Anthropic format)
    user_message: the patient's latest message (str)
    state: dict with symptoms/age/gender/duration_days, mutated in place

    Returns (reply_text, updated_history, result_payload_or_None)
    """
    history = history + [{"role": "user", "content": user_message}]
    result_payload = None

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.messages.create(
            model=MODEL_NAME,
            max_tokens=800,
            system=_system_prompt(),
            tools=TOOLS,
            messages=history,
        )

        tool_uses = [b for b in response.content if b.type == "tool_use"]
        text_blocks = [b.text for b in response.content if b.type == "text"]

        history.append({"role": "assistant", "content": response.content})

        if not tool_uses:
            # Nothing left to do this turn -- this text is what we show the patient
            reply = " ".join(text_blocks).strip()
            return reply, history, result_payload

        # Execute every tool call the model requested, feed observations back
        tool_results = []
        for tu in tool_uses:
            observation, result_payload = _execute_tool(tu.name, tu.input, state, result_payload)
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tu.id,
                "content": json.dumps(observation),
            })
        history.append({"role": "user", "content": tool_results})

    # Safety fallback if the loop cap is hit without a plain-text response
    return ("Sorry, I'm having trouble processing that -- could you rephrase or "
            "try the symptom checklist form instead?"), history, result_payload
