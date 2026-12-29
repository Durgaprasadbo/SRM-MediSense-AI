"""
chat_extractor_llm.py
----------------------
Drop-in replacement for extract_symptoms() etc. using the Anthropic API
instead of keyword/fuzzy matching. Much more robust on messy real-world
phrasing ("my head's been killing me and I feel woozy" -> headache, dizziness),
at the cost of an API call per user turn.

Requires: pip install anthropic
Set ANTHROPIC_API_KEY in your environment (see python-dotenv, already in
requirements.txt).

Usage: swap `from chat_extractor import extract_symptoms` for
       `from chat_extractor_llm import extract_all` in chat_routes.py,
       and call it once per turn instead of the four separate functions.
"""

import os
import json
import anthropic

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

SYSTEM_PROMPT = """You extract structured medical intake data from a patient's
free-text chat message. You are given the exact list of valid symptom codes.
Only return symptom codes from that list — never invent new ones. Match based
on meaning, not exact wording (e.g. "my head's killing me" -> "headache").

Return ONLY valid JSON, no preamble, no markdown fences, matching this shape:
{
  "symptoms": ["symptom_code", ...],
  "age": <integer or null>,
  "gender": "Male" | "Female" | null,
  "duration_days": <integer or null>,
  "wants_to_stop_listing_symptoms": <true | false>
}
"""


def extract_all(user_message: str, symptom_columns: list[str]) -> dict:
    prompt = (
        f"Valid symptom codes:\n{json.dumps(symptom_columns)}\n\n"
        f"Patient message:\n\"{user_message}\"\n\n"
        f"Return the JSON now."
    )
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
    )
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"symptoms": [], "age": None, "gender": None,
                "duration_days": None, "wants_to_stop_listing_symptoms": False}
