"""
chat_agent_routes.py
---------------------
Flask route wrapping chat_react_agent.run_agent_turn(). Keeps conversation
history and collected patient state in the session between turns.

This is an alternative to chat_routes.py (the hand-written state machine) --
you can offer both routes side by side, or replace one with the other. See
INTEGRATION.md.
"""

from flask import Blueprint, render_template, request, session, jsonify
from chat_react_agent import run_agent_turn, _fresh_state

chat_agent_bp = Blueprint("chat_agent", __name__)


@chat_agent_bp.route("/chat-agent", methods=["GET"])
def chat_agent_page():
    session["agent_history"] = []
    session["agent_state"] = _fresh_state()
    return render_template("chat.html", agent_endpoint="/chat-agent/message")


@chat_agent_bp.route("/chat-agent/message", methods=["POST"])
def chat_agent_message():
    history = session.get("agent_history", [])
    state = session.get("agent_state") or _fresh_state()
    user_text = request.json.get("message", "").strip()

    reply, history, result_payload = run_agent_turn(history, user_text, state)

    session["agent_history"] = history
    session["agent_state"] = state

    return jsonify({
        "reply": reply,
        "done": result_payload is not None,
        "result": _format_result(result_payload) if result_payload else None,
    })


def _format_result(payload):
    return {
        "top_diseases": [{"disease": payload["disease"], "confidence": payload["confidence"]}],
        "department": payload["department"],
        "doctors": payload["doctors"],
    }
