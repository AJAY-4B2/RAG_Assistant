"""
Session manager: stores conversation history per session.
In-memory storage, keyed by sessionId.
"""
from typing import List, Dict

# In-memory session store: { sessionId: [{"role": ..., "content": ...}, ...] }
_sessions: Dict[str, List[Dict[str, str]]] = {}

MAX_HISTORY_PAIRS = 5  # Keep last 5 user-assistant pairs


def get_history(session_id: str) -> List[Dict[str, str]]:
    """Return conversation history for a session."""
    return _sessions.get(session_id, [])


def add_message(session_id: str, role: str, content: str):
    """Append a message to a session's history and trim to MAX_HISTORY_PAIRS."""
    if session_id not in _sessions:
        _sessions[session_id] = []

    _sessions[session_id].append({"role": role, "content": content})

    # Keep only last MAX_HISTORY_PAIRS * 2 messages (user + assistant pairs)
    max_messages = MAX_HISTORY_PAIRS * 2
    if len(_sessions[session_id]) > max_messages:
        _sessions[session_id] = _sessions[session_id][-max_messages:]


def format_history_for_prompt(history: List[Dict[str, str]]) -> str:
    """Format conversation history as a readable string for the prompt."""
    if not history:
        return ""
    lines = []
    for msg in history:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


def clear_session(session_id: str):
    """Clear history for a specific session."""
    if session_id in _sessions:
        del _sessions[session_id]
