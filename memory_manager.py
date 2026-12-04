import json
import re
from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel

MODEL = "gemma4:e4b"
BASE = Path(__file__).parent
PERSONA_DIR = BASE / "personas"
UPDATE_PROMPT_PATH = BASE / "prompts" / "update_prompt.txt"

VAGUE_WORDS = ("unspecified", "not specified", "unknown", "n/a", "something")
ABSENCE = re.compile(r"\b(does not|doesn't|has no|no)\b.*\b(favou?rite|hobby|hobbies)\b")
EXTRA_KEYS = ("topic", "emotion", "trigger")
DAY_WORDS = ("today", "earlier", "yet", "this morning", "tonight", "just now")


class Decision(BaseModel):
    new_id: int
    action: Literal["add", "same", "update", "conflict"]
    existing_id: int = -1
    merged_value: str = ""


class Decisions(BaseModel):
    decisions: list[Decision]


def new_persona(user_id):
    return {"user_id": user_id, "next_id": 1, "facts": [], "session_log": []}


def load_persona(user_id):
    path = PERSONA_DIR / f"{user_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return new_persona(user_id)


def save_persona(persona):
    PERSONA_DIR.mkdir(exist_ok=True)
    path = PERSONA_DIR / f"{persona['user_id']}.json"
    path.write_text(json.dumps(persona, indent=2, ensure_ascii=False), encoding="utf-8")


def is_junk(value):
    v = value.strip().lower()
    return v == "" or any(w in v for w in VAGUE_WORDS) or bool(ABSENCE.search(v))


def _is_day_bound(value):
    v = value.lower()
    return any(w in v for w in DAY_WORDS)


def _evidence(session_id, fact):
    return {"session": session_id, "quote": fact["evidence"], "question": fact.get("question", "")}


def _make_fact(persona, category, fact, session_id, conflicts_with=None):
    new = {
        "id": persona["next_id"],
        "category": category,
        "value": fact["value"],
        "kind": fact["kind"],
        "first_seen": session_id,
        "sessions": [session_id],
        "evidence": [_evidence(session_id, fact)],
        "history": [],
        "conflicts_with": conflicts_with,
    }
    for key in EXTRA_KEYS:
        if key in fact:
            new[key] = fact[key]
    persona["next_id"] += 1
    persona["facts"].append(new)


def _reinforce(target, session_id, fact):
    if session_id not in target["sessions"]:
        target["sessions"].append(session_id)
    entry = _evidence(session_id, fact)
    if entry not in target["evidence"]:
        target["evidence"].append(entry)


def _update_status(persona, session_id, fact):
    """health_status: one current value per topic (eating, sleep, pain, energy).
    The newest wins; the old value is kept in the history. No LLM needed."""
    topic = fact.get("topic", "")
    for f in persona["facts"]:
        if f["category"] != "health_status":
            continue
        same_text = f["value"].strip().lower() == fact["value"].strip().lower()
        same_topic = f.get("topic") == topic
        if same_text or same_topic:
            if not same_text:
                f["history"].append({"session": session_id, "old_value": f["value"]})
                f["value"] = fact["value"]
            _reinforce(f, session_id, fact)
            return
    _make_fact(persona, "health_status", fact, session_id)


def _ask_llm(existing, candidates):
    existing_text = "\n".join(f"{f['id']} | {f['category']} | {f['value']}" for f in existing)
    new_text = "\n".join(f"{i} | {c['category']} | {c['value']}" for i, c in enumerate(candidates))
    prompt = (
        UPDATE_PROMPT_PATH.read_text(encoding="utf-8")
        .replace("{existing}", existing_text)
        .replace("{new}", new_text)
    )
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=Decisions.model_json_schema(),
        options={"temperature": 0},
        think=False,
        keep_alive="30m",
    )
    return Decisions.model_validate_json(response["message"]["content"]).decisions


def update_persona(persona, session_id, extracted):
    """Merge one session's extraction (a dict from Persona.model_dump()) into the persona."""
    candidates = []
    for category, facts in extracted.items():
        for fact in facts:
            if is_junk(fact["value"]):
                continue
            if category == "health_status":
                if _is_day_bound(fact["value"]):
                    # "ate earlier today", "feeling fine today": an event, not a lasting status
                    persona["session_log"].append(
                        {"session": session_id, "category": category, "value": fact["value"]}
                    )
                else:
                    _update_status(persona, session_id, fact)
            elif fact["durability"] == "temporary":
                persona["session_log"].append(
                    {"session": session_id, "category": category, "value": fact["value"]}
                )
            else:
                candidates.append({**fact, "category": category})

    if not candidates:
        return persona

    existing = [f for f in persona["facts"] if f["category"] != "health_status"]
    if not existing:
        for c in candidates:
            _make_fact(persona, c["category"], c, session_id)
        return persona

    decisions = {d.new_id: d for d in _ask_llm(existing, candidates)}
    by_id = {f["id"]: f for f in existing}

    for i, c in enumerate(candidates):
        d = decisions.get(i)
        target = by_id.get(d.existing_id) if d else None

        if d is None or d.action == "add" or target is None:
            _make_fact(persona, c["category"], c, session_id)
        elif d.action == "same":
            _reinforce(target, session_id, c)
        elif d.action == "update":
            new_value = d.merged_value or c["value"]
            if new_value.strip().lower() != target["value"].strip().lower():
                target["history"].append({"session": session_id, "old_value": target["value"]})
                target["value"] = new_value
            _reinforce(target, session_id, c)
        elif d.action == "conflict":
            _make_fact(persona, c["category"], c, session_id, conflicts_with=target["id"])

    return persona
# ---------------------------------------------------------------------------
# Promote patterns: things that repeat in several sessions become lasting facts
# ---------------------------------------------------------------------------
PROMOTE_PROMPT_PATH = BASE / "prompts" / "promote_prompt.txt"


class Pattern(BaseModel):
    value: str
    category: Literal["daily_routine", "preferences", "social_relationships", "care_needs"]
    sessions: list[int]


class Patterns(BaseModel):
    patterns: list[Pattern]


def _session_number(session_id):
    return int(session_id.rsplit("-S", 1)[1])


def promote_patterns(persona):
    """One extra LLM call per user, after all sessions are merged. Looks at the session log
    and turns items that repeat in at least 2 different sessions into lasting facts."""
    if any(f.get("derived") for f in persona["facts"]):
        return persona                       # already done for this persona
    log = persona["session_log"]
    if len({e["session"] for e in log}) < 2:
        return persona

    log_text = "\n".join(
        f"S{_session_number(e['session'])} | {e['category']} | {e['value']}" for e in log
    )
    profile_text = "\n".join(f"- {f['value']}" for f in persona["facts"]) or "(nothing yet)"
    prompt = (
        PROMOTE_PROMPT_PATH.read_text(encoding="utf-8")
        .replace("{profile}", profile_text)
        .replace("{log}", log_text)
    )
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=Patterns.model_json_schema(),
        options={"temperature": 0},
        think=False,
        keep_alive="30m",
    )
    patterns = Patterns.model_validate_json(response["message"]["content"]).patterns

    logged = {_session_number(e["session"]) for e in log}
    known = {f["value"].strip().lower() for f in persona["facts"]}
    for p in patterns:
        sessions = sorted({s for s in p.sessions if s in logged})
        if len(sessions) < 2 or is_junk(p.value) or p.value.strip().lower() in known:
            continue
        ids = [f"{persona['user_id']}-S{s}" for s in sessions]
        fact = {"value": p.value, "kind": "inferred", "evidence": "", "question": ""}
        _make_fact(persona, p.category, fact, ids[0])
        new = persona["facts"][-1]
        new["sessions"] = ids
        new["evidence"] = [
            {"session": i, "quote": "(derived from the session log)", "question": ""} for i in ids
        ]
        new["derived"] = True
    return persona