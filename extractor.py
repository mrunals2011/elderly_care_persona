import json
import re
from pathlib import Path
from typing import Literal

import ollama
from pydantic import BaseModel

MODEL = "gemma4:e4b"
BASE = Path(__file__).parent
PROMPT_PATH = BASE / "prompts" / "extraction_prompt.txt"
DROPPED_LOG = BASE / "data" / "processed" / "dropped_facts.jsonl"

Emotion = Literal[
    "anger", "happiness", "excitement", "sadness", "neutral",
    "frustration", "fear", "surprise", "disgust",
]


class Fact(BaseModel):
    question: str          # the robot question the person answers ("" if none)
    evidence: str          # the person's exact words
    value: str             # one short sentence about the person
    kind: Literal["explicit", "inferred"]
    durability: Literal["stable", "temporary"]


class StatusFact(Fact):
        topic: Literal["eating", "sleep", "pain", "energy"]


class EmotionFact(Fact):
    emotion: Emotion
    trigger: str           # what causes the emotion ("" if unknown)


class Persona(BaseModel):
    basic_profile: list[Fact] = []
    health_conditions: list[Fact] = []
    health_status: list[StatusFact] = []
    care_needs: list[Fact] = []
    preferences: list[Fact] = []
    interests: list[Fact] = []
    daily_routine: list[Fact] = []
    social_relationships: list[Fact] = []
    emotional_state: list[EmotionFact] = []
    important_events: list[Fact] = []


def _norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def _lines(conversation, speaker):
    prefix = speaker + ":"
    return [_norm(l.split(":", 1)[1]) for l in conversation.splitlines() if l.startswith(prefix)]


def _verify(persona, conversation):
    """Keep only facts whose evidence is really something the PERSON said."""
    person_lines = _lines(conversation, "Person")
    robot_lines = _lines(conversation, "Robot")
    dropped = []

    for category in Persona.model_fields:
        kept = []
        for fact in getattr(persona, category):
            ev = _norm(fact.evidence)
            if not ev or not any(ev in line for line in person_lines):
                dropped.append({"category": category, "value": fact.value, "evidence": fact.evidence,
                                "reason": "evidence is not in the person's words"})
                continue
            q = _norm(fact.question)
            if q and not any(q in line for line in robot_lines):
                fact.question = ""   # keep the fact, but do not trust the question text
            kept.append(fact)
        setattr(persona, category, kept)

    if dropped:
        DROPPED_LOG.parent.mkdir(parents=True, exist_ok=True)
        with open(DROPPED_LOG, "a", encoding="utf-8") as f:
            for d in dropped:
                d["conversation_start"] = conversation[:80].replace("\n", " ")
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"  (dropped {len(dropped)} fact(s) with unverifiable evidence)")
    return persona


def extract_persona(conversation: str) -> Persona:
    prompt = PROMPT_PATH.read_text(encoding="utf-8").replace("{conversation}", conversation)
    response = ollama.chat(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=Persona.model_json_schema(),
        options={"temperature": 0},
        think=False,
        keep_alive="30m",
    )
    persona = Persona.model_validate_json(response["message"]["content"])
    return _verify(persona, conversation)