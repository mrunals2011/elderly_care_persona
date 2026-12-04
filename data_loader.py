import json
from pathlib import Path

DATA_PATH = (
     Path(__file__).parent
    / "data"
    / "raw"
    / "carecall-memory-master"
    / "data"
    / "carecall-memory_en_auto_translated.json"
)


def load_users(path=DATA_PATH):
    """Returns a list of users; each user is a list of sessions."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def format_dialogue(dialogue):
    """Turns the dataset's turn list into the text our prompt expects."""
    lines = []
    for turn in dialogue:
        speaker = "Robot" if turn["role"] == "system" else "Person"
        lines.append(f"{speaker}: {turn['text']}")
    return "\n".join(lines)