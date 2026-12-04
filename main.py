import json
import time
from pathlib import Path

from data_loader import load_users, format_dialogue
from extractor import extract_persona
from memory_manager import new_persona, update_persona, save_persona

N_SESSIONS = None   # None = all sessions of the user
CACHE_DIR = Path(__file__).parent / "data" / "processed" / "extractions"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def get_extraction(session):
    path = CACHE_DIR / f"{session['guid']}.json"
    if path.exists():
        print("  (loaded from saved file)")
        return json.loads(path.read_text(encoding="utf-8"))
    conversation = format_dialogue(session["dialogue"])
    extracted = extract_persona(conversation).model_dump()
    path.write_text(json.dumps(extracted, indent=2, ensure_ascii=False), encoding="utf-8")
    return extracted


users = load_users()
user = users[0]
user_id = user[0]["guid"].rsplit("-", 1)[0]   # "interactive-0"
persona = new_persona(user_id)

sessions = user[:N_SESSIONS]

for session in sessions:
    print("Processing", session["guid"])

    t0 = time.time()
    extracted = get_extraction(session)
    print(f"  extraction: {time.time() - t0:.0f}s")

    t0 = time.time()
    update_persona(persona, session["guid"], extracted)
    print(f"  merge:      {time.time() - t0:.0f}s")

save_persona(persona)

print("\nFINAL PERSONA (stable facts):")
for f in persona["facts"]:
    conflict = f" [CONFLICTS WITH #{f['conflicts_with']}]" if f["conflicts_with"] else ""
    print(f"#{f['id']} [{f['category']}] {f['value']}  (seen in {len(f['sessions'])} sessions){conflict}")
    for h in f["history"]:
        print(f"     was: {h['old_value']} (changed in {h['session']})")

print("\nSESSION LOG (temporary facts, not part of the persona):")
for e in persona["session_log"]:
    print(f"  {e['session']} [{e['category']}] {e['value']}")

next_idx = len(sessions)
if next_idx < len(user):
    reference, label = user[next_idx]["memory"], "dataset memory going into the next session"
else:
    reference, label = sessions[-1]["summary"], "dataset summary of the last session"
print(f"\nREFERENCE ({label}):")
for item in reference:
    print("  -", item)