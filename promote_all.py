import json
from pathlib import Path

from memory_manager import promote_patterns, save_persona, PERSONA_DIR

for path in sorted(PERSONA_DIR.glob("interactive-*.json")):
    persona = json.loads(path.read_text(encoding="utf-8"))
    before = len(persona["facts"])
    promote_patterns(persona)
    save_persona(persona)
    print(f"{persona['user_id']}: {before} -> {len(persona['facts'])} facts")
    for f in persona["facts"][before:]:
        print(f"    + [{f['category']}] {f['value']} (sessions {', '.join(s.rsplit('-S', 1)[1] for s in f['sessions'])})")