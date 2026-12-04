import csv
import json
import random
import time
import traceback
from pathlib import Path

from data_loader import load_users, format_dialogue
from extractor import extract_persona
from memory_manager import new_persona, update_persona, save_persona, promote_patterns, PERSONA_DIR

# ---------------- settings ----------------
N_USERS = 5          # how many users to process
SEED = 21            # same seed -> same users every time (use the same on both computers)
MIN_SESSIONS = 3     # only pick users with at least this many sessions
# Users we already looked at while developing. They are never part of the test sample.
DEV_USER_IDS = [
    "interactive-0", "interactive-684", "interactive-253", "interactive-43", "interactive-37",
    "interactive-405", "interactive-264", "interactive-302", "interactive-735", "interactive-767",
]
# ------------------------------------------

BASE = Path(__file__).parent
CACHE_DIR = BASE / "data" / "processed" / "extractions"
REPORT_DIR = BASE / "data" / "processed" / "reports"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
PERSONA_DIR.mkdir(exist_ok=True)


def user_id_of(user):
    return user[0]["guid"].rsplit("-", 1)[0]


def pick_users(users):
    candidates = [
        i for i, u in enumerate(users)
        if len(u) >= MIN_SESSIONS and user_id_of(u) not in DEV_USER_IDS
    ]
    random.Random(SEED).shuffle(candidates)
    return candidates[:N_USERS]


def get_extraction(session):
    path = CACHE_DIR / f"{session['guid']}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")), True
    extracted = extract_persona(format_dialogue(session["dialogue"])).model_dump()
    path.write_text(json.dumps(extracted, indent=2, ensure_ascii=False), encoding="utf-8")
    return extracted, False


def write_report(user, persona, extractions):
    """A readable file for manual checking: dialogue + extraction + dataset reference."""
    lines = [f"# {persona['user_id']}", ""]
    for session, extracted in zip(user, extractions):
        lines += [f"## {session['guid']}", "", "### Dialogue", "```", format_dialogue(session["dialogue"]), "```", ""]
        lines += ["### Our extraction"]
        for category, facts in extracted.items():
            for f in facts:
                lines.append(f"- [{category}] {f['value']} ({f['kind']}, {f['durability']}) -- \"{f['evidence']}\"")
        lines += ["", "### Dataset reference summary of this session"]
        lines += [f"- {s}" for s in session["summary"]] or ["- (empty)"]
        lines.append("")
    lines += ["## FINAL PERSONA (stable facts)", ""]
    for f in persona["facts"]:
        flag = f" **[conflicts with #{f['conflicts_with']}]**" if f["conflicts_with"] else ""
        derived = " (derived from the session log)" if f.get("derived") else ""
        lines.append(f"- #{f['id']} [{f['category']}] {f['value']} (sessions: {', '.join(s.rsplit('-', 1)[1] for s in f['sessions'])}){derived}{flag}")
        for h in f["history"]:
            lines.append(f"    - was: {h['old_value']} (changed in {h['session']})")
    lines += ["", "## SESSION LOG (temporary facts)", ""]
    lines += [f"- {e['session'].rsplit('-', 1)[1]} [{e['category']}] {e['value']}" for e in persona["session_log"]] or ["- (none)"]
    lines += ["", "## DATASET REFERENCE: memory going into the last session", ""]
    lines += [f"- {m}" for m in user[-1]["memory"]] or ["- (empty)"]
    lines += ["", "## DATASET REFERENCE: summary of the last session", ""]
    lines += [f"- {s}" for s in user[-1]["summary"]] or ["- (empty)"]
    (REPORT_DIR / f"{persona['user_id']}.md").write_text("\n".join(lines), encoding="utf-8")


def write_label_sheet(persona):
    """CSV for manual judging. Never overwritten, so your labels are safe."""
    path = REPORT_DIR / f"{persona['user_id']}_labels.csv"
    if path.exists():
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["user_id", "fact_id", "category", "value", "evidence_quote", "sessions", "derived",
                    "label (correct / wrong / unsupported / duplicate)",
                    "category correct? (yes/no)", "evidence supports the fact? (yes/no)", "notes"])
        for fact in persona["facts"]:
            w.writerow([persona["user_id"], fact["id"], fact["category"], fact["value"],
                        " | ".join(e["quote"] for e in fact["evidence"]),
                        ",".join(s.rsplit("-", 1)[1] for s in fact["sessions"]),
                        "yes" if fact.get("derived") else "", "", "", "", ""])


def process_user(user):
    user_id = user_id_of(user)
    persona_path = PERSONA_DIR / f"{user_id}.json"

    if persona_path.exists():
        persona = json.loads(persona_path.read_text(encoding="utf-8"))
        extractions = [get_extraction(s)[0] for s in user]  # all cached, instant
        print(f"{user_id}: persona already exists, only refreshing report")
    else:
        persona = new_persona(user_id)
        extractions = []
        for session in user:
            t0 = time.time()
            extracted, cached = get_extraction(session)
            t1 = time.time()
            update_persona(persona, session["guid"], extracted)
            t2 = time.time()
            extractions.append(extracted)
            print(f"  {session['guid']}: extraction {t1 - t0:.0f}s{' (cached)' if cached else ''}, merge {t2 - t1:.0f}s")
        t0 = time.time()
        promote_patterns(persona)
        print(f"  promote patterns: {time.time() - t0:.0f}s")
        save_persona(persona)

    write_report(user, persona, extractions)
    write_label_sheet(persona)
    return len(persona["facts"])


def main():
    users = load_users()
    chosen = pick_users(users)
    print("Users chosen:", ", ".join(user_id_of(users[i]) for i in chosen))
    print(f"Sessions to process: {sum(len(users[i]) for i in chosen)}\n")

    start = time.time()
    for n, idx in enumerate(chosen, 1):
        user = users[idx]
        print(f"[{n}/{len(chosen)}] {user_id_of(user)} ({len(user)} sessions)")
        try:
            n_facts = process_user(user)
            print(f"  done: {n_facts} facts\n")
        except Exception:
            err = traceback.format_exc()
            print("  FAILED, skipping this user (details in reports/errors.log)\n")
            with open(REPORT_DIR / "errors.log", "a", encoding="utf-8") as f:
                f.write(f"{user_id_of(user)}\n{err}\n{'-' * 60}\n")
        print(f"  elapsed: {(time.time() - start) / 60:.1f} min\n")

    print("All done. Reports are in data/processed/reports/")


if __name__ == "__main__":
    main()