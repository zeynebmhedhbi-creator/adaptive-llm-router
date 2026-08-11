"""
scripts/remove_non_chat_models.py — retire du Model Registry les modèles qui
ne sont pas des modèles de chat-completion (audio, TTS, modération), et qui
n'ont donc rien à faire dans un routeur de requêtes LLM texte.

Usage (depuis backend/) :
    python scripts/remove_non_chat_models.py --dry-run
    python scripts/remove_non_chat_models.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text

from core.database import _get_session_factory, init_db

# Même liste de motifs que le filtre ajouté dans core/discovery.py — à garder
# synchronisée si l'un des deux change.
_NON_CHAT_MODEL_PATTERNS = ("whisper", "orpheus", "prompt-guard", "guard", "tts")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    init_db()
    db = _get_session_factory()()
    try:
        rows = db.execute(text("SELECT name FROM model_registry")).fetchall()
        to_delete = [
            r.name for r in rows
            if any(p in r.name.lower() for p in _NON_CHAT_MODEL_PATTERNS)
        ]

        print(f"[remove_non_chat_models] {len(to_delete)} modèle(s) non-chat trouvé(s) :")
        for name in to_delete:
            print(f"  - {name}")

        if not to_delete:
            return

        if args.dry_run:
            print("[remove_non_chat_models] dry-run : rien supprimé.")
            return

        db.execute(
            text("DELETE FROM model_registry WHERE name = ANY(:names)"),
            {"names": to_delete},
        )
        db.commit()
        print(f"[remove_non_chat_models] {len(to_delete)} modèle(s) supprimé(s).")
    finally:
        db.close()


if __name__ == "__main__":
    main()