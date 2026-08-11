"""
Nettoyage ponctuel du Model Registry (à exécuter UNE FOIS après mise à jour
du code, pour corriger les données déjà en base avant les correctifs).

Corrige :
  - BUG 5 : cost_per_1k_usd négatif/aberrant (ex: -1000.0) -> clampé à 0.0
  - BUG 6 : entrées qui ne sont pas de vrais modèles de chat/génération
            (méta-routeurs "openrouter/openrouter/auto",
             "openrouter/openrouter/bodybuilder") -> supprimées
  - BUG 7 : entrée de développement pointant vers un tunnel Cloudflare local
            -> supprimée

Usage (depuis backend/, venv activé) :
    python scripts/cleanup_registry.py            # dry-run (affiche seulement)
    python scripts/cleanup_registry.py --apply     # applique réellement
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import text
from core.database import _get_session_factory, init_db

# Noms à supprimer purement et simplement (pas de vrais modèles appelables).
NAMES_TO_DELETE = [
    "openrouter/openrouter/auto",
    "openrouter/openrouter/bodybuilder",
]

# Motif d'URL d'endpoint à traiter comme "environnement de dev local" :
# toute entrée dont l'endpoint_url contient un de ces fragments est
# supprimée (tunnel Cloudflare temporaire, localhost, etc.).
DEV_ENDPOINT_FRAGMENTS = ["trycloudflare.com", "localhost", "127.0.0.1", "ngrok"]


def main(apply: bool) -> None:
    init_db()
    db = _get_session_factory()()

    print("=== 1. Coûts négatifs/aberrants (cost_per_1k_usd < 0) ===")
    rows = db.execute(
        text("SELECT name, cost_per_1k_usd FROM model_registry WHERE cost_per_1k_usd < 0")
    ).fetchall()
    for r in rows:
        print(f"  - {r.name}: {r.cost_per_1k_usd} -> 0.0")
    if apply and rows:
        db.execute(text("UPDATE model_registry SET cost_per_1k_usd = 0.0 WHERE cost_per_1k_usd < 0"))
        db.commit()
        print(f"  -> {len(rows)} ligne(s) corrigée(s).")

    print()
    print("=== 2. Méta-routeurs / non-modèles à supprimer ===")
    placeholders = ", ".join(f"'{n}'" for n in NAMES_TO_DELETE)
    rows = db.execute(
        text(f"SELECT name FROM model_registry WHERE name IN ({placeholders})")
    ).fetchall()
    for r in rows:
        print(f"  - {r.name}")
    if apply and rows:
        db.execute(text(f"DELETE FROM model_registry WHERE name IN ({placeholders})"))
        db.commit()
        print(f"  -> {len(rows)} ligne(s) supprimée(s).")

    print()
    print("=== 3. Entrées pointant vers un environnement de dev local ===")
    like_clauses = " OR ".join(f"endpoint_url LIKE '%{f}%'" for f in DEV_ENDPOINT_FRAGMENTS)
    rows = db.execute(text(f"SELECT name, endpoint_url FROM model_registry WHERE {like_clauses}")).fetchall()
    for r in rows:
        print(f"  - {r.name} ({r.endpoint_url})")
    if apply and rows:
        db.execute(text(f"DELETE FROM model_registry WHERE {like_clauses}"))
        db.commit()
        print(f"  -> {len(rows)} ligne(s) supprimée(s).")

    db.close()
    print()
    if not apply:
        print("Dry-run terminé. Relance avec --apply pour appliquer ces changements.")
    else:
        print("Nettoyage appliqué.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true", help="Applique les changements (sinon dry-run)")
    args = parser.parse_args()
    main(apply=args.apply)