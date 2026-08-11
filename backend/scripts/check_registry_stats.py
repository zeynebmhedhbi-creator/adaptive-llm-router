"""
scripts/check_registry_stats.py — état des lieux rapide du Model Registry :
combien de modèles au total, par source, et combien sont encore sur le
domain par défaut ("general"/vide) ou sans endpoint_url.

Usage (depuis backend/) :
    python scripts/check_registry_stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import text

from core.database import _get_session_factory, init_db


def main() -> None:
    init_db()
    db = _get_session_factory()()
    try:
        print("=== Par source ===")
        rows = db.execute(
            text(
                """
                SELECT
                    source,
                    COUNT(*) AS total,
                    COUNT(*) FILTER (
                        WHERE domain = 'general' OR domain IS NULL OR domain = ''
                    ) AS general_count,
                    COUNT(*) FILTER (
                        WHERE endpoint_url IS NULL OR endpoint_url = ''
                    ) AS no_endpoint_count
                FROM model_registry
                GROUP BY source
                ORDER BY total DESC
                """
            )
        ).fetchall()
        for r in rows:
            print(f"  source={r.source:<12} total={r.total:<5} general={r.general_count:<5} sans_endpoint={r.no_endpoint_count}")

        total = db.execute(text("SELECT COUNT(*) FROM model_registry")).scalar()
        print(f"\n=== TOTAL modèles en base : {total} ===")

        print("\n=== Modèles sans endpoint_url (fantômes potentiels) ===")
        ghosts = db.execute(
            text(
                "SELECT name, source, endpoint_url FROM model_registry "
                "WHERE endpoint_url IS NULL OR endpoint_url = ''"
            )
        ).fetchall()
        if not ghosts:
            print("  (aucun)")
        for g in ghosts:
            print(f"  {g.name} (source={g.source})")

        print("\n=== Modèles 'provider' avec prix par défaut fictif (0.0008$/1k) ===")
        fake_priced = db.execute(
            text(
                "SELECT name FROM model_registry "
                "WHERE source = 'provider' AND cost_per_1k_usd = 0.0008"
            )
        ).fetchall()
        if not fake_priced:
            print("  (aucun — tous les modèles provider ont un prix connu)")
        for m in fake_priced:
            print(f"  {m.name}")
    finally:
        db.close()


if __name__ == "__main__":
    main()