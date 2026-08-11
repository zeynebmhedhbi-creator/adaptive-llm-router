"""
scripts/backfill_domains.py — rétro-peuplement one-shot du `domain` pour les
modèles DÉJÀ enregistrés dans le Model Registry (ex: les 371 modèles
importés avant que discovery.py n'utilise la vraie description fournisseur
/ l'inférence LLM — voir core/discovery.py).

Ne re-découvre RIEN (aucun appel à /models pour ré-importer des modèles) :
on part uniquement de ce qui est déjà en base, et on ne touche qu'aux lignes
dont domain vaut encore la sentinelle "general" (vide ou non renseigné) —
exactement le même critère que register_model() dans core/database.py, pour
ne jamais écraser un réglage déjà affiné (PATCH manuel ou exécution
précédente de ce script).

Deux cas selon `source` :
- "openrouter" : on récupère UNE fois le catalogue public OpenRouter et on
  réutilise le champ `description` de chaque modèle (déjà présent dans
  l'API, gratuit — aucun appel LLM).
- "provider" / "manual" / autre : pas de description disponible -> on
  demande au LLM de raisonnement déjà utilisé par les agents
  (core/reasoning_llm.py) de juger une courte spécialité à partir du nom
  (api_name), une fois par modèle.

Usage (depuis backend/) :
    python scripts/backfill_domains.py [--dry-run] [--limit N]

--dry-run : affiche ce qui serait changé sans écrire en base.
--limit N : ne traite que les N premières lignes concernées (utile pour un
            premier essai avant de lancer sur l'ensemble des 371 modèles).
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Permet `python scripts/backfill_domains.py` depuis n'importe quel cwd, en
# retrouvant backend/ (parent de scripts/) sur sys.path pour les imports
# `core.*` ci-dessous.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import httpx

from core.database import ModelRegistryEntry, _get_session_factory, init_db
from core.discovery import (
    OPENROUTER_MODELS_URL,
    _DEFAULT_DOMAIN,
    _domain_from_provider_description,
    _infer_domain_via_llm,
)


async def _fetch_openrouter_descriptions() -> dict[str, str | None]:
    """Un seul appel réseau pour tout le run (pas un par modèle)."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(OPENROUTER_MODELS_URL)
        resp.raise_for_status()
        data = resp.json()
    return {m.get("id"): m.get("description") for m in data.get("data", []) if m.get("id")}


async def backfill(dry_run: bool = False, limit: int | None = None) -> None:
    init_db()  # s'assure que la table existe déjà (ne touche pas aux données)
    Session = _get_session_factory()
    db = Session()

    try:
        rows = (
            db.query(ModelRegistryEntry)
            .filter(
                (ModelRegistryEntry.domain.is_(None))
                | (ModelRegistryEntry.domain == "")
                | (ModelRegistryEntry.domain == _DEFAULT_DOMAIN)
            )
            .order_by(ModelRegistryEntry.name)
            .all()
        )
        if limit is not None:
            rows = rows[:limit]

        print(f"[backfill_domains] {len(rows)} modèle(s) avec domain='{_DEFAULT_DOMAIN}' (ou vide) à traiter.")
        if not rows:
            return

        openrouter_descriptions: dict[str, str | None] = {}
        if any(r.source == "openrouter" for r in rows):
            print("[backfill_domains] récupération du catalogue OpenRouter (1 appel)...")
            try:
                openrouter_descriptions = await _fetch_openrouter_descriptions()
            except Exception as exc:  # noqa: BLE001 — on continue avec l'inférence LLM en repli
                print(f"[backfill_domains] catalogue OpenRouter indisponible ({exc}), repli LLM pour tous.")

        updated, unchanged, errors = 0, 0, 0
        for row in rows:
            try:
                if row.source == "openrouter":
                    description = openrouter_descriptions.get(row.api_name)
                    new_domain = _domain_from_provider_description(description)
                    if new_domain == _DEFAULT_DOMAIN:
                        # Pas de description fournisseur : on retente via le LLM
                        # à partir du nom plutôt que de laisser "general".
                        new_domain = await _infer_domain_via_llm(row.api_name)
                else:
                    new_domain = await _infer_domain_via_llm(row.api_name)
            except Exception as exc:  # noqa: BLE001 — une erreur sur un modèle ne doit pas stopper les autres
                print(f"  [erreur] {row.name}: {exc}")
                errors += 1
                continue

            if new_domain == _DEFAULT_DOMAIN or not new_domain:
                unchanged += 1
                continue

            print(f"  {row.name} : \"{_DEFAULT_DOMAIN}\" -> \"{new_domain}\"")
            if not dry_run:
                row.domain = new_domain
            updated += 1

        if not dry_run and updated:
            db.commit()

        print(
            f"[backfill_domains] terminé — {updated} mis à jour, {unchanged} inchangé(s) "
            f"(toujours pas d'info exploitable), {errors} erreur(s)."
            + (" (dry-run : rien écrit en base)" if dry_run else "")
        )
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="n'écrit rien en base, affiche seulement")
    parser.add_argument("--limit", type=int, default=None, help="ne traiter que les N premiers modèles concernés")
    args = parser.parse_args()

    asyncio.run(backfill(dry_run=args.dry_run, limit=args.limit))


if __name__ == "__main__":
    main()
