"""
Health-check / désactivation automatique des modèles du registre.

Sans ça, un modèle qui devient injoignable (clé expirée, provider en panne,
serveur vLLM local arrêté) reste candidat pour l'Agent Décision, qui peut
alors échouer dessus en pleine requête utilisateur. Ce module ping chaque
modèle enregistré (GET {endpoint}/models, un appel léger et déjà standard,
pas de vraie génération) et met à jour `ModelRegistryEntry.availability`
en conséquence : "online" / "offline".

Appelé automatiquement au démarrage (main.py lifespan) et exposable via
POST /models/health-check pour un contrôle manuel depuis le dashboard.
"""
from __future__ import annotations

import asyncio
import time
from datetime import datetime, timezone

import httpx
from sqlalchemy.orm import Session

from core.config import get_settings
from core.database import ModelRegistryEntry, list_registry

_TIMEOUT = 6.0


async def _ping_one(entry: ModelRegistryEntry) -> tuple[str, bool, float | None]:
    """Ping un modèle et mesure la latence réelle de la réponse (ou de
    l'échec). La latence remonte au dashboard (GET /health/vllm) pour
    distinguer un fournisseur qui répond lentement d'un fournisseur qui ne
    répond pas du tout — les deux étaient auparavant indiscernables (juste
    "offline").

    Amélioration : on ne se contente plus de vérifier que le fournisseur
    répond (GET /models peut réussir même si le `api_name` précis
    enregistré pour CE modèle n'existe pas chez lui — c'est justement ce
    qui causait des 404 silencieux à l'exécution malgré un health-check
    "online"). On vérifie maintenant que `entry.api_name` figure bien dans
    la liste des modèles renvoyée par le fournisseur avant de déclarer le
    modèle disponible."""
    settings = get_settings()
    base_url = entry.endpoint_url or settings.vllm_base_url

    # Un modèle OpenRouter listé sans clé configurée ne pourra JAMAIS répondre
    # à une vraie requête de génération (401), même si GET /models (lecture
    # publique du catalogue) réussit. Le marquer "offline" directement évite
    # qu'il soit choisi comme candidat par l'Agent Décision en attendant
    # qu'une clé soit ajoutée à OPENROUTER_API_KEY dans .env.
    if "openrouter.ai" in base_url and not settings.openrouter_api_key:
        return entry.name, False, None

    headers = {}
    api_key = settings.vllm_api_key
    if "openrouter.ai" in base_url and settings.openrouter_api_key:
        api_key = settings.openrouter_api_key
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
            resp = await client.get(f"{base_url}/models", headers=headers)
            latency_ms = (time.perf_counter() - start) * 1000
            if resp.status_code >= 500:
                return entry.name, False, round(latency_ms, 1)

            # Vérification du nom exact : sans ça, un mismatch api_name /
            # endpoint reste invisible tant qu'aucune vraie requête de chat
            # n'est envoyée (voir agents/graph.py::_execution_node).
            try:
                available_ids = {m["id"] for m in resp.json().get("data", [])}
            except Exception:
                # Réponse pas au format OpenAI attendu -> on ne peut pas
                # vérifier le nom précis, on retombe sur la connectivité
                # simple (comportement précédent) plutôt que de bloquer.
                return entry.name, resp.status_code < 500, round(latency_ms, 1)

            if available_ids and entry.api_name not in available_ids:
                return entry.name, False, round(latency_ms, 1)

            return entry.name, resp.status_code < 500, round(latency_ms, 1)
    except Exception:
        latency_ms = (time.perf_counter() - start) * 1000
        return entry.name, False, round(latency_ms, 1)


async def check_all_models(db: Session) -> dict[str, str]:
    """Ping tous les modèles du registre en parallèle et met à jour leur
    disponibilité, la latence du ping et l'horodatage en base. Renvoie
    {nom_modèle: "online"|"offline"}."""
    entries = list_registry(db, only_available=False)
    if not entries:
        return {}

    results = await asyncio.gather(*[_ping_one(e) for e in entries])
    status_by_name = {name: ("online" if ok else "offline") for name, ok, _ in results}
    latency_by_name = {name: latency for name, _, latency in results}
    now = datetime.now(timezone.utc)

    for entry in entries:
        entry.availability = status_by_name.get(entry.name, entry.availability)
        entry.checked_at = now
        if entry.name in latency_by_name and latency_by_name[entry.name] is not None:
            entry.last_latency_ms = latency_by_name[entry.name]
    db.commit()

    return status_by_name