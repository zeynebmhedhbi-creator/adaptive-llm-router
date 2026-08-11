"""
core/live_load.py — charge GPU LIVE par modèle (section 5.3 et 11 du document
de conception : « gpu_load réel viendrait de Redis/Prometheus, non branché
ici »).

Ce module comble exactement cette limite identifiée dans le document : au
lieu d'un gpu_load figé dans le Model Registry, on mesure le nombre de
requêtes réellement en cours d'exécution sur vLLM pour chaque modèle, et on
le normalise par une capacité de référence (MAX_CONCURRENT_PER_MODEL).

Implémentation en mémoire (un compteur par process) : suffisante pour un
backend mono-worker (le cas du projet). Pour un déploiement multi-worker/
multi-instance, remplacer `_active` par des compteurs Redis (INCR/DECR sur
une clé par modèle) — Redis est déjà configuré dans .env, il ne reste qu'à
brancher le client à cet endroit précis sans toucher aux agents.
"""
from __future__ import annotations

import asyncio
import re
import time
from collections import defaultdict

import httpx

from core.config import get_settings

_active: dict[str, int] = defaultdict(int)
_lock = asyncio.Lock()

# Cache mémoire des métriques Prometheus natives de vLLM : {model_name:
# (valeur_normalisée_0..1, timestamp_du_scrape)}. Évite de re-scrapper
# /metrics à chaque appel de current_gpu_load() (potentiellement plusieurs
# fois par requête de routage) — on retombe sur la valeur en cache tant
# qu'elle a moins de `vllm_metrics_cache_seconds`.
_native_cache: dict[str, tuple[float, float]] = {}

# Regex Prometheus : capture la valeur numérique d'une métrique, qu'elle ait
# des labels ({...}) ou non, ex :
#   vllm:num_requests_running{model_name="qwen"} 2.0
#   vllm:num_requests_running 2.0
_METRIC_RE_TEMPLATE = r'^{name}(?:\{{[^}}]*\}})?\s+([0-9.eE+-]+)\s*$'


def _parse_metric(text: str, metric_name: str) -> float | None:
    pattern = re.compile(_METRIC_RE_TEMPLATE.format(name=re.escape(metric_name)), re.MULTILINE)
    values = [float(m.group(1)) for m in pattern.finditer(text)]
    if not values:
        return None
    # Un serveur vLLM peut exposer la métrique par-modèle (plusieurs lignes,
    # une par valeur de label) ; on additionne (ex. requêtes en cours,
    # toutes queues confondues) plutôt que de ne garder que la première.
    return sum(values)


async def _fetch_native_load(model_name: str, base_url: str) -> float | None:
    """Interroge GET {base_url}/metrics (endpoint Prometheus natif exposé par
    vLLM) et combine charge de la file d'attente + occupation du KV-cache en
    une seule valeur 0..1. Renvoie None si /metrics n'est pas joignable ou
    n'expose pas ces métriques (cas des fournisseurs non-vLLM comme Groq/
    OpenRouter) — l'appelant retombe alors sur le compteur interne.
    """
    settings = get_settings()
    # /metrics est en général exposé à la racine du serveur, pas sous /v1 —
    # on retire un éventuel suffixe /v1 de l'URL de base avant d'appeler.
    metrics_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        async with httpx.AsyncClient(timeout=settings.vllm_metrics_timeout_seconds) as client:
            resp = await client.get(f"{metrics_url}/metrics")
            if resp.status_code >= 400:
                return None
            text = resp.text
    except Exception:
        return None

    running = _parse_metric(text, "vllm:num_requests_running")
    waiting = _parse_metric(text, "vllm:num_requests_waiting")
    cache_pct = _parse_metric(text, "vllm:gpu_cache_usage_perc")

    if running is None and waiting is None and cache_pct is None:
        # /metrics a répondu mais ne contient aucune métrique vLLM connue
        # (probablement pas un vrai serveur vLLM) -> repli.
        return None

    capacity = max(1, settings.max_concurrent_per_model)
    queue_load = min(1.0, ((running or 0.0) + (waiting or 0.0)) / capacity)
    cache_load = min(1.0, (cache_pct or 0.0) / 100.0) if cache_pct is not None else 0.0
    # On prend le maximum plutôt qu'une moyenne : un serveur peut avoir peu
    # de requêtes en file mais un KV-cache déjà proche de la saturation (ou
    # l'inverse) — le critère G doit refléter le facteur le plus contraignant.
    return round(max(queue_load, cache_load), 3)


async def acquire(model_name: str) -> None:
    """Signale le début d'une requête réelle vers `model_name`."""
    async with _lock:
        _active[model_name] += 1


async def release(model_name: str) -> None:
    """Signale la fin d'une requête vers `model_name`."""
    async with _lock:
        _active[model_name] = max(0, _active[model_name] - 1)


async def refresh_native_load(model_name: str, base_url: str | None) -> None:
    """Rafraîchit le cache de métriques natives pour `model_name`, si activé
    et si le cache est périmé. À appeler avant current_gpu_load() dans le
    chemin critique (agent_decision) — silencieux en cas d'échec, le repli
    sur le compteur interne est automatique."""
    settings = get_settings()
    if not settings.use_vllm_native_metrics or not base_url:
        return
    cached = _native_cache.get(model_name)
    now = time.monotonic()
    if cached and (now - cached[1]) < settings.vllm_metrics_cache_seconds:
        return
    value = await _fetch_native_load(model_name, base_url)
    if value is not None:
        _native_cache[model_name] = (value, now)
    elif cached is None:
        # Pas de métriques natives ET pas de valeur en cache : on marque
        # explicitement "pas de source native" pour que current_gpu_load()
        # retombe sur le compteur interne sans re-essayer à chaque appel
        # dans la même fenêtre de cache.
        _native_cache[model_name] = (-1.0, now)


def current_gpu_load(model_name: str) -> float:
    """Charge GPU normalisée 0..1 pour `model_name`.

    Utilise en priorité les métriques natives vLLM (file d'attente + KV-cache,
    via refresh_native_load) si disponibles et fraîches ; sinon, repli sur le
    compteur interne (nombre de requêtes envoyées par CE process) — le
    comportement d'origine, conservé pour les fournisseurs non-vLLM (Groq,
    OpenRouter) qui n'exposent pas /metrics.
    """
    settings = get_settings()
    cached = _native_cache.get(model_name)
    if cached is not None:
        value, ts = cached
        if value >= 0.0 and (time.monotonic() - ts) < settings.vllm_metrics_cache_seconds * 4:
            return value

    capacity = max(1, settings.max_concurrent_per_model)
    return round(min(1.0, _active.get(model_name, 0) / capacity), 3)


def snapshot() -> dict[str, int]:
    """Nombre de requêtes actives par modèle, à l'instant présent (debug/API)."""
    return dict(_active)


def native_metrics_snapshot() -> dict[str, float]:
    """Dernières valeurs de charge natives connues par modèle (debug/API),
    -1.0 signifiant "pas de source native disponible, repli actif"."""
    return {name: value for name, (value, _ts) in _native_cache.items()}
