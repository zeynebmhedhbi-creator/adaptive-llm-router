"""
Découverte automatique de modèles (extension de la section 6.5 : « chaque
modèle existant », pas seulement les modèles du bootstrap).

Deux sources sont supportées, toutes les deux via des routes déjà
standardisées (pas de scraping) :

- "openrouter" : GET https://openrouter.ai/api/v1/models — catalogue
  public de 200+ modèles, tous fournisseurs confondus, avec pricing réel
  (prompt/completion par token) et context_length. Pas besoin de clé API
  pour lister (seulement pour appeler un modèle ensuite, via
  OPENROUTER_API_KEY).
- "provider" : GET {VLLM_BASE_URL}/models — le endpoint OpenAI-compatible
  déjà configuré (vLLM auto-hébergé en local, ou Groq tel qu'utilisé
  aujourd'hui dans .env). Ne renvoie que des IDs, sans métadonnées : les
  profils Q/L/C/G sont donc estimés par heuristique de nom.

Dans les deux cas, un modèle découvert est transformé en un dict prêt à
passer à `core.database.register_model` (mêmes clés que
`ModelRegisterRequest`, plus `source`). L'appelant (POST /models/discover)
décide s'il écrase les modèles déjà enregistrés ou seulement les nouveaux
(défaut : on ne touche pas à un modèle déjà présent, pour ne pas effacer un
historique/réglage déjà affiné par l'usage réel — voir main.py).
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any

import httpx
from sqlalchemy.orm import Session

from core.config import get_settings
from core.reasoning_llm import ReasoningError, ask_llm_text

logger = logging.getLogger(__name__)

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_API_BASE = "https://openrouter.ai/api/v1"

# Sentinelle : c'est la seule valeur que register_model()/discover_all()
# sont autorisés à écraser automatiquement (voir core/database.py). Toute
# autre valeur est considérée comme "déjà affinée" (description fournisseur,
# LLM de secours, ou PATCH /models/{name}/domain) et ne doit plus jamais
# être recalculée à l'aveugle.
_DEFAULT_DOMAIN = "general"
_NON_CHAT_MODEL_PATTERNS = ("whisper", "orpheus", "prompt-guard", "guard", "tts")
# Longueur max stockée pour un domain dérivé d'une description libre
# (fournisseur ou LLM) — assez pour être discriminant sémantiquement, assez
# court pour rester lisible dans le dashboard.
_DOMAIN_MAX_LEN = 300

# Tarifs Groq réels connus (USD par 1000 tokens, moyenne input/output),
# pour les modèles de chat-completion les plus courants du catalogue. Sert
# de repli pour discover_openai_compatible_provider() quand le fournisseur
# ne renvoie aucune métadonnée de prix (cas standard de l'endpoint
# OpenAI-compatible /models). Sans cette table, TOUS les modèles Groq
# recevaient la même valeur neutre (0.0008$/1k) -> impossible de
# différencier "moins cher" entre modèles alors que les tarifs réels vont
# de 0.05 à 3.00 $/1M tokens selon le modèle.
# Source : tarification publique Groq (à réviser périodiquement, les prix
# provider peuvent changer).
GROQ_KNOWN_PRICING_PER_1K_USD: dict[str, float] = {
    "llama-3.1-8b-instant": 0.000065,
    "llama-3.3-70b-versatile": 0.00069,
    "openai/gpt-oss-20b": 0.0001875,
    "openai/gpt-oss-120b": 0.000375,
    "openai/gpt-oss-safeguard-20b": 0.0001875,
    "qwen/qwen3.6-27b": 0.0018,
}

# Regex très permissive pour repérer une taille de modèle dans son nom
# (ex: "llama-3-70b-instruct", "mixtral-8x7b", "qwen2.5-72b").
_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*x?\s*b\b", re.IGNORECASE)


def _estimate_size_billion(name: str) -> float:
    """Extrait une taille approximative en milliards de paramètres à
    partir du nom du modèle. Renvoie 7.0 (taille médiane courante) si rien
    n'est trouvé, pour rester dans une fourchette neutre."""
    matches = _SIZE_RE.findall(name)
    if not matches:
        return 7.0
    try:
        return max(float(m) for m in matches)
    except ValueError:
        return 7.0


def _name_jitter(name: str) -> float:
    """Décalage déterministe (-0.035..+0.035) dérivé du nom du modèle.

    Sans taille détectable dans le nom (cas fréquent : "jamba-large",
    "aion-1.0", ...), la formule ci-dessous retombait auparavant sur la
    même taille par défaut (7B) pour tous ces modèles, donc EXACTEMENT le
    même Q/L pour des modèles totalement différents — ce qui ressemble à
    des données dupliquées/fausses dans le Registre. Ce petit décalage
    stable (même nom -> même décalage à chaque appel, donc reproductible,
    pas aléatoire) casse ces égalités visuelles sans fausser l'ordre de
    grandeur de l'estimation."""
    h = sum((i + 1) * ord(c) for i, c in enumerate(name))
    return ((h % 71) / 70 - 0.5) * 0.07


def estimate_profile_from_name(name: str) -> dict[str, float | str]:
    """Heuristique de secours (aucune métadonnée fournie par le provider).
    Plus le modèle est "gros" (nom), plus on suppose une meilleure qualité
    mais une latence et un coût plus élevés — c'est un POINT DE DÉPART
    grossier, corrigé ensuite par l'historique EMA réel
    (core.database.update_history_ema) dès que le modèle sert du trafic."""
    size_b = _estimate_size_billion(name)
    lowered = name.lower()
    jitter = _name_jitter(name)

    # Qualité : croît doucement avec la taille, plafonnée
    quality = min(0.95, 0.45 + 0.10 * (size_b**0.35)) + jitter
    # Latence (1 = rapide) : décroît avec la taille
    latency = max(0.15, 1.0 - 0.06 * (size_b**0.4)) - jitter
    # Coût normalisé (1 = cher) : croît avec la taille
    cost = min(0.95, 0.08 + 0.09 * (size_b**0.35)) + jitter * 0.5

    if any(k in lowered for k in ("mini", "small", "tiny", "instant", "flash", "lite", "haiku")):
        quality -= 0.05
        latency = min(1.0, latency + 0.15)
        cost = max(0.05, cost - 0.10)
    if any(k in lowered for k in ("large", "ultra", "opus", "max", "pro", "405b", "flagship")):
        quality += 0.06
        latency = max(0.1, latency - 0.08)
        cost += 0.08
    if any(k in lowered for k in ("code", "coder", "coding")):
        quality += 0.05  # spécialiste : suppose une meilleure qualité sur sa niche

    return {
        "quality": round(min(max(quality, 0.05), 0.98), 3),
        "latency": round(min(max(latency, 0.05), 0.98), 3),
        "cost": round(min(max(cost, 0.02), 0.98), 3),
        "gpu_load_baseline": 0.2,
        "size": f"~{size_b:g}B" if size_b != 7.0 else "?",
    }


def _domain_from_provider_description(description: str | None) -> str:
    """Le domain n'est plus dérivé d'un test `"code" in model_id` (règle
    figée, presque toujours fausse) : OpenRouter fournit déjà, pour chaque
    modèle, une description libre écrite par le fournisseur lui-même
    (spécialités réelles : code, raisonnement, vision, contexte long...).
    On la réutilise telle quelle (tronquée), gratuitement, sans appel LLM
    supplémentaire. Si le fournisseur n'a rien renseigné, on retombe sur la
    sentinelle "general" (voir _DEFAULT_DOMAIN) plutôt que d'inventer."""
    if not description:
        return _DEFAULT_DOMAIN
    cleaned = " ".join(description.strip().split())
    if not cleaned:
        return _DEFAULT_DOMAIN
    return cleaned[:_DOMAIN_MAX_LEN]


async def discover_openrouter() -> list[dict[str, Any]]:
    """Récupère le catalogue public OpenRouter et le convertit en entrées
    prêtes pour le Model Registry. Le pricing réel (prompt+completion par
    token) donne un coût normalisé bien plus fiable qu'une pure heuristique
    de nom — c'est la source à privilégier pour "chaque modèle existant"."""
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.get(OPENROUTER_MODELS_URL)
        resp.raise_for_status()
        data = resp.json()

    raw_models = data.get("data", [])
    if not raw_models:
        return []

    def _raw_prices(model: dict) -> tuple[float, float]:
        """Prix bruts (avant clamp), pour distinguer un modèle VRAIMENT
        gratuit (prix = 0 fourni tel quel) d'un modèle à prix VARIABLE
        (OpenRouter renvoie -1 pour ses méta-routeurs : "auto",
        "pareto-code", "fusion"... — la facturation réelle dépend du/des
        modèle(s) appelés en coulisses, connue seulement après coup)."""
        pricing = model.get("pricing") or {}
        try:
            return float(pricing.get("prompt") or 0), float(pricing.get("completion") or 0)
        except (TypeError, ValueError):
            return 0.0, 0.0

    def _is_variable_pricing(model: dict) -> bool:
        prompt_price, completion_price = _raw_prices(model)
        return prompt_price < 0 or completion_price < 0

    def _price_per_1k(model: dict) -> float:
        prompt_price, completion_price = _raw_prices(model)
        # Un prix négatif casse aussi le compteur Prometheus en aval
        # (ValueError: Counters can only be incremented by non-negative
        # amounts) si jamais on route vers ce modèle malgré tout — on le
        # ramène à 0 ICI seulement pour le calcul de coût normalisé, APRÈS
        # avoir capturé le signal "prix variable" via _is_variable_pricing.
        prompt_price = max(0.0, prompt_price)
        completion_price = max(0.0, completion_price)
        return (prompt_price + completion_price) / 2 * 1000

    prices = [_price_per_1k(m) for m in raw_models]
    max_price = max(prices) if prices and max(prices) > 0 else 1.0

    entries: list[dict[str, Any]] = []
    for model, price_1k in zip(raw_models, prices):
        model_id = model.get("id")
        if not model_id:
            continue

        # Méta-routeurs OpenRouter (auto, pareto-code, fusion, et tout
        # futur ajout du même type) : jamais enregistrés comme candidats
        # de routage. Leur "coût" affiché (0) n'est pas un vrai coût, c'est
        # une absence de tarif fixe — les traiter comme gratuits les rend
        # Pareto-dominants sur l'axe coût quel que soit l'objectif métier
        # choisi, ce qui neutralise le routage adaptatif (voir session du
        # 03/08/2026). Un méta-routeur délègue lui-même à un autre modèle :
        # ce n'est de toute façon pas "un modèle" que CE routeur doit
        # choisir directement.
        if _is_variable_pricing(model):
            logger.info(
                "discovery: '%s' exclu (prix variable côté OpenRouter — "
                "probable méta-routeur, pas un modèle facturable).", model_id,
            )
            continue

        name_profile = estimate_profile_from_name(model_id)

        cost_norm = 0.05  # défaut : modèle gratuit sur OpenRouter
        if price_1k > 0:
            cost_norm = min(0.98, math.log1p(price_1k * 1000) / math.log1p(max_price * 1000 + 1))

        context_length = model.get("context_length") or 0
        quality = float(name_profile["quality"])
        if context_length >= 128_000:
            quality = min(0.98, quality + 0.05)  # léger bonus, plafonné

        # `model_id` peut déjà commencer par "openrouter/" (cas des
        # méta-routeurs "openrouter/auto", "openrouter/pareto-code") : ne
        # pas préfixer une deuxième fois, sinon on obtient
        # "openrouter/openrouter/pareto-code" dans le Registre/l'UI.
        registry_name = model_id if model_id.startswith("openrouter/") else f"openrouter/{model_id}"

        entries.append(
            {
                "name": registry_name,
                "api_name": model_id,
                "endpoint_url": OPENROUTER_API_BASE,
                "domain": _domain_from_provider_description(model.get("description")),
                "size": name_profile["size"],
                "quality": round(quality, 3),
                "latency": name_profile["latency"],
                "cost": round(cost_norm, 3),
                "gpu_load_baseline": 0.1,  # hébergé par le fournisseur, pas notre GPU
                "cost_per_1k_usd": round(price_1k, 6),
                "avg_latency_s": round(2.5 - 2.0 * float(name_profile["latency"]), 2),
                "source": "openrouter",
            }
        )
    return entries


_DOMAIN_SYSTEM_PROMPT = (
    "Tu es un expert des modèles de langage (LLM) et de leurs fournisseurs. "
    "On te donne uniquement l'identifiant technique d'un modèle (pas de "
    "documentation). Réponds par UNE seule phrase courte (15 mots maximum), "
    "en français, décrivant sa spécialité la plus probable au vu de son nom "
    "(ex : \"génération et débogage de code informatique\", \"assistant "
    "généraliste polyvalent\", \"traduction et rédaction multilingue\", "
    "\"analyse de documents juridiques\", \"raisonnement mathématique\"). "
    "Si le nom ne donne aucun indice de spécialité, réponds exactement : "
    "assistant généraliste polyvalent. Ne réponds RIEN d'autre que cette "
    "phrase (pas de guillemets, pas de préambule)."
)


async def _infer_domain_via_llm(model_id: str) -> str:
    """Dernier recours quand le fournisseur ne renvoie aucune métadonnée
    (route OpenAI-compatible minimale, ex: Groq) : on demande au LLM de
    raisonnement déjà utilisé par les agents (core/reasoning_llm.py) de
    juger, à partir du seul nom, une courte spécialité probable. Toujours
    pas de règle fixe : c'est le LLM qui décide, pas un test de
    sous-chaîne. En cas d'échec (réseau, endpoint down, JSON...), on
    retombe sur la sentinelle "general" plutôt que de planter la
    découverte."""
    try:
        response = await ask_llm_text(
            system_prompt=_DOMAIN_SYSTEM_PROMPT,
            user_prompt=f"Identifiant du modèle : {model_id}",
            max_tokens=60,
            temperature=0.0,
        )
    except ReasoningError:
        logger.info("discovery: inférence LLM du domain échouée pour %s, repli 'general'", model_id)
        return _DEFAULT_DOMAIN

    cleaned = " ".join(response.strip().strip('"').split())
    return cleaned[:_DOMAIN_MAX_LEN] if cleaned else _DEFAULT_DOMAIN


async def _resolve_provider_domain(model_id: str, db: Session | None) -> str:
    """Réutilise le domain déjà en base s'il a été affiné (par une
    exécution précédente de ce même mécanisme LLM, ou via PATCH
    /models/{name}/domain) — le LLM n'est appelé qu'une fois par modèle,
    jamais recalculé. Sans base fournie (ex: script one-shot séparé), on
    infère systématiquement."""
    if db is not None:
        from core.database import ModelRegistryEntry  # import tardif : évite un cycle au chargement du module

        existing = db.get(ModelRegistryEntry, model_id)
        if existing is not None and existing.domain and existing.domain.strip().lower() != _DEFAULT_DOMAIN:
            return existing.domain
    return await _infer_domain_via_llm(model_id)


async def discover_openai_compatible_provider(db: Session | None = None) -> list[dict[str, Any]]:
    """Interroge GET {VLLM_BASE_URL}/models — le fournisseur OpenAI-compatible
    déjà configuré dans .env (vLLM auto-hébergé en local, ou Groq comme
    c'est le cas aujourd'hui). Aucune métadonnée de pricing/qualité n'est
    renvoyée par cette route standard : profils Q/L/C estimés par
    heuristique de nom, et domain inféré par LLM (voir _resolve_provider_domain)
    puisqu'il n'y a ici, contrairement à OpenRouter, aucune description
    fournisseur à réutiliser."""
    settings = get_settings()
    headers = {"Authorization": f"Bearer {settings.vllm_api_key}"} if settings.vllm_api_key else {}

    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(f"{settings.vllm_base_url}/models", headers=headers)
        resp.raise_for_status()
        data = resp.json()

    entries: list[dict[str, Any]] = []
    for model in data.get("data", []):
        model_id = model.get("id")
        if not model_id:
            continue
        entries: list[dict[str, Any]] = []
    for model in data.get("data", []):
        model_id = model.get("id")
        if not model_id:
            continue
        if any(p in model_id.lower() for p in _NON_CHAT_MODEL_PATTERNS):
            continue  # modèle audio/modération/TTS : pas un candidat de chat-completion
        profile = estimate_profile_from_name(model_id)
        profile = estimate_profile_from_name(model_id)
        domain = await _resolve_provider_domain(model_id, db)
        known_price = GROQ_KNOWN_PRICING_PER_1K_USD.get(model_id)
        entries.append(
            {
                "name": model_id,
                "api_name": model_id,
                "endpoint_url": settings.vllm_base_url,
                "domain": domain,
                "size": profile["size"],
                "quality": profile["quality"],
                "latency": profile["latency"],
                "cost": profile["cost"],
                "gpu_load_baseline": profile["gpu_load_baseline"],
                "cost_per_1k_usd": known_price if known_price is not None else 0.0008,
                "avg_latency_s": round(2.5 - 2.0 * float(profile["latency"]), 2),
                "source": "provider",
            }
        )
    return entries


async def discover_all(db: Session | None = None) -> dict[str, Any]:
    """Lance toutes les sources connues, sans qu'une source en panne
    (clé absente, réseau, provider hors service) ne bloque les autres.
    `db` est optionnel (passé par POST /models/discover) : quand fourni, il
    permet à discover_openai_compatible_provider() de réutiliser un domain
    déjà inféré plutôt que de rappeler le LLM à chaque découverte."""
    result: dict[str, Any] = {"models": [], "errors": {}}

    for source_name, coro in (
        ("openrouter", discover_openrouter()),
        ("provider", discover_openai_compatible_provider(db)),
    ):
        try:
            found = await coro
            result["models"].extend(found)
        except Exception as exc:  # noqa: BLE001 — une source en panne ne doit pas bloquer les autres
            result["errors"][source_name] = str(exc)

    return result