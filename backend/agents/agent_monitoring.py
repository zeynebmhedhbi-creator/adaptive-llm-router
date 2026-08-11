"""
Agent Monitoring (slide 16, 3e fonction : "Observer les performances")

Mesure latence réelle et coût, puis expose ces métriques à Prometheus
(endpoint /metrics de FastAPI, voir main.py).
"""
from __future__ import annotations

import random
from typing import Dict, Any

from prometheus_client import Counter, Histogram, Summary
from sqlalchemy.orm import Session

from agents.state import RouterState
from core.config import get_settings
from core.reasoning_llm import ReasoningError, ask_llm_json

QUALITY_JUDGE_SYSTEM_PROMPT = """Tu es un juge impartial qui évalue la
qualité d'une réponse générée par un LLM, par rapport à la question posée.
Note uniquement la pertinence et la justesse de la réponse (pas sa longueur,
pas son style). Réponds avec un JSON {"score": <nombre entre 0.0 et 1.0>,
"reason": "<justification en une phrase>"}."""


async def _judge_quality(prompt: str, response_text: str) -> tuple[float, str] | None:
    if not response_text.strip():
        return None
    user_prompt = (
        f"Question posée :\n{prompt[:1500]}\n\n"
        f"Réponse générée à évaluer :\n{response_text[:2000]}"
    )
    try:
        result = await ask_llm_json(QUALITY_JUDGE_SYSTEM_PROMPT, user_prompt, max_tokens=120)
        score = float(result.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        return score, str(result.get("reason", ""))[:300]
    except (ReasoningError, TypeError, ValueError, KeyError):
        return None

ROUTING_REQUESTS_TOTAL = Counter(
    "routing_requests_total",
    "Nombre total de requêtes routées",
    ["model", "task_type", "business_goal"],
)

ROUTING_LATENCY_SECONDS = Histogram(
    "routing_latency_seconds",
    "Latence de bout en bout observée par requête",
    ["model"],
)

ROUTING_ESTIMATED_COST = Counter(
    "routing_estimated_cost_total",
    "Coût estimé cumulé par modèle (unité arbitraire, proportionnelle aux tokens)",
    ["model"],
)

# AJOUT : compteur de tokens par modèle. Nécessaire pour le panel Grafana
# "Débit de tokens par modèle" (rate(routing_tokens_total[5m]) by (model)),
# qui affichait "No data" car cette métrique n'était jamais exposée.
ROUTING_TOKENS_TOTAL = Counter(
    "routing_tokens_total",
    "Nombre total de tokens consommés par modèle",
    ["model"],
)

ROUTING_ERRORS_TOTAL = Counter(
    "routing_errors_total",
    "Nombre total d'erreurs de routage/exécution par modèle",
    ["model", "error_type", "provider"],
)

# AJOUT : qualité estimée par modèle. Nécessaire pour le panel Grafana
# "Qualité estimée moyenne par modèle", qui affichait "No data".
# CORRECTIF : la query Grafana (vue via "JSON" du panel) attend
#   sum(rate(routing_quality_estimate_sum{provider=~"$provider"}[5m])) by (model)
#   / sum(rate(routing_quality_estimate_count{...}[5m])) by (model)
# c'est-à-dire les suffixes _sum/_count générés par un type Summary (ou
# Histogram), pas par un Gauge (qui n'expose qu'une valeur brute sans ces
# suffixes). Le label "provider" est aussi requis car le filtre global
# "Fournisseur" du dashboard l'injecte dans toutes les queries.
ROUTING_QUALITY_ESTIMATE = Summary(
    "routing_quality_estimate",
    "Qualité estimée (0.0 à 1.0) par modèle",
    ["model", "quality_source", "provider"],
)

COST_PER_1K_TOKENS = {
    "llama-3-8b-instruct": 0.0008,
    "qwen-2.5-7b-instruct": 0.0006,
    "deepseek-coder-6.7b": 0.0020,
}


def estimate_cost(model_name: str, total_tokens: int, db: Session | None = None) -> float:
    price = COST_PER_1K_TOKENS.get(model_name, 0.001)
    if db is not None:
        try:
            from core.database import ModelRegistryEntry
            row = db.get(ModelRegistryEntry, model_name)
            if row is not None and hasattr(row, "cost_per_1k_usd"):
                price = row.cost_per_1k_usd
        except ImportError:
            pass
    # Filet de sécurité : un prix négatif en base (donnée mal importée,
    # pricing "-1" d'OpenRouter pour les modèles "auto"...) ne doit jamais
    # produire un coût négatif, sinon le Counter Prometheus en aval plante
    # (ValueError: Counters can only be incremented by non-negative amounts).
    price = max(0.0, price or 0.0)
    return round((total_tokens / 1000) * price, 6)


async def monitoring_node(state: RouterState, exec_result: dict, db: Session | None = None) -> Dict[str, Any]:
    model = state.get("chosen_model") or state.get("selected_model") or "unknown"
    task_type = state.get("task_type", "general")
    business_goal = state.get("business_goal") or state.get("business_objective") or "balanced"
    provider = state.get("provider") or "unknown"

    latency_ms = exec_result.get("latency_ms", 0.0)
    # BUG (fix, crash 500) : dict.get(key, default) n'utilise le défaut que
    # si la clé est ABSENTE, pas si sa valeur vaut explicitement None — un
    # exec_result["text"] = None serait passé tel quel. On force donc une
    # chaîne vide comme filet de sécurité, en plus du correctif à la source
    # dans core/vllm_client.py.
    response_text = exec_result.get("text") or ""

    # AJOUT : nombre de tokens de cette requête, utilisé plus bas pour
    # incrémenter ROUTING_TOKENS_TOTAL. Reste à 0 pour les images (pas de
    # notion de tokens sur un data URI).
    total_tokens = 0

    if exec_result.get("is_image"):
        # Génération d'image : pas de tokens, coût = prix forfaitaire par
        # image (registre), pas de proxy longueur de texte (n'a aucun
        # sens sur un data URI) ni de juge LLM (juge de texte).
        cost = round(exec_result.get("image_cost_usd", 0.04), 6)
        quality_estimate = 0.75  # valeur neutre, pas encore de juge visuel
        quality_source = "image_flat_estimate"
        quality_judge_reason = None
    else:
        total_tokens = exec_result.get("usage", {}).get("total_tokens", 0)
        cost = estimate_cost(model, total_tokens, db=db)
        quality_estimate = min(1.0, len(response_text.strip()) / 500) if response_text else 0.0
        quality_source = "length_proxy"
        quality_judge_reason = None

        prompt_text = state.get("prompt") or state.get("query") or ""
        settings = get_settings()
        if settings.quality_judge_enabled and response_text and random.random() < settings.quality_judge_sample_rate:
            judged = await _judge_quality(prompt_text, response_text)
            if judged is not None:
                quality_estimate, quality_judge_reason = judged
                quality_source = "llm_judge"

    ROUTING_REQUESTS_TOTAL.labels(model=model, task_type=task_type, business_goal=business_goal).inc()
    ROUTING_LATENCY_SECONDS.labels(model=model).observe(latency_ms / 1000)
    ROUTING_ESTIMATED_COST.labels(model=model).inc(cost)
    if total_tokens:
        ROUTING_TOKENS_TOTAL.labels(model=model).inc(total_tokens)
    ROUTING_QUALITY_ESTIMATE.labels(
        model=model, quality_source=quality_source, provider=provider
    ).observe(quality_estimate)

    return {
        "response": response_text,
        "metrics": {
            "latency_ms": latency_ms,
            "cost": cost,
            "quality_estimate": round(quality_estimate, 4),
            "quality_source": quality_source,
            "quality_judge_reason": quality_judge_reason,
        },
    }

agent_monitoring = monitoring_node