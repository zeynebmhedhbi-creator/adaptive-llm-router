"""
Agent Evaluation (section 6.2/6.3 du document de conception)

Rôle : juger si la décision de routage était optimale. Ne se contente pas
d'un verdict binaire arbitraire : calcule un Global Utility Score qui combine
qualité, coût et latence mesurés par l'Agent Monitoring, puis compare cette
valeur au score historique ACTUEL du modèle choisi (baseline, avant mise à
jour par l'Agent Adaptation) pour décider "optimal" vs "sous-optimal".

C'est cette valeur (`global_utility_score`) qui constitue la "Performance"
utilisée par la politique d'apprentissage (section 5.5) :
    Score_nouveau = ALPHA * Score_ancien + (1 - ALPHA) * Performance
"""
from __future__ import annotations
from typing import Dict, Any

from agents.state import RouterState
from core.config import get_settings

# Borne de normalisation du coût. Le plafond de latence n'est plus codé en
# dur ici : voir Settings.latency_norm_ceiling_ms (core/config.py), lu
# dynamiquement à chaque appel pour rester configurable via .env sans
# redéploiement du code.
COST_NORM_CEILING_USD = 0.01


def _normalize(value: float, ceiling: float) -> float:
    if ceiling <= 0:
        return 0.0
    return max(0.0, min(1.0, value / ceiling))


def compute_global_utility_score(
    quality: float,
    cost: float,
    latency_ms: float,
    business_objective: str = "balanced",
) -> dict:
    """Global Utility Score (section 6.3) : combine qualité, coût et latence
    mesurés en une seule valeur, comparable au score historique H.
    Les poids s'adaptent désormais dynamiquement à l'objectif métier.

    Renvoie un dict avec le score final ET ses composants bruts
    (quality, cost_norm, latency_norm, score_before_clamp) — utile pour
    debug/transparence (ex: exposer côté dashboard pourquoi un score
    donné est bas), plutôt que de devoir deviner/recalculer à la main.
    """
    settings = get_settings()
    cost_norm = _normalize(cost, COST_NORM_CEILING_USD)
    latency_norm = _normalize(latency_ms, settings.latency_norm_ceiling_ms)

    # Poids dynamiques du Global Utility Score selon l'objectif détecté
    if business_objective == "cost":
        w_qual, w_cost, w_lat = 0.40, 0.45, 0.10
    elif business_objective in ("latency", "speed"):
        w_qual, w_cost, w_lat = 0.35, 0.10, 0.50
    elif business_objective == "quality":
        w_qual, w_cost, w_lat = 0.70, 0.10, 0.10
    else:  # balanced
        w_qual, w_cost, w_lat = 0.60, 0.20, 0.10

    raw_score = w_qual * quality - w_cost * cost_norm - w_lat * latency_norm

    return {
        "score": round(max(0.0, raw_score), 4),
        "raw_score_before_clamp": round(raw_score, 4),
        "quality": round(quality, 4),
        "cost_norm": round(cost_norm, 4),
        "latency_norm": round(latency_norm, 4),
        "weights": {"quality": w_qual, "cost": w_cost, "latency": w_lat},
    }


def evaluation_node(state: RouterState) -> Dict[str, Any]:
    """Nœud LangGraph : lit `metrics` et `history_before` (score H du modèle
    choisi AVANT mise à jour, capturé par l'Agent Décision), écrit
    `global_utility_score` et `verdict` ("optimal" | "sous-optimal")."""

    settings = get_settings()

    # Récupération des métriques (avec fallback pour éviter les crashs si vides)
    metrics = state.get("metrics", {})
    quality = metrics.get("quality_estimate", 0.8)
    cost = metrics.get("cost", 0.0)
    latency_ms = metrics.get("latency_ms", 500.0)

    # Baseline harmonisée : source UNIQUE (settings.history_seed_score),
    # au lieu d'un 0.27 codé en dur ici et d'un 0.5 codé en dur à 3
    # endroits différents dans agents/agent_decision.py — les deux
    # constantes désignaient la même notion ("score de départ neutre pour
    # un modèle jamais observé") mais divergeaient, ce qui pouvait faire
    # basculer le verdict "optimal"/"sous-optimal" de façon incohérente
    # selon le chemin de code emprunté.
    baseline = state.get("history_before", settings.history_seed_score)
    business_objective = state.get("business_objective") or state.get("business_goal") or "balanced"

    gus_detail = compute_global_utility_score(
        quality=quality,
        cost=cost,
        latency_ms=latency_ms,
        business_objective=business_objective,
    )
    gus = gus_detail["score"]

    verdict = "optimal" if gus >= baseline else "sous-optimal"

    return {
        "global_utility_score": gus,
        "global_utility_detail": gus_detail,
        "verdict": verdict,
    }

# Alias pour compatibilité si graph.py utilise l'ancien nom de fonction
agent_evaluation = evaluation_node