"""
Agent Adaptation - Met à jour la mémoire historique (EMA) et enregistre la décision.
"""
from __future__ import annotations

from typing import Any, Dict
from sqlalchemy.orm import Session

from core.config import get_backend_mode, get_settings
from core.database import record_decision, update_history_ema, get_db
from core.semantic_memory import add_experience
from agents.state import RouterState


def agent_adaptation(state: RouterState, db: Session | None = None) -> RouterState:
    """Nœud LangGraph final : met à jour l'historique H (EMA) et persiste
    la décision complète dans l'Experience Memory (PostgreSQL)."""
    settings = get_settings()
    
    close_session = False
    if db is None:
        db = next(get_db())
        close_session = True

    try:
        metrics = state.get("metrics", {
            "latency_ms": state.get("latency_ms", 0.0),
            "cost": state.get("cost_estimate", 0.0),
            "quality_estimate": 0.8
        })
        # BUG 4 (fix) : "llama-3.1-8b" n'existe dans aucune entrée réelle du
        # Model Registry (voir agents/agent_decision.py::_FALLBACK_MODEL,
        # même correctif appliqué là-bas). Aligné sur le nom de bootstrap
        # garanti par core.database.seed_model_registry_if_empty.
        model = state.get("selected_model") or state.get("chosen_model") or "llama-3-8b-instruct"
        task_type = state.get("domain") or state.get("task_type") or "general"

        performance = state.get("global_utility_score", metrics.get("quality_estimate", 0.8))

        # 1. Mise à jour de l'historique EMA
        updated_history = update_history_ema(
            db,
            model_name=model,
            task_type=task_type,
            performance=performance,
            alpha=settings.adaptation_alpha,
            seed_score=settings.history_seed_score,
        )

        # 2. Enregistrement de la décision
        scores_map = state.get("scores", {})
        chosen_score = scores_map.get(model, 0.0) if isinstance(scores_map, dict) else 0.0

        decision_row = record_decision(
            db,
            {
                "task_type": task_type,
                "business_goal": state.get("business_objective") or state.get("business_goal") or "balanced",
                "chosen_model": model,
                "score": chosen_score,
                "latency_ms": metrics.get("latency_ms", 0.0),
                "cost": metrics.get("cost", 0.0),
                "quality_estimate": metrics.get("quality_estimate", 0.8),
                "quality_source": metrics.get("quality_source"),
                "reasoning": state.get("routing_reason") or state.get("decision_reasoning"),
                "decision_source": state.get("decision_source"),
                "global_utility_score": state.get("global_utility_score"),
                "verdict": state.get("verdict"),
                "semantic_neighbors": state.get("semantic_neighbors") or None,
                # BUG 2 (fix) : on persiste le vrai prompt/réponse de la
                # requête pour que /decisions/{id}/replay (bouton "Replay"
                # du dashboard) puisse afficher/rejouer la vraie requête
                # au lieu d'un texte factice.
                "prompt": state.get("query") or state.get("prompt"),
                "response": state.get("response"),
                "backend_mode": get_backend_mode(),
            },
        )

        # 3. RAG Sémantique
        add_experience(
            decision_id=getattr(decision_row, "id", 1),
            prompt=state.get("query") or state.get("prompt") or "",
            task_type=task_type,
            model_name=model,
            performance=performance,
            business_goal=state.get("business_objective") or state.get("business_goal") or "balanced",
        )

        adaptation_note = (
            f"Historique mis à jour (EMA, alpha={settings.adaptation_alpha}) pour "
            f"'{model}'/'{task_type}' : {getattr(updated_history, 'score', 'OK')} "
            f"(n={getattr(updated_history, 'n_requests', 1)} requêtes traitées)."
        )

        return {
            **state,
            "adaptation_applied": True,
            "adaptation_note": adaptation_note,
        }

    finally:
        if close_session and db:
            db.close()