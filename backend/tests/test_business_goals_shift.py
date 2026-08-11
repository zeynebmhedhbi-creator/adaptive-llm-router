"""
Reproduit la démo de la slide 29 : "Malgré un historique déjà favorable à
qwen, le système bascule dès la requête suivante" quand l'objectif métier
passe de "cost" à "quality".

Scénario :
  1. On simule 15 requêtes passées où qwen a été choisi 14 fois sur 15
     sous l'objectif "cost" (historique H favorable à qwen).
  2. AVANT : avec business_goal="cost", qwen doit rester le choix — cohérent
     avec l'historique et l'objectif.
  3. Changement d'objectif métier : business_goal="quality".
  4. APRÈS : sur les 15 requêtes suivantes, deepseek doit être choisi 14 fois
     sur 15 — le système bascule malgré l'historique favorable à qwen.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from core.database import Base, get_history_score, record_decision
from core.scoring import rank_candidates

MODELS = ["llama-3-8b-instruct", "qwen-2.5-7b-instruct", "deepseek-coder-6.7b"]
TASK_TYPE = "general"


def make_test_session():
    """Base SQLite en mémoire, indépendante de la config PostgreSQL réelle."""
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    return Session()


def seed_history_favoring_qwen(db, n_requests: int = 15, qwen_hits: int = 14) -> None:
    """Insère un historique de décisions où qwen a été choisi `qwen_hits` fois
    sur `n_requests`, sous l'objectif métier 'cost', avec une bonne
    performance mesurée (coût faible, qualité correcte) à chaque fois."""
    for i in range(n_requests):
        chosen = "qwen-2.5-7b-instruct" if i < qwen_hits else "llama-3-8b-instruct"
        record_decision(
            db,
            {
                "task_type": TASK_TYPE,
                "business_goal": "cost",
                "chosen_model": chosen,
                "score": 0.6,
                "latency_ms": 400.0,
                "cost": 0.0006,
                # historique de qualité favorable pour construire un H élevé
                "quality_estimate": 0.85 if chosen == "qwen-2.5-7b-instruct" else 0.5,
            },
        )


def get_history_scores(db) -> dict[str, float]:
    return {model: get_history_score(db, model, TASK_TYPE) for model in MODELS}


def test_before_shift_cost_goal_keeps_qwen_favored_by_history():
    db = make_test_session()
    seed_history_favoring_qwen(db, n_requests=15, qwen_hits=14)

    history_scores = get_history_scores(db)
    # L'historique doit bien favoriser qwen (H élevé) avant tout changement
    assert history_scores["qwen-2.5-7b-instruct"] > history_scores["llama-3-8b-instruct"]

    ranked = rank_candidates(MODELS, business_goal="cost", history_scores=history_scores)
    assert ranked[0].model_name == "qwen-2.5-7b-instruct"


def test_business_goal_shift_flips_decision_to_deepseek():
    """Le cœur de la slide 29 : même historique, seul l'objectif métier change."""
    db = make_test_session()
    seed_history_favoring_qwen(db, n_requests=15, qwen_hits=14)
    history_scores = get_history_scores(db)

    # AVANT : objectif "cost" -> qwen gagne (cohérent avec l'historique + l'objectif)
    ranked_before = rank_candidates(MODELS, business_goal="cost", history_scores=history_scores)
    assert ranked_before[0].model_name == "qwen-2.5-7b-instruct"

    # Changement d'objectif métier : cost -> quality (slide 29)
    ranked_after = rank_candidates(MODELS, business_goal="quality", history_scores=history_scores)

    # APRÈS : deepseek doit désormais l'emporter, malgré un historique qui
    # favorise toujours qwen (l'historique n'a pas changé entre les deux appels)
    assert ranked_after[0].model_name == "deepseek-coder-6.7b"
    assert ranked_after[0].model_name != ranked_before[0].model_name


def test_deepseek_wins_14_out_of_15_requests_after_shift():
    """Simule 15 requêtes après la bascule et vérifie que deepseek est choisi
    au moins 14 fois sur 15, comme annoncé sur la slide 29."""
    db = make_test_session()
    seed_history_favoring_qwen(db, n_requests=15, qwen_hits=14)
    history_scores = get_history_scores(db)

    deepseek_count = 0
    n_requests_after_shift = 15
    for _ in range(n_requests_after_shift):
        ranked = rank_candidates(MODELS, business_goal="quality", history_scores=history_scores)
        if ranked[0].model_name == "deepseek-coder-6.7b":
            deepseek_count += 1

    assert deepseek_count >= 14
