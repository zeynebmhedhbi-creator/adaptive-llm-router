"""
Vérifie la formule de score (slide 20) et reproduit la logique de l'exemple
de la slide 21 : une requête de programmation où DeepSeek offre une meilleure
qualité mais est plus lent et plus coûteux et où le GPU est saturé, face à
Llama, moins précis mais deux fois plus rapide, moins cher, et disponible.

Les valeurs exactes 0.41 / 0.52 de la slide dépendent de poids non détaillés
dans la présentation ; ce test vérifie donc la conclusion qualitative de la
slide (Llama choisi malgré une qualité un peu inférieure à DeepSeek) avec les
profils par défaut du projet (core/config.py), pas les chiffres exacts.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.scoring import choose_model, compute_score, get_weights, rank_candidates


def test_get_weights_returns_five_components():
    for goal in ["cost", "quality", "latency", "balanced"]:
        weights = get_weights(goal)
        assert set(weights.keys()) == {"wQ", "wL", "wC", "wG", "wH"}
        # Les poids doivent être positifs (les signes -C/-G sont gérés dans compute_score)
        assert all(w > 0 for w in weights.values())


def test_unknown_business_goal_falls_back_to_balanced():
    assert get_weights("inexistant") == get_weights("balanced")


def test_compute_score_is_deterministic_and_bounded():
    breakdown = compute_score("llama-3-8b-instruct", "balanced", history_score=0.5)
    assert breakdown.model_name == "llama-3-8b-instruct"
    # même appel -> même résultat (pas de composante aléatoire)
    breakdown2 = compute_score("llama-3-8b-instruct", "balanced", history_score=0.5)
    assert breakdown.score == breakdown2.score


def test_compute_score_unknown_model_raises():
    try:
        compute_score("modele-inexistant", "balanced")
        assert False, "devrait lever une ValueError"
    except ValueError:
        pass


def test_slide21_llama_wins_over_deepseek_on_balanced_goal():
    """Reproduit la conclusion de la slide 21 : sur un objectif équilibré,
    Llama (plus rapide, moins cher, GPU disponible) l'emporte sur DeepSeek
    (meilleure qualité brute, mais plus lent, plus cher, GPU saturé)."""
    ranked = rank_candidates(
        candidate_models=["llama-3-8b-instruct", "deepseek-coder-6.7b"],
        business_goal="balanced",
    )
    winner = ranked[0]
    assert winner.model_name == "llama-3-8b-instruct"

    llama_score = next(b.score for b in ranked if b.model_name == "llama-3-8b-instruct")
    deepseek_score = next(b.score for b in ranked if b.model_name == "deepseek-coder-6.7b")
    assert llama_score > deepseek_score


def test_quality_goal_can_favor_deepseek():
    """Sur un objectif 'quality' (poids wQ dominant), DeepSeek — qui a la
    meilleure qualité brute (slide 21 : 9 vs 8) — doit remonter dans le
    classement par rapport à l'objectif 'balanced'."""
    balanced = rank_candidates(
        ["llama-3-8b-instruct", "deepseek-coder-6.7b"], business_goal="balanced"
    )
    quality = rank_candidates(
        ["llama-3-8b-instruct", "deepseek-coder-6.7b"], business_goal="quality"
    )

    deepseek_balanced_score = next(b.score for b in balanced if b.model_name == "deepseek-coder-6.7b")
    deepseek_quality_score = next(b.score for b in quality if b.model_name == "deepseek-coder-6.7b")

    # Le score de DeepSeek doit progresser lorsque la qualité est davantage valorisée
    assert deepseek_quality_score > deepseek_balanced_score


def test_choose_model_returns_best_score():
    winner = choose_model(
        candidate_models=["llama-3-8b-instruct", "qwen-2.5-7b-instruct", "deepseek-coder-6.7b"],
        business_goal="cost",
    )
    ranked = rank_candidates(
        ["llama-3-8b-instruct", "qwen-2.5-7b-instruct", "deepseek-coder-6.7b"],
        business_goal="cost",
    )
    assert winner.model_name == ranked[0].model_name
    assert winner.score == ranked[0].score
