"""
Tests de la logique de pondération sémantique (core/semantic_memory.py).

On mocke `query_similar` pour ne PAS dépendre du téléchargement du modèle
d'embedding ONNX (réseau) ni d'un état ChromaDB persistant sur disque : ces
tests valident uniquement le calcul de moyenne pondérée par similarité et
la dégradation gracieuse en cas d'échec du store vectoriel.
"""
from __future__ import annotations

import core.semantic_memory as sm


def test_semantic_history_scores_weighted_average(monkeypatch):
    neighbors = [
        sm.SemanticNeighbor("deepseek-coder-6.7b", performance=0.90, similarity=0.9,
                             task_type="code", business_goal="quality", prompt_excerpt="a"),
        sm.SemanticNeighbor("deepseek-coder-6.7b", performance=0.60, similarity=0.3,
                             task_type="code", business_goal="quality", prompt_excerpt="b"),
        sm.SemanticNeighbor("llama-3-8b-instruct", performance=0.50, similarity=0.5,
                             task_type="general", business_goal="cost", prompt_excerpt="c"),
    ]
    monkeypatch.setattr(sm, "query_similar", lambda prompt, k=5: neighbors)

    scores = sm.semantic_history_scores(
        "corrige ce bug", ["deepseek-coder-6.7b", "llama-3-8b-instruct", "qwen-2.5-7b-instruct"]
    )

    # deepseek : (0.9*0.90 + 0.3*0.60) / (0.9+0.3) = 0.825
    assert scores["deepseek-coder-6.7b"] == 0.825
    assert scores["llama-3-8b-instruct"] == 0.5
    # aucun voisin pour qwen -> absent du dict (fallback EMA géré par l'appelant)
    assert "qwen-2.5-7b-instruct" not in scores


def test_semantic_history_scores_ignores_unknown_candidates(monkeypatch):
    neighbors = [
        sm.SemanticNeighbor("llama-3-8b-instruct", performance=0.7, similarity=0.8,
                             task_type="general", business_goal="cost", prompt_excerpt="x"),
    ]
    monkeypatch.setattr(sm, "query_similar", lambda prompt, k=5: neighbors)

    # llama n'est pas dans la liste des candidats de CETTE requête -> ignoré
    scores = sm.semantic_history_scores("résume ce texte", ["qwen-2.5-7b-instruct"])
    assert scores == {}


def test_semantic_history_scores_empty_when_no_neighbors(monkeypatch):
    monkeypatch.setattr(sm, "query_similar", lambda prompt, k=5: [])
    scores = sm.semantic_history_scores("prompt inédit", ["llama-3-8b-instruct"])
    assert scores == {}


def test_query_similar_degrades_gracefully_on_store_failure(monkeypatch):
    def _boom():
        raise RuntimeError("modèle d'embedding indisponible (pas de réseau)")

    monkeypatch.setattr(sm, "_get_collection", _boom)
    assert sm.query_similar("n'importe quoi") == []


def test_add_experience_never_raises_on_store_failure(monkeypatch):
    def _boom():
        raise RuntimeError("store indisponible")

    monkeypatch.setattr(sm, "_get_collection", _boom)
    # Ne doit pas lever d'exception : l'agent d'adaptation ne doit jamais
    # planter à cause d'un problème de mémoire sémantique (best-effort).
    sm.add_experience(1, "prompt", "code", "deepseek-coder-6.7b", 0.8, "quality")
