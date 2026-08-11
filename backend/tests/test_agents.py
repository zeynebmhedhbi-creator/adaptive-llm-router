"""
Teste Agent Analyse et Agent Décision de façon isolée, sans appeler vLLM ni
PostgreSQL (l'Agent Décision utilise un historique neutre quand `db=None`).

NB : agent_analyse et agent_decision font maintenant un appel LLM de
raisonnement (core/reasoning_llm.py) et ne sont donc plus de simples
fonctions synchrones — elles sont `async def` et doivent être awaited.
Sans réseau/clé API valide (cas des tests), l'appel LLM échoue et chaque
agent retombe automatiquement sur son filet de sécurité déterministe
(mots-clés / formule pondérée) : les tests restent donc valables offline.

agent_decision tire aussi, avec probabilité EXPLORATION_EPSILON (section
5.7/2.4.b), un modèle au hasard plutôt que le meilleur score — les tests qui
vérifient "le modèle choisi = le meilleur score formule" désactivent cette
exploration (EXPLORATION_EPSILON=0) pour rester déterministes ; un test
dédié vérifie le comportement d'exploration avec EXPLORATION_EPSILON=1.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.agent_analyse import agent_analyse, classify_task
from agents.agent_decision import agent_decision
from core.config import MODEL_PROFILES, get_settings

# NB: asyncio_mode = auto (voir pytest.ini) détecte automatiquement les
# tests `async def` ci-dessous, pas besoin de marker explicite.


@pytest.fixture
def no_exploration(monkeypatch):
    """Force EXPLORATION_EPSILON=0 pour un test déterministe (pas de tirage
    aléatoire epsilon-greedy, section 5.7/2.4.b)."""
    monkeypatch.setenv("EXPLORATION_EPSILON", "0")
    get_settings.cache_clear()
    yield
    monkeypatch.delenv("EXPLORATION_EPSILON", raising=False)
    get_settings.cache_clear()


@pytest.fixture
def always_explore(monkeypatch):
    """Force EXPLORATION_EPSILON=1 : chaque décision devient un tirage
    d'exploration, pour tester ce mécanisme isolément."""
    monkeypatch.setenv("EXPLORATION_EPSILON", "1")
    get_settings.cache_clear()
    yield
    monkeypatch.delenv("EXPLORATION_EPSILON", raising=False)
    get_settings.cache_clear()


def test_classify_task_detects_code():
    assert classify_task("Peux-tu corriger ce bug dans mon script Python ?") == "code"


def test_classify_task_detects_traduction():
    assert classify_task("Traduis ce texte en anglais") == "traduction"


def test_classify_task_detects_resume():
    assert classify_task("Fais-moi un résumé de ce document") == "resume"


def test_classify_task_falls_back_to_general():
    assert classify_task("Quelle est la capitale de la France ?") == "general"


async def test_agent_analyse_populates_state():
    state = {"prompt": "Explique ce code Python", "business_goal": "balanced"}
    result = await agent_analyse(state)

    assert result["task_type"] == "code"
    assert set(result["candidate_models"]) == set(MODEL_PROFILES.keys())
    # Le state d'origine n'est pas perdu
    assert result["prompt"] == state["prompt"]


async def test_agent_decision_filters_to_specialized_models_for_code(no_exploration):
    """task_type='code' doit restreindre les candidats aux modèles 'coder' :
    l'objectif métier départage ENTRE eux, au lieu d'un simple bonus dilué
    par les poids sur l'ensemble des modèles."""
    state = {
        "prompt": "Explique ce code Python",
        "business_goal": "balanced",
        "task_type": "code",
        "candidate_models": list(MODEL_PROFILES.keys()),
    }
    result = await agent_decision(state, db=None)

    assert set(result["scores"].keys()) == {"deepseek-coder-6.7b"}
    assert result["chosen_model"] == "deepseek-coder-6.7b"


async def test_agent_decision_falls_back_to_all_models_when_no_specialized_match(no_exploration):
    """Si aucun candidat ne correspond au task_type détecté, on ne doit
    jamais réduire la liste à un ensemble vide — repli sur tous les
    candidats fournis."""
    state = {
        "prompt": "Traduis ce texte",
        "business_goal": "balanced",
        "task_type": "traduction",  # aucun modèle "translat"/"multiling" dans MODEL_PROFILES
        "candidate_models": list(MODEL_PROFILES.keys()),
    }
    result = await agent_decision(state, db=None)

    assert set(result["scores"].keys()) == set(MODEL_PROFILES.keys())


async def test_agent_decision_without_db_uses_neutral_history(no_exploration):
    state = {
        "prompt": "Explique-moi ce sujet",
        "business_goal": "balanced",
        "task_type": "general",
        "candidate_models": list(MODEL_PROFILES.keys()),
    }
    result = await agent_decision(state, db=None)

    assert result["chosen_model"] in MODEL_PROFILES
    assert set(result["scores"].keys()) == set(MODEL_PROFILES.keys())
    assert len(result["score_breakdown"]) == len(MODEL_PROFILES)
    assert result["decision_source"] in ("llm", "formula_fallback")

    # Le modèle choisi doit être celui qui a le score le plus élevé
    best_model = max(result["scores"], key=result["scores"].get)
    assert result["chosen_model"] == best_model


async def test_agent_decision_business_goal_changes_scores(no_exploration):
    state_base = {
        "prompt": "Explique ce code Python",
        "task_type": "code",
        "candidate_models": list(MODEL_PROFILES.keys()),
    }

    result_cost = await agent_decision({**state_base, "business_goal": "cost"}, db=None)
    result_quality = await agent_decision({**state_base, "business_goal": "quality"}, db=None)

    # Les scores doivent différer entre deux objectifs métier différents
    assert result_cost["scores"] != result_quality["scores"]


async def test_agent_decision_exploration_picks_a_candidate_at_random(always_explore):
    """Avec EXPLORATION_EPSILON=1, chaque décision est un tirage d'exploration
    (section 5.7) : le modèle choisi reste un candidat valide, mais la source
    de décision doit être explicitement "exploration", pas "llm"/"formula"."""
    state = {
        "prompt": "Explique ce code Python",
        "business_goal": "balanced",
        "task_type": "code",
        "candidate_models": list(MODEL_PROFILES.keys()),
    }
    result = await agent_decision(state, db=None)

    assert result["decision_source"] == "exploration"
    assert result["chosen_model"] in MODEL_PROFILES