"""
Tests du Model Registry dynamique (section 5.3/6.5) et de l'historique H par
moyenne mobile EMA (section 5.5), sur une base SQLite en mémoire — aucune
connexion PostgreSQL réelle n'est nécessaire.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.config import MODEL_PROFILES, get_settings
from core.database import (
    Base,
    get_or_create_history,
    list_registry,
    register_model,
    seed_model_registry_if_empty,
    update_history_ema,
)
from core.scoring import h_weight


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


# ---------------------------------------------------------------------------
# Model Registry dynamique (section 5.3/6.5)
# ---------------------------------------------------------------------------

def test_seed_populates_registry_from_model_profiles(db_session):
    seed_model_registry_if_empty(db_session)
    names = {row.name for row in list_registry(db_session)}
    assert names == set(MODEL_PROFILES.keys())


def test_seed_is_idempotent(db_session):
    seed_model_registry_if_empty(db_session)
    seed_model_registry_if_empty(db_session)  # ne doit pas dupliquer
    assert len(list_registry(db_session)) == len(MODEL_PROFILES)


def test_register_new_model_appears_in_registry_without_code_change(db_session):
    """Section 6.5 : ajouter un modèle = juste l'enregistrer, rien d'autre."""
    seed_model_registry_if_empty(db_session)
    register_model(
        db_session,
        {
            "name": "mistral-7b-instruct",
            "api_name": "mistral-7b-instruct",
            "endpoint_url": None,
            "domain": "general",
            "size": "7B",
            "quality": 0.7,
            "latency": 0.7,
            "cost": 0.2,
            "gpu_load_baseline": 0.2,
            "cost_per_1k_usd": 0.0005,
            "avg_latency_s": 1.2,
            "availability": "online",
        },
    )
    names = {row.name for row in list_registry(db_session)}
    assert "mistral-7b-instruct" in names
    assert len(names) == len(MODEL_PROFILES) + 1


def test_register_model_can_update_existing_entry(db_session):
    seed_model_registry_if_empty(db_session)
    updated = register_model(
        db_session,
        {
            "name": "llama-3-8b-instruct",
            "api_name": "llama-3-8b-instruct",
            "endpoint_url": None,
            "domain": "general",
            "size": "8B",
            "quality": 0.99,  # valeur volontairement modifiée
            "latency": 0.5,
            "cost": 0.5,
            "gpu_load_baseline": 0.5,
            "cost_per_1k_usd": 0.001,
            "avg_latency_s": 1.0,
            "availability": "online",
        },
    )
    assert updated.quality == 0.99
    assert len(list_registry(db_session)) == len(MODEL_PROFILES)  # pas de doublon


# ---------------------------------------------------------------------------
# Historique H par moyenne mobile EMA (section 5.5)
# ---------------------------------------------------------------------------

def test_history_starts_at_neutral_seed_score(db_session):
    settings = get_settings()
    row = get_or_create_history(db_session, "qwen-2.5-7b-instruct", "code", settings.history_seed_score)
    assert row.score == settings.history_seed_score
    assert row.n_requests == 0


def test_ema_update_moves_score_toward_performance():
    """Score_nouveau = alpha * Score_ancien + (1 - alpha) * Performance (section 5.5)."""
    pass  # couvert plus bas via update_history_ema, gardé pour lisibilité de section


def test_update_history_ema_matches_formula(db_session):
    alpha = 0.8
    seed = 0.27
    updated = update_history_ema(
        db_session, "qwen-2.5-7b-instruct", "code", performance=0.9, alpha=alpha, seed_score=seed
    )
    expected = round(alpha * seed + (1 - alpha) * 0.9, 4)
    assert updated.score == expected
    assert updated.n_requests == 1

    # Un deuxième appel doit partir du nouveau score, pas du seed
    updated2 = update_history_ema(
        db_session, "qwen-2.5-7b-instruct", "code", performance=0.9, alpha=alpha, seed_score=seed
    )
    expected2 = round(alpha * expected + (1 - alpha) * 0.9, 4)
    assert updated2.score == expected2
    assert updated2.n_requests == 2


def test_history_is_isolated_per_task_type(db_session):
    """Le même modèle peut avoir un historique différent pour 'code' et 'resume'."""
    update_history_ema(db_session, "qwen-2.5-7b-instruct", "code", performance=0.9, alpha=0.8, seed_score=0.27)
    update_history_ema(db_session, "qwen-2.5-7b-instruct", "resume", performance=0.1, alpha=0.8, seed_score=0.27)

    code_row = get_or_create_history(db_session, "qwen-2.5-7b-instruct", "code", 0.27)
    resume_row = get_or_create_history(db_session, "qwen-2.5-7b-instruct", "resume", 0.27)
    assert code_row.score != resume_row.score


# ---------------------------------------------------------------------------
# Poids adaptatif de l'historique h_weight (section 2.4.a)
# ---------------------------------------------------------------------------

def test_h_weight_is_minimal_when_never_observed():
    settings = get_settings()
    assert h_weight(0) == pytest.approx(settings.h_weight_min)


def test_h_weight_reaches_max_after_ramp_requests():
    settings = get_settings()
    assert h_weight(settings.h_weight_ramp) == pytest.approx(settings.h_weight_max)
    assert h_weight(settings.h_weight_ramp * 10) == pytest.approx(settings.h_weight_max)


def test_h_weight_increases_monotonically_with_n_requests():
    values = [h_weight(n) for n in range(0, 10)]
    assert values == sorted(values)
