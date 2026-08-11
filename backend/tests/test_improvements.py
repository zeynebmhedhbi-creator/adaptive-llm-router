"""
Tests des améliorations ajoutées :
  1. Métriques natives vLLM pour gpu_load (core/live_load.py)
  2. Health-check avec horodatage/latence (core/health.py, GET /health/vllm)
  3. Juge de qualité LLM échantillonné (agents/agent_monitoring.py)
  4. Feedback humain explicite 👍/👎 (POST /decisions/{id}/feedback)

Tous ces tests tournent hors-ligne (aucun réseau, aucune vraie base
PostgreSQL) — mêmes conventions que test_agents.py / test_registry_and_history.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core import live_load
from core.database import Base, get_decision, record_decision, record_feedback, update_history_ema
from core.config import get_settings


@pytest.fixture
def db_session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    yield session
    session.close()


@pytest.fixture(autouse=True)
def _reset_live_load_state():
    """Le module live_load garde un état global (compteur + cache) — on le
    réinitialise avant/après chaque test pour éviter toute fuite entre tests."""
    live_load._active.clear()
    live_load._native_cache.clear()
    yield
    live_load._active.clear()
    live_load._native_cache.clear()


# ---------------------------------------------------------------------------
# 1. Métriques natives vLLM (core/live_load.py)
# ---------------------------------------------------------------------------

def test_parse_metric_reads_simple_value():
    text = "vllm:num_requests_running 3.0\nvllm:num_requests_waiting 1.0\n"
    assert live_load._parse_metric(text, "vllm:num_requests_running") == 3.0
    assert live_load._parse_metric(text, "vllm:num_requests_waiting") == 1.0


def test_parse_metric_reads_value_with_labels():
    text = 'vllm:num_requests_running{model_name="qwen-2.5-7b-instruct"} 2.0\n'
    assert live_load._parse_metric(text, "vllm:num_requests_running") == 2.0


def test_parse_metric_sums_multiple_label_lines():
    text = (
        'vllm:num_requests_running{model_name="a"} 2.0\n'
        'vllm:num_requests_running{model_name="b"} 3.0\n'
    )
    assert live_load._parse_metric(text, "vllm:num_requests_running") == 5.0


def test_parse_metric_returns_none_when_absent():
    text = "some_other_metric 1.0\n"
    assert live_load._parse_metric(text, "vllm:num_requests_running") is None


def test_current_gpu_load_falls_back_to_internal_counter_without_native_cache():
    """Sans métriques natives en cache (cas Groq/OpenRouter), current_gpu_load
    doit retomber sur le compteur interne — comportement d'avant l'amélioration,
    conservé intégralement en repli."""
    settings = get_settings()
    for _ in range(settings.max_concurrent_per_model):
        live_load._active["qwen-2.5-7b-instruct"] += 1
    assert live_load.current_gpu_load("qwen-2.5-7b-instruct") == 1.0


def test_current_gpu_load_uses_native_cache_when_available():
    """Si une valeur native fraîche est en cache, elle prend le pas sur le
    compteur interne, même si celui-ci indique une charge différente."""
    import time

    live_load._active["deepseek-coder-6.7b"] = 0  # compteur interne à 0
    live_load._native_cache["deepseek-coder-6.7b"] = (0.75, time.monotonic())
    assert live_load.current_gpu_load("deepseek-coder-6.7b") == 0.75


def test_current_gpu_load_ignores_stale_native_cache():
    """Une valeur native périmée (au-delà de 4x la fenêtre de cache) ne doit
    plus être utilisée — repli sur le compteur interne."""
    settings = get_settings()
    stale_timestamp = -10_000  # très ancien par rapport à time.monotonic()
    live_load._native_cache["llama-3-8b-instruct"] = (0.9, stale_timestamp)
    live_load._active["llama-3-8b-instruct"] = 0
    assert live_load.current_gpu_load("llama-3-8b-instruct") == 0.0


@pytest.mark.asyncio
async def test_fetch_native_load_returns_none_on_unreachable_host():
    """Un fournisseur non-vLLM (ou une URL injoignable) doit renvoyer None
    plutôt que de lever une exception — c'est ce qui garantit le repli
    silencieux sur le compteur interne."""
    value = await live_load._fetch_native_load(
        "unreachable-model", "http://127.0.0.1:1/v1"  # port fermé par construction
    )
    assert value is None


@pytest.mark.asyncio
async def test_refresh_native_load_noop_when_disabled(monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "use_vllm_native_metrics", False)
    await live_load.refresh_native_load("qwen-2.5-7b-instruct", "http://127.0.0.1:1/v1")
    assert "qwen-2.5-7b-instruct" not in live_load._native_cache


# ---------------------------------------------------------------------------
# 2. Compteurs acquire/release (comportement pré-existant, non-régression)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_acquire_release_are_balanced():
    await live_load.acquire("llama-3-8b-instruct")
    await live_load.acquire("llama-3-8b-instruct")
    assert live_load.snapshot()["llama-3-8b-instruct"] == 2
    await live_load.release("llama-3-8b-instruct")
    assert live_load.snapshot()["llama-3-8b-instruct"] == 1
    await live_load.release("llama-3-8b-instruct")
    assert live_load.snapshot()["llama-3-8b-instruct"] == 0


@pytest.mark.asyncio
async def test_release_never_goes_negative():
    await live_load.release("qwen-2.5-7b-instruct")  # release sans acquire préalable
    assert live_load.snapshot()["qwen-2.5-7b-instruct"] == 0


# ---------------------------------------------------------------------------
# 3. Juge de qualité LLM échantillonné (agents/agent_monitoring.py)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_monitoring_uses_length_proxy_when_judge_disabled(monkeypatch):
    from agents.agent_monitoring import agent_monitoring

    settings = get_settings()
    monkeypatch.setattr(settings, "quality_judge_enabled", False)

    state = {"chosen_model": "qwen-2.5-7b-instruct", "task_type": "general", "business_goal": "balanced", "prompt": "Bonjour"}
    exec_result = {"latency_ms": 120.0, "usage": {"total_tokens": 50}, "text": "Une réponse de test assez courte."}

    result = await agent_monitoring(state, exec_result, db=None)
    assert result["metrics"]["quality_source"] == "length_proxy"
    expected = min(1.0, len(exec_result["text"].strip()) / 500)
    assert result["metrics"]["quality_estimate"] == pytest.approx(round(expected, 4))


@pytest.mark.asyncio
async def test_monitoring_never_samples_judge_when_rate_is_zero(monkeypatch):
    """Avec quality_judge_sample_rate=0, aucune requête ne doit jamais être
    envoyée au juge LLM, même activé — la probabilité d'échantillonnage est
    strictement respectée."""
    from agents.agent_monitoring import agent_monitoring

    settings = get_settings()
    monkeypatch.setattr(settings, "quality_judge_enabled", True)
    monkeypatch.setattr(settings, "quality_judge_sample_rate", 0.0)

    state = {"chosen_model": "qwen-2.5-7b-instruct", "task_type": "code", "business_goal": "quality", "prompt": "Écris une fonction"}
    exec_result = {"latency_ms": 200.0, "usage": {"total_tokens": 80}, "text": "def foo(): return 42"}

    for _ in range(20):
        result = await agent_monitoring(state, exec_result, db=None)
        assert result["metrics"]["quality_source"] == "length_proxy"


@pytest.mark.asyncio
async def test_judge_quality_returns_none_on_empty_response():
    from agents.agent_monitoring import _judge_quality

    assert await _judge_quality("Une question", "") is None


# ---------------------------------------------------------------------------
# 4. Feedback humain explicite 👍/👎
# ---------------------------------------------------------------------------

def _make_decision(db_session, **overrides):
    payload = {
        "task_type": "general",
        "business_goal": "balanced",
        "chosen_model": "qwen-2.5-7b-instruct",
        "score": 0.5,
        "latency_ms": 100.0,
        "cost": 0.001,
        "quality_estimate": 0.6,
    }
    payload.update(overrides)
    return record_decision(db_session, payload)


def test_record_feedback_persists_vote_and_timestamp(db_session):
    decision = _make_decision(db_session)
    assert decision.user_feedback is None

    updated = record_feedback(db_session, decision.id, "up")
    assert updated.user_feedback == "up"
    assert updated.feedback_at is not None


def test_record_feedback_returns_none_for_unknown_decision(db_session):
    assert record_feedback(db_session, 9999, "up") is None


def test_get_decision_roundtrip(db_session):
    decision = _make_decision(db_session)
    fetched = get_decision(db_session, decision.id)
    assert fetched is not None
    assert fetched.id == decision.id


def test_feedback_alpha_is_more_conservative_than_adaptation_alpha():
    """feedback_alpha doit être STRICTEMENT plus élevé que adaptation_alpha :
    un seul clic humain doit peser moins qu'une mesure automatique classique
    dans la moyenne mobile EMA — sinon un unique 👎 pourrait swinguer un
    score construit sur des dizaines de requêtes."""
    settings = get_settings()
    assert settings.feedback_alpha > settings.adaptation_alpha


def test_positive_feedback_nudges_history_score_upward(db_session):
    settings = get_settings()
    # Historique initial neutre (seed_score)
    before_row = update_history_ema(
        db_session, "qwen-2.5-7b-instruct", "code", performance=settings.history_seed_score,
        alpha=1.0, seed_score=settings.history_seed_score,  # alpha=1 -> ne bouge pas le score de départ
    )
    before_score = before_row.score  # capturé en float AVANT le 2e appel (même ligne SQLAlchemy réutilisée)
    after = update_history_ema(
        db_session, "qwen-2.5-7b-instruct", "code", performance=1.0,  # équivalent d'un 👍
        alpha=settings.feedback_alpha, seed_score=settings.history_seed_score,
    )
    assert after.score > before_score


def test_negative_feedback_nudges_history_score_downward(db_session):
    settings = get_settings()
    before_row = update_history_ema(
        db_session, "deepseek-coder-6.7b", "code", performance=0.8,
        alpha=1.0, seed_score=settings.history_seed_score,
    )
    before_score = before_row.score  # capturé en float AVANT le 2e appel
    after = update_history_ema(
        db_session, "deepseek-coder-6.7b", "code", performance=0.0,  # équivalent d'un 👎
        alpha=settings.feedback_alpha, seed_score=settings.history_seed_score,
    )
    assert after.score < before_score
