"""
Connexion PostgreSQL (SQLAlchemy) — stocke l'historique des décisions.

C'est cette table que l'Agent Adaptation alimente après chaque requête, et
que l'Agent Décision relit pour calculer H (performance historique).
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

from sqlalchemy import Column, DateTime, Float, Integer, JSON, String, create_engine, func
from sqlalchemy.orm import Session, declarative_base, sessionmaker

from core.config import get_backend_mode, get_settings

settings = get_settings()

# Les 3 modèles core du routeur (bootstrap), ceux dont l'endpoint bascule
# entre Groq et le VM Azure via get_model_endpoints(). En mode "vllm", ce
# sont les SEULS candidats valides (2 des 3 endpoints n'existent qu'à ces
# noms précis, cf. core/config.py::get_model_endpoints). Le reste du Model
# Registry (découvertes OpenRouter/Groq, ~340+ entrées) n'a pas d'équivalent
# vLLM et doit rester invisible du routeur tant qu'on est en mode "vllm" —
# sans quoi le routeur choisirait souvent un modèle hors du VM Azure, ce qui
# casse tout l'intérêt de la démo "3 modèles auto-hébergés".
_CORE_VLLM_MODEL_NAMES = {
    "llama-3-8b-instruct",
    "qwen-2.5-7b-instruct",
    "deepseek-coder-6.7b",
}

logger = logging.getLogger(__name__)

Base = declarative_base()

_engine = None
_SessionLocal = None

# Retry sur la connexion brute (pas sur les requêtes déjà en cours) : un
# compute Neon suspendu par inactivité peut mettre quelques secondes à se
# réveiller au premier appel. Si ce réveil dépasse connect_timeout,
# psycopg2 lève un OperationalError même si une nouvelle tentative
# immédiate aurait réussi — d'où ce court retry avant d'abandonner.
_CONNECT_MAX_ATTEMPTS = 3
_CONNECT_RETRY_DELAYS_S = (2, 4)


def _connect_with_retry(dsn: str, **kwargs):
    import psycopg2  # import différé : les tests important ce module via
    # SQLite n'ont pas besoin de psycopg2 installé.
    last_exc: Exception | None = None
    for attempt in range(1, _CONNECT_MAX_ATTEMPTS + 1):
        try:
            return psycopg2.connect(dsn, **kwargs)
        except psycopg2.OperationalError as exc:
            last_exc = exc
            if attempt < _CONNECT_MAX_ATTEMPTS:
                delay = _CONNECT_RETRY_DELAYS_S[attempt - 1]
                logger.warning(
                    "Connexion Neon échouée (essai %d/%d), nouvelle tentative "
                    "dans %ds — probablement un compute suspendu en train de "
                    "se réveiller, ou un blip réseau transitoire.",
                    attempt, _CONNECT_MAX_ATTEMPTS, delay,
                )
                time.sleep(delay)
                continue
    raise last_exc


def _get_engine():
    """Crée l'engine PostgreSQL à la demande (pas à l'import) pour que les
    tests puissent importer ce module et utiliser leur propre engine SQLite
    sans avoir besoin de psycopg2 installé."""
    global _engine
    if _engine is None:
        def _creator():
            # Sans connect_timeout ici, un problème réseau/SSL vers Neon
            # fait rester le process bloqué indéfiniment sur "Waiting for
            # application startup." au lieu d'échouer avec une erreur
            # exploitable — ce timeout borne chaque tentative individuelle.
            return _connect_with_retry(settings.database_url, connect_timeout=15)

        _engine = create_engine(
            settings.database_url,
            pool_pre_ping=True,
            pool_recycle=280,
            creator=_creator,
        )
    return _engine
# =====================================================================
# NOUVELLES FONCTIONNALITÉS (ARENA, SIMULATION, ÉCONOMIES)
# =====================================================================

def get_savings_summary(db: Session, days: int = 30) -> dict:
    """Calcule les économies générées par le routage adaptatif (Widget).

    Filtre par backend_mode courant : en mode vLLM, on ne veut comparer que
    les décisions réellement servies par vLLM (sinon les KPIs mélangent des
    coûts Groq d'avant le switch avec la charge/latence vLLM actuelle, ce
    qui n'a pas de sens pour le client)."""
    query = db.query(Decision).order_by(Decision.timestamp.desc())
    query = query.filter(Decision.backend_mode == get_backend_mode())
    recent_decisions = query.limit(100).all()
    actual_cost = sum((d.cost or 0.0) for d in recent_decisions)

    # Estimation du coût si tout était passé sur un modèle premium très cher (GPT-4)
    # Environ 0.015$ par requête moyenne
    premium_cost = len(recent_decisions) * 0.015

    saved = max(0.0, premium_cost - actual_cost)
    pct = int((saved / premium_cost) * 100) if premium_cost > 0 else 0

    return {
        "amount_saved": saved,
        "percentage_saved": pct,
        "premium_model": "gpt-4-turbo"
    }

def simulate_policy(db: Session, business_goal: str, custom_weights: dict = None, limit: int = 20) -> dict:
    """Simulateur "what-if" pour la page Policies.

    BUG 1 (fix) : rejoue les vraies décisions passées à travers EXACTEMENT
    le même moteur de scoring que /route (core.scoring.ScoringEngine) et le
    même pool de candidats réels (Model Registry, filtré aux modèles
    chat-completion disponibles) — au lieu de l'ancienne heuristique codée
    en dur qui pointait vers des noms de modèles inexistants
    ("llama-3-8b", "llama-3-70b", "mixtral-8x7b") avec des multiplicateurs
    de coût arbitraires. Garantit que "pour le même objectif, Policies
    (simulation) et /route (routage réel) proposent le même modèle" — c'est
    la même formule de score qui décide dans les deux cas.

    Filtre aussi les décisions rejouées par backend_mode courant, comme
    get_savings_summary : simuler une politique de coût sur des décisions
    Groq n'a pas de sens si le pool de candidats réel (registry filtré par
    list_registry) est actuellement restreint aux 3 modèles vLLM.

    Génère les données exactes attendues par le composant Policies.jsx.
    """
    # Imports tardifs : même pattern que agents/agent_decision.py, pour
    # éviter tout risque de cycle d'imports entre core.database et
    # core.scoring / core.model_capabilities / core.live_load.
    from core import live_load
    from core.model_capabilities import is_chat_completion_model
    from core.scoring import ScoringEngine, normalize_weights

    db_decisions = (
        db.query(Decision)
        .filter(Decision.backend_mode == get_backend_mode())
        .order_by(Decision.timestamp.desc())
        .limit(limit)
        .all()
    )

    # S'il n'y a pas encore de décisions, on en simule 0 pour éviter de planter l'interface graphique
    if not db_decisions:
        return {
            "evaluated": 0,
            "would_change": 0,
            "actual_cost": 0.0,
            "simulated_cost": 0.0,
            "savings": 0.0,
            "savings_pct": 0,
            "changes": []
        }

    # --- Pool de candidats réel : mêmes règles que decision_routing_node
    # (agents/agent_decision.py) : registre disponible, filtré aux modèles
    # de chat completion (exclut transcription/TTS/classifieurs/méta-routeurs).
    registry_entries = list_registry(db, only_available=True)
    registry_by_name = {e.name: e for e in registry_entries}
    candidates = [n for n in registry_by_name if is_chat_completion_model(n)]

    # BUG (fix, cohérence avec agents/agent_decision.py) : même exclusion
    # des modèles ":free" pour l'objectif "latency"/"speed" — sinon
    # Policies pourrait de nouveau proposer un modèle différent de celui
    # que /route choisirait réellement pour le même objectif.
    if business_goal in ("latency", "speed") and len(candidates) > 1:
        non_free = [n for n in candidates if ":free" not in n]
        if non_free:
            candidates = non_free

    if not candidates:
        # Registre vide/indisponible : impossible de simuler quoi que ce
        # soit de significatif, on le signale plutôt que de deviner.
        return {
            "evaluated": 0,
            "would_change": 0,
            "actual_cost": 0.0,
            "simulated_cost": 0.0,
            "savings": 0.0,
            "savings_pct": 0,
            "changes": [],
            "warning": "Aucun modèle disponible dans le registre pour simuler cette politique.",
        }

    # Affinité de base = qualité déclarée du modèle (même repli que
    # decision_routing_node quand aucune affinité sémantique spécifique
    # n'est calculée). Une simulation rétrospective sur des décisions déjà
    # anciennes n'a pas accès à un recalcul d'affinité sémantique par tâche
    # sans relancer un LLM par décision — cette approximation reste
    # cohérente avec le chemin de repli réel du routeur.
    task_affinity = {name: (registry_by_name[name].quality or 0.5) for name in candidates}

    # Métriques "live" à partir du registre (mêmes champs que
    # agents/agent_decision.py::_live_health_for).
    #
    # LIMITE CONNUE (assumée) : contrairement à agent_decision.py et
    # main.py::/models, on n'appelle PAS refresh_native_load() ici — cette
    # fonction est `def` (synchrone), appelée depuis une route déjà async
    # (POST /simulate-policy), et refresh_native_load() est une coroutine.
    # L'appeler proprement demanderait de rendre toute la chaîne
    # simulate_policy -> route async, ce qui dépasse le scope de ce
    # correctif. En pratique, le cache _native_cache de live_load.py est
    # déjà chaud la plupart du temps (rempli par /route et /models, qui eux
    # tournent avant que Policies ne soit consultée) — current_gpu_load()
    # profite donc souvent des vraies valeurs sans avoir besoin de son
    # propre refresh ici. Signalé explicitement plutôt que corrigé en
    # apparence avec un hack qui échouerait silencieusement.
    live_health = {
        name: {
            "latency_ms": (registry_by_name[name].avg_latency_s or 1.0) * 1000.0,
            "cost_per_1k_tokens": (
                registry_by_name[name].cost_per_1k_usd
                if registry_by_name[name].cost_per_1k_usd is not None
                else 0.001
            ),
            "gpu_utilization": live_load.current_gpu_load(name) or (registry_by_name[name].gpu_load_baseline or 0.2),
        }
        for name in candidates
    }

    engine = ScoringEngine()
    if custom_weights:
        engine.objective_weights[business_goal] = normalize_weights(custom_weights)

    scores = engine.score_models(
        candidate_models=candidates,
        task_affinity=task_affinity,
        live_health=live_health,
        business_objective=business_goal,
    )
    # Modèle gagnant pour CET objectif, avec CE pool de candidats — c'est
    # exactement ce que ferait decision_routing_node pour une nouvelle
    # requête avec le même business_goal.
    sim_model = max(scores, key=scores.get) if scores else None

    evaluated_count = len(db_decisions)
    actual_total_cost = sum((d.cost or 0.0) for d in db_decisions)

    simulated_total_cost = 0.0
    changes = []
    would_change_count = 0

    sim_cost_per_1k = live_health.get(sim_model, {}).get("cost_per_1k_tokens", 0.0) if sim_model else 0.0

    for d in db_decisions:
        actual_cost = d.cost or 0.0

        if sim_model is None:
            sim_cost = actual_cost
        else:
            # On estime le volume de tokens de la requête d'origine à
            # partir de son coût réel et du prix par 1k tokens du modèle
            # RÉELLEMENT utilisé à l'époque (bien plus fidèle qu'un
            # multiplicateur arbitraire type *0.5/*1.5), puis on applique
            # ce même volume au prix du modèle simulé.
            actual_entry = registry_by_name.get(d.chosen_model)
            actual_cost_per_1k = (
                actual_entry.cost_per_1k_usd
                if actual_entry is not None and actual_entry.cost_per_1k_usd
                else None
            )
            if actual_cost_per_1k and actual_cost_per_1k > 0:
                estimated_1k_units = actual_cost / actual_cost_per_1k
                sim_cost = estimated_1k_units * sim_cost_per_1k
            else:
                # Modèle d'origine plus dans le registre / prix inconnu :
                # on ne peut pas estimer un volume de tokens fiable, on
                # applique directement le prix par 1k comme ordre de
                # grandeur plutôt que d'inventer un multiplicateur.
                sim_cost = sim_cost_per_1k

        simulated_total_cost += sim_cost

        if sim_model is not None and sim_model != d.chosen_model:
            would_change_count += 1
            changes.append({
                "decision_id": d.id,
                "task_type": d.task_type or "general",
                "actual_model": d.chosen_model,
                "simulated_model": sim_model,
                "actual_cost": actual_cost,
                "simulated_cost": round(sim_cost, 6),
            })

    savings = actual_total_cost - simulated_total_cost
    savings_pct = int((savings / actual_total_cost) * 100) if actual_total_cost > 0 else 0

    return {
        "evaluated": evaluated_count,
        "would_change": would_change_count,
        "actual_cost": round(actual_total_cost, 5),
        "simulated_cost": round(simulated_total_cost, 5),
        "savings": round(savings, 5),
        "savings_pct": savings_pct,
        "changes": changes
    }

def get_experience_prompt(db: Session, decision_id: int) -> str | None:
    """BUG 2 (fix) : récupère le VRAI prompt d'une décision passée pour le
    mode Replay, depuis la colonne `decisions.prompt` (voir Decision et
    _ensure_prompt_columns). Avant ce correctif, cette fonction renvoyait
    un texte factice ("Contenu du prompt pour la décision #N") jamais issu
    de la vraie requête, car le prompt n'était même pas stocké en base.

    Retourne None si la décision n'existe pas ou si son prompt n'a jamais
    été enregistré (ex: décisions créées avant ce correctif) — à l'appelant
    (POST /decisions/{id}/replay dans main.py) de renvoyer un 404 clair
    plutôt que du texte inventé.
    """
    row = db.get(Decision, decision_id)
    if row is None:
        return None
    return row.prompt


def _get_session_factory():
    global _SessionLocal
    if _SessionLocal is None:
        _SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=_get_engine())
    return _SessionLocal


class Decision(Base):
    """Une ligne = une requête routée, avec le modèle choisi et ses métriques."""

    __tablename__ = "decisions"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=lambda: datetime.now(timezone.utc), index=True)
    task_type = Column(String, index=True)
    business_goal = Column(String, index=True)
    chosen_model = Column(String, index=True)
    score = Column(Float)
    latency_ms = Column(Float)
    cost = Column(Float)
    quality_estimate = Column(Float)
    # "llm_judge" (Agent Monitoring a fait juger la réponse par un LLM tiers)
    # ou "length_proxy" (repli sur le proxy longueur) — voir core.config.quality_judge_*
    # et agents/agent_monitoring.py::_judge_quality.
    quality_source = Column(String, nullable=True)
    reasoning = Column(String, nullable=True)
    decision_source = Column(String, nullable=True)
    global_utility_score = Column(Float, nullable=True)
    verdict = Column(String, nullable=True)
    semantic_neighbors = Column(JSON, nullable=True)
    # Feedback utilisateur explicite (POST /decisions/{id}/feedback) :
    # "up" / "down" / None si jamais noté. C'est le signal de qualité le
    # plus fiable du système — contrairement à quality_estimate (proxy
    # longueur ou juge LLM), c'est un humain qui juge la réponse réelle.
    user_feedback = Column(String, nullable=True)
    feedback_at = Column(DateTime, nullable=True)
    # "groq" ou "vllm" : quel backend a réellement servi cette décision
    # (core.config.get_backend_mode() au moment de la requête). Permet de
    # filtrer/comparer les deux dans Monitoring/Logs sans deviner à partir
    # du nom du modèle.
    backend_mode = Column(String, nullable=True, default="groq")
    # BUG 2 (fix) : le vrai texte de la requête, nécessaire pour que
    # /decisions/{id}/replay (bouton "Replay" du dashboard) puisse rejouer
    # la vraie requête au lieu d'un texte factice. Voir get_experience_prompt().
    prompt = Column(String, nullable=True)
    response = Column(String, nullable=True)


class ModelRegistryEntry(Base):
    """Model Registry dynamique."""

    __tablename__ = "model_registry"

    name = Column(String, primary_key=True)
    api_name = Column(String, nullable=False)
    endpoint_url = Column(String, nullable=True)
    domain = Column(String, default="general")
    size = Column(String, default="?")
    quality = Column(Float, default=0.5)
    latency = Column(Float, default=0.5)
    cost = Column(Float, default=0.5)
    gpu_load_baseline = Column(Float, default=0.2)
    cost_per_1k_usd = Column(Float, default=0.001)
    avg_latency_s = Column(Float, default=1.0)
    availability = Column(String, default="online")
    source = Column(String, default="manual")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    # Amélioration health-check (GET /health/vllm) : horodatage + latence du
    # dernier ping réussi ou échoué, pour que le dashboard puisse afficher
    # "vérifié il y a 12s" plutôt qu'un simple badge figé.
    checked_at = Column(DateTime, nullable=True)
    last_latency_ms = Column(Float, nullable=True)


class HistoryScore(Base):
    """Score de préférence H, par (modèle, type de tâche) — section 5.5/5.6."""

    __tablename__ = "history_scores"

    model_name = Column(String, primary_key=True)
    task_type = Column(String, primary_key=True)
    score = Column(Float, nullable=False)
    n_requests = Column(Integer, default=0)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


def _ensure_registry_columns() -> None:
    engine = _get_engine()
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS source VARCHAR DEFAULT 'manual'"
            )
    except Exception:
        pass


def _ensure_decision_columns() -> None:
    engine = _get_engine()
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS semantic_neighbors JSON"
            )
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS quality_source VARCHAR"
            )
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS backend_mode VARCHAR DEFAULT 'groq'"
            )
    except Exception:
        pass


def _ensure_health_columns() -> None:
    engine = _get_engine()
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS checked_at TIMESTAMP"
            )
            conn.exec_driver_sql(
                "ALTER TABLE model_registry ADD COLUMN IF NOT EXISTS last_latency_ms FLOAT"
            )
    except Exception:
        pass


def _ensure_feedback_columns() -> None:
    engine = _get_engine()
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS user_feedback VARCHAR"
            )
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS feedback_at TIMESTAMP"
            )
    except Exception:
        pass


def _ensure_prompt_columns() -> None:
    """BUG 2 (fix) : migration pour stocker le vrai prompt/réponse de
    chaque décision, nécessaire au Replay réel (voir get_experience_prompt)."""
    engine = _get_engine()
    try:
        with engine.begin() as conn:
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS prompt VARCHAR"
            )
            conn.exec_driver_sql(
                "ALTER TABLE decisions ADD COLUMN IF NOT EXISTS response VARCHAR"
            )
    except Exception:
        pass


def get_decision(db: Session, decision_id: int) -> Decision | None:
    return db.get(Decision, decision_id)


def record_feedback(db: Session, decision_id: int, feedback: str) -> Decision | None:
    """Enregistre un feedback humain ("up"/"down") sur une décision passée."""
    row = db.get(Decision, decision_id)
    if row is None:
        return None
    row.user_feedback = feedback
    row.feedback_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row


def init_db() -> None:
    Base.metadata.create_all(bind=_get_engine())
    _ensure_registry_columns()
    _ensure_decision_columns()
    _ensure_health_columns()
    _ensure_feedback_columns()
    _ensure_prompt_columns()
    db = _get_session_factory()()
    try:
        seed_model_registry_if_empty(db)
    finally:
        db.close()


def get_db() -> Session:
    db = _get_session_factory()()
    try:
        yield db
    finally:
        db.close()


def record_decision(db: Session, decision: dict) -> Decision:
    row = Decision(**decision)
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def get_history_score(db: Session, model_name: str, task_type: str, window: int = 20) -> float:
    rows = (
        db.query(Decision)
        .filter(Decision.chosen_model == model_name, Decision.task_type == task_type)
        .order_by(Decision.timestamp.desc())
        .limit(window)
        .all()
    )
    if not rows:
        return 0.5

    avg_quality = sum(r.quality_estimate for r in rows) / len(rows)
    return max(0.0, min(1.0, avg_quality))


def get_decision_counts(
    db: Session, task_type: str | None = None, limit: int = 15, backend_mode: str | None = None
) -> dict[str, int]:
    query = db.query(Decision).order_by(Decision.timestamp.desc())
    if task_type:
        query = query.filter(Decision.task_type == task_type)
    if backend_mode:
        query = query.filter(Decision.backend_mode == backend_mode)
    rows = query.limit(limit).all()

    counts: dict[str, int] = {}
    for r in rows:
        counts[r.chosen_model] = counts.get(r.chosen_model, 0) + 1
    return counts


def seed_model_registry_if_empty(db: Session) -> None:
    from core.config import get_model_api_names, MODEL_PROFILES

    if db.query(ModelRegistryEntry).count() > 0:
        return

    api_names = get_model_api_names()
    seed_meta = {
        "llama-3-8b-instruct": {
            "domain": "assistant généraliste polyvalent : conversation, explications, résumé de texte",
            "size": "8B", "cost_per_1k_usd": 0.0008, "avg_latency_s": 2.0,
        },
        "qwen-2.5-7b-instruct": {
            "domain": "assistant généraliste polyvalent, bon en résumé et traduction",
            "size": "7B", "cost_per_1k_usd": 0.0006, "avg_latency_s": 1.5,
        },
        "deepseek-coder-6.7b": {
            "domain": "génération, complétion et débogage de code informatique",
            "size": "6.7B", "cost_per_1k_usd": 0.0020, "avg_latency_s": 5.0,
        },
    }

    for name, profile in MODEL_PROFILES.items():
        meta = seed_meta.get(name, {"domain": "general", "size": "?", "cost_per_1k_usd": 0.001, "avg_latency_s": 2.0})
        db.add(
            ModelRegistryEntry(
                name=name,
                api_name=api_names.get(name, name),
                endpoint_url=None,
                quality=profile["quality"],
                latency=profile["latency"],
                cost=profile["cost"],
                gpu_load_baseline=profile["gpu_load"],
                **meta,
            )
        )
    db.commit()


def list_registry(db: Session, only_available: bool = True) -> list[ModelRegistryEntry]:
    query = db.query(ModelRegistryEntry)
    if only_available:
        query = query.filter(ModelRegistryEntry.availability != "offline")
    # Filtre dynamique par mode (voir _CORE_VLLM_MODEL_NAMES ci-dessus) :
    # ne touche PAS la table (donc aucun impact permanent, aucune donnée à
    # dupliquer) — juste ce qui est proposé au routeur à l'instant T. Le mode
    # repart toujours sur "groq" au redémarrage du backend (core/config.py),
    # donc aucun risque d'oublier ce filtre activé par erreur.
    if get_backend_mode() == "vllm":
        query = query.filter(ModelRegistryEntry.name.in_(_CORE_VLLM_MODEL_NAMES))
    return query.order_by(ModelRegistryEntry.name).all()


def get_registry_profiles(db: Session) -> dict[str, dict[str, float]]:
    rows = list_registry(db)
    return {
        r.name: {
            "quality": r.quality,
            "latency": r.latency,
            "cost": r.cost,
            "gpu_load": r.gpu_load_baseline,
        }
        for r in rows
    }


def register_model(db: Session, entry: dict) -> ModelRegistryEntry:
    """Insère ou met à jour une entrée du Model Registry.

    Sécurité domain : "general" est la seule valeur considérée comme "pas
    encore renseignée" (valeur par défaut de la colonne / ancienne règle
    figée de discovery.py). Si le modèle existe déjà en base avec un domain
    différent de "general" — qu'il vienne d'une description fournisseur,
    d'une inférence LLM (core/discovery.py), ou d'un PATCH manuel
    (/models/{name}/domain) — on ne le laisse jamais se faire écraser par
    une ré-exécution de la découverte automatique. Sans ce garde-fou, un
    réglage affiné à la main serait perdu au prochain POST /models/discover
    avec skip_existing=False."""
    entry = dict(entry)
    existing = db.get(ModelRegistryEntry, entry.get("name"))
    if existing is not None and existing.domain and existing.domain.strip().lower() != "general":
        entry["domain"] = existing.domain

    # BUG 5 (fix) : garde-fou anti-régression. core.scoring._minmax_normalize
    # normalise le coût RELATIVEMENT au batch de candidats courant — une
    # seule valeur aberrante (constatée en base : -1000.0, sentinelle
    # d'erreur d'un ancien chemin de discovery) écrase toute l'échelle et
    # rend le critère "cost" quasi inopérant pour tous les autres modèles du
    # même appel de scoring. On ne laisse plus jamais un coût négatif/nul
    # aberrant être écrit en base, quelle que soit la source d'appel.
    if entry.get("cost_per_1k_usd") is not None and entry["cost_per_1k_usd"] < 0:
        entry["cost_per_1k_usd"] = 0.0
    row = ModelRegistryEntry(**entry)
    db.merge(row)
    db.commit()
    return db.get(ModelRegistryEntry, entry["name"])


# ---------------------------------------------------------------------------
# Historique H par moyenne mobile (EMA) — section 5.5/5.6
# ---------------------------------------------------------------------------

def get_or_create_history(db: Session, model_name: str, task_type: str, seed_score: float) -> HistoryScore:
    row = (
        db.query(HistoryScore)
        .filter(HistoryScore.model_name == model_name, HistoryScore.task_type == task_type)
        .one_or_none()
    )
    if row is None:
        row = HistoryScore(model_name=model_name, task_type=task_type, score=seed_score, n_requests=0)
        db.add(row)
        db.commit()
        db.refresh(row)
    return row


def update_history_ema(
    db: Session, model_name: str, task_type: str, performance: float, alpha: float, seed_score: float
) -> HistoryScore:
    """Score_nouveau = alpha * Score_ancien + (1 - alpha) * Performance (section 5.5)."""
    row = get_or_create_history(db, model_name, task_type, seed_score)
    row.score = round(alpha * row.score + (1 - alpha) * performance, 4)
    row.n_requests += 1
    row.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(row)
    return row