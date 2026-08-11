"""
Point d'entrée FastAPI.

Routes exposées :
- POST /route   -> lance le cycle complet Analyse->Décision->vLLM->Monitoring->Adaptation
- GET  /health   -> vérifie que l'API tourne et tente de lister les modèles distants
- GET  /history  -> compte des derniers modèles choisis (slide 29)
- GET  /metrics  -> métriques Prometheus (scrapées par prometheus.yml)
- POST /arena    -> Arena / Battle mode (parallélisé via chat_completion)
- POST /arena/vote -> Enregistrement des votes
- GET  /savings  -> Métriques d'économies
- POST /simulate-policy -> Simulateur what-if
- POST /decisions/{decision_id}/replay -> Replay d'une décision passée
"""
from __future__ import annotations

import asyncio
import random
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy.orm import Session
from starlette.responses import Response

import httpx

from agents.graph import run_routing_cycle
from core import live_load
from core.config import get_backend_mode, get_model_endpoints, get_settings, set_backend_mode
from core.database import (
    Decision,
    HistoryScore,
    ModelRegistryEntry,
    get_db,
    get_decision,
    get_decision_counts,
    init_db,
    list_registry,
    record_feedback,
    register_model,
    get_savings_summary,
    simulate_policy,
    update_history_ema,
    get_experience_prompt
)
from agents.agent_analyse import classify_task
from core.chat_context import build_chat_context
from core.discovery import discover_all
from core.health import check_all_models
from core.reasoning_llm import ReasoningError, ask_llm_json, ask_llm_text
from core.scoring import ScoringEngine, normalize_weights, weights_by_goal_display
from core.vllm_client import vllm_client
from models.schemas import (
    ChatRequest,
    ChatResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelDomainUpdateRequest,
    ModelRegisterRequest,
    ModelRegisterResponse,
    ModelScore,
    ObjectiveParseRequest,
    ObjectiveParseResponse,
    RouteRequest,
    RouteResponse,
)
import logging

logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
settings = get_settings()
scoring_engine = ScoringEngine()


# =====================================================================
# MODÈLES PYDANTIC POUR LES NOUVELLES ROUTES (SANS WARNINGS)
# =====================================================================
class ArenaRequest(BaseModel):
    prompt: str
    model_a: Optional[str] = None
    model_b: Optional[str] = None
    
    # Supprime l'avertissement de namespace "model_" protégé dans Pydantic v2
    model_config = {"protected_namespaces": ()}

class ArenaVoteRequest(BaseModel):
    prompt: str
    model_a: str
    model_b: str
    winner: str
    task_type: Optional[str] = "general"
    
    # Supprime l'avertissement de namespace "model_" protégé dans Pydantic v2
    model_config = {"protected_namespaces": ()}

class SimulatePolicyRequest(BaseModel):
    business_goal: str
    custom_weights: Optional[dict] = None
    limit: Optional[int] = 20


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Crée les tables PostgreSQL (Neon) si elles n'existent pas encore
    init_db()
    # Health-check best-effort au démarrage
    try:
        db = next(get_db())
        try:
            await asyncio.wait_for(check_all_models(db), timeout=20.0)
        finally:
            db.close()
    except Exception:
        pass
    yield


app = FastAPI(title="Adaptive LLM Router", lifespan=lifespan)

# Autorise le dashboard React (Vite, port 3000) à appeler cette API.
# BUG (fix, CORS) : allow_origins=["*"] était encore en dur ici alors que
# core/config.py expose déjà cors_allowed_origins_list (liste configurable
# via variable d'environnement) — le fix appliqué la session précédente
# ailleurs dans le projet n'avait jamais été répercuté sur ce fichier.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allowed_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    models_available: list[str] = []
    try:
        models_available = await vllm_client.list_models(settings.model_llama)
    except Exception:
        pass
    return HealthResponse(status="ok", vllm_models_available=models_available)


@app.get("/health/vllm")
async def health_vllm(db: Session = Depends(get_db)) -> dict:
    """État de santé PAR MODÈLE, en lecture seule et rapide : relit
    simplement `ModelRegistryEntry.availability`/`checked_at`/
    `last_latency_ms` déjà en base (mis à jour par le lifespan au démarrage
    et par POST /models/health-check), sans re-pinguer les fournisseurs à
    chaque appel. Pensé pour être appelé fréquemment (polling dashboard,
    ex. toutes les 10-15s) sans surcharger les modèles distants."""
    entries = list_registry(db, only_available=False)
    models = [
        {
            "name": e.name,
            "status": e.availability,
            "checked_at": e.checked_at.isoformat() if e.checked_at else None,
            "latency_ms": e.last_latency_ms,
        }
        for e in entries
    ]
    online = sum(1 for m in models if m["status"] == "online")
    return {"total": len(models), "online": online, "models": models}


@app.get("/settings/backend-mode")
async def get_backend_mode_route() -> dict:
    """Mode actuel : "groq" (défaut, toujours dispo) ou "vllm" (VM Azure,
    les 3 modèles réels). Lu par le toggle du dashboard au chargement de
    chaque page (Vue d'ensemble, Arena, Politiques...)."""
    return {"mode": get_backend_mode()}


@app.put("/settings/backend-mode")
async def set_backend_mode_route(payload: dict) -> dict:
    """Bascule à chaud, sans redémarrer le backend. `payload = {"mode": "groq"|"vllm"}`.

    Ne fait AUCUN appel réseau de vérification ici — passer en mode "vllm"
    alors que le VM Azure est éteint bascule quand même le mode (les appels
    suivants échoueront proprement avec une erreur 502 côté /route, pas ici).
    Vérifie l'état réel avec GET /health/vllm après le switch si besoin.
    """
    mode = payload.get("mode")
    try:
        new_mode = set_backend_mode(mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"mode": new_mode}


@app.post("/route", response_model=RouteResponse)
async def route(payload: RouteRequest, db: Session = Depends(get_db)) -> RouteResponse:
    business_goal = payload.business_goal or settings.default_business_goal
    try:
        state = await run_routing_cycle(
            payload.prompt, business_goal, db, payload.custom_weights, payload.content_type_hint
        )
    except (httpx.HTTPError, RuntimeError) as exc:
        # BUG (fix) : le nouveau garde-fou de agents/graph.py (réponse vide
        # traitée comme un échec d'exécution, voir commentaire associé)
        # peut désormais lever un RuntimeError quand TOUS les candidats
        # échouent (erreur HTTP ou réponse vide) — on le rattrape ici au
        # même titre qu'une erreur HTTP, pour ne jamais laisser un 500 brut
        # remonter au client.
        raise HTTPException(
            status_code=502,
            detail=(
                "Impossible de joindre un fournisseur LLM : tous les modèles "
                f"candidats ont échoué (repli automatique épuisé). Dernière "
                f"erreur : {exc}"
            ),
        ) from exc

    custom_weights_used = normalize_weights(payload.custom_weights) if payload.custom_weights else None

    scores = [
        ModelScore(
            model_name=b["model_name"],
            quality=b["quality"],
            latency=b["latency"],
            cost=b["cost"],
            gpu_load=b["gpu_load"],
            history=b["history"],
            score=b["score"],
            task_affinity_bonus=b.get("task_affinity_bonus", 0.0),
        )
        for b in state["score_breakdown"]
    ]

    return RouteResponse(
        prompt=state["prompt"],
        task_type=state["task_type"],
        complexity=state.get("complexity"),
        business_goal=business_goal,
        chosen_model=state["chosen_model"],
        # BUG (fix, crash 500) : troisième filet de sécurité (voir
        # core/vllm_client.py et agents/agent_monitoring.py pour les deux
        # premiers) — au cas où une future source de `state["response"]`
        # produirait de nouveau None, on ne laisse plus jamais ça crasher
        # la validation Pydantic de RouteResponse (champ `response: str`
        # non-optionnel) en 500 Internal Server Error.
        response=state["response"] or "",
        scores=scores,
        latency_ms=state["metrics"]["latency_ms"],
        estimated_cost=state["metrics"]["cost"],
        reasoning=state.get("decision_reasoning"),
        decision_source=state.get("decision_source"),
        analysis_reasoning=state.get("analysis_reasoning"),
        analysis_source=state.get("analysis_source"),
        global_utility_score=state.get("global_utility_score"),
        verdict=state.get("verdict"),
        global_utility_detail=state.get("global_utility_detail"),
        custom_weights_used=custom_weights_used,
        semantic_history_used=state.get("semantic_history_used") or None,
        semantic_neighbors=state.get("semantic_neighbors") or None,
        execution_fallback_used=state.get("execution_fallback_used"),
        execution_attempts=state.get("execution_attempts"),
        capability_gap=state.get("capability_gap"),
        provisioning_job_id=state.get("provisioning_job_id"),
        required_capability=state.get("required_capability"),
        capability_detection_source=state.get("capability_detection_source"),
        # NOUVEAU : fournisseur réel résolu et propagé par agents/graph.py
        # (core/providers.py) — exposé au client pour cohérence avec le
        # sélecteur $provider du dashboard Grafana.
        provider=state.get("provider"),
    )


OBJECTIVE_PARSER_SYSTEM_PROMPT = """Tu es l'Objective Parser Agent d'un
routeur LLM. Un utilisateur (chef d'équipe / chef d'entreprise) décrit en
langage naturel ce qu'il veut optimiser pour le routage de ses requêtes.

Attention : NE CONFONDS PAS deux choses différentes dans le texte de
l'utilisateur :
- l'OBJECTIF MÉTIER (business_goal) = sur QUOI optimiser le routage
  (moins cher ? plus rapide ? meilleure qualité ?)
- le CONTENU / TYPE DE TÂCHE (content_type) = de QUOI parle la requête à
  router (du code ? de la traduction ? un résumé ? une question générale ?)
Une phrase comme "je veux travailler sur du code" ne dit RIEN sur
l'objectif métier (ce n'est ni un objectif de coût, ni de qualité, ni de
vitesse) — c'est une indication de CONTENU. Dans ce cas business_goal doit
rester "balanced" (aucun critère métier explicite), mais tu dois quand
même remplir content_type et le mentionner clairement dans reasoning au
lieu de dire vaguement "objectif mixte".

Ton rôle a TROIS parties :

1. Déterminer business_goal : classe la demande dans EXACTEMENT une de ces
   quatre valeurs (rien d'autre) :
   - "cost"     -> l'utilisateur veut réduire les coûts / dépenser moins
   - "quality"  -> l'utilisateur veut la meilleure qualité de réponse possible
   - "latency"  -> l'utilisateur veut des réponses rapides / temps réel
   - "balanced" -> aucun critère métier explicite (y compris quand le texte
     ne parle QUE du contenu/type de tâche, ex: "je veux faire du code")

2. Déterminer content_type : une courte étiquette libre décrivant de quoi
   parle la requête à router si le texte le précise (ex: "code",
   "traduction", "resume", "general", ...), sinon null.

3. Optionnellement, proposer des poids personnalisés "weights" (objet avec
   les clés wQ, wL, wC, wG, wH, valeurs entre 0 et 1, qui n'ont pas besoin de
   sommer à 1 — ils seront normalisés côté serveur) si la demande de
   l'utilisateur justifie un ajustement plus fin que les poids par défaut de
   business_goal. Si aucun ajustement fin n'est nécessaire, omets "weights"
   ou renvoie null.

Réponds UNIQUEMENT avec un objet JSON de cette forme, sans texte autour :
{
  "business_goal": "cost" | "quality" | "latency" | "balanced",
  "content_type": "code" | "traduction" | "resume" | "general" | ... | null,
  "reasoning": "une phrase courte expliquant ton choix, en distinguant bien objectif métier et contenu détecté si les deux sont présents",
  "weights": {"wQ": 0.0, "wL": 0.0, "wC": 0.0, "wG": 0.0, "wH": 0.0} ou null
}"""


def _keyword_fallback_goal(text: str) -> str:
    t = text.lower()
    if any(kw in t for kw in ["coût", "cout", "prix", "économ", "econom", "cheap", "réduire les coûts"]):
        return "cost"
    if any(kw in t for kw in ["qualité", "qualite", "meilleure réponse", "précis"]):
        return "quality"
    if any(kw in t for kw in ["rapide", "vitesse", "latence", "temps réel", "instant"]):
        return "latency"
    return "balanced"


async def _keyword_fallback_content_type(text: str) -> str | None:
    """Repli mots-clés pour le type de contenu détecté (réutilise le même
    classifieur que l'Agent Analyse, cf. agents/agent_analyse.py).

    NB: classify_task est une coroutine (async def) -> il FAUT l'awaiter,
    sinon on assigne un objet `coroutine` au champ `content_type`
    (str attendu par ObjectiveParseResponse), ce qui provoque le
    ValidationError observé en production ("Input should be a valid
    string ... input_type=coroutine")."""
    detected = await classify_task(text)
    return detected if detected != "general" else None


@app.post("/parse-objective", response_model=ObjectiveParseResponse)
async def parse_objective(payload: ObjectiveParseRequest) -> ObjectiveParseResponse:
    try:
        result = await ask_llm_json(OBJECTIVE_PARSER_SYSTEM_PROMPT, f'Texte utilisateur : """{payload.text}"""')
        goal = str(result.get("business_goal", "")).strip().lower()
        if goal not in scoring_engine.objective_weights:
            raise ReasoningError(f"objectif inconnu renvoyé par le LLM : {goal!r}")

        raw_weights = result.get("weights")
        weights = None
        if isinstance(raw_weights, dict) and raw_weights:
            try:
                weights = normalize_weights({k: float(v) for k, v in raw_weights.items()})
            except (TypeError, ValueError):
                weights = None  

        content_type = result.get("content_type")
        content_type = str(content_type).strip().lower() if content_type else None

        return ObjectiveParseResponse(
            business_goal=goal,
            content_type=content_type,
            reasoning=str(result.get("reasoning", "")).strip(),
            source="llm",
            weights=weights,
        )
    except ReasoningError:
        fallback_goal = _keyword_fallback_goal(payload.text)
        fallback_content_type = await _keyword_fallback_content_type(payload.text)
        if fallback_content_type:
            reasoning = (
                f"LLM indisponible — objectif métier déduit par mots-clés en repli "
                f"(aucun critère de coût/qualité/vitesse explicite, contenu détecté : "
                f"{fallback_content_type})."
            )
        else:
            reasoning = "LLM indisponible — objectif déduit par mots-clés en repli."
        return ObjectiveParseResponse(
            business_goal=fallback_goal,
            content_type=fallback_content_type,
            reasoning=reasoning,
            source="keywords_fallback",
            weights=None,
        )


@app.get("/history")
async def history(limit: int = Query(15, ge=1, le=200), db: Session = Depends(get_db)) -> dict:
    # Filtre par mode courant (voir get_decision_counts) : en mode vLLM, on
    # ne veut voir les compteurs QUE sur les décisions réellement servies
    # par vLLM, sinon le graphique mélange 340+ modèles Groq d'un mode
    # précédent avec les 3 modèles vLLM actuels.
    counts = get_decision_counts(db, limit=limit, backend_mode=get_backend_mode())
    return {"counts": counts}


@app.get("/models")
async def list_model_registry(db: Session = Depends(get_db)) -> dict:
    entries = list_registry(db, only_available=False)
    history_rows = db.query(HistoryScore).all()
    history_by_model: dict[str, list[HistoryScore]] = {}
    for row in history_rows:
        history_by_model.setdefault(row.model_name, []).append(row)

    avg_history_by_model: dict[str, float] = {}
    n_requests_by_model: dict[str, int] = {}
    for entry in entries:
        rows = history_by_model.get(entry.name, [])
        n_requests_total = sum(r.n_requests for r in rows)
        n_requests_by_model[entry.name] = n_requests_total
        avg_history_by_model[entry.name] = (
            round(sum(r.score * r.n_requests for r in rows) / n_requests_total, 4)
            if n_requests_total > 0
            else settings.history_seed_score
        )

    # IMPORTANT : on score tout le batch de candidats EN UNE SEULE fois via
    # ScoringEngine.score_models(), exactement comme le fait le vrai routage
    # (agents/agent_decision.py). L'ancien code appelait compute_score() une
    # fois par modèle (1 seul candidat à chaque appel) : la normalisation
    # min-max coût/latence (core/scoring._minmax_normalize) tombe alors
    # toujours à 1.0 (hi == lo avec un seul élément), donc le score affiché
    # ne reflétait aucun écart réel de coût/vitesse entre modèles. En plus,
    # settings.default_business_goal passait par erreur dans le paramètre
    # task_type de compute_score() au lieu de business_goal -> le score
    # utilisait toujours les poids "balanced", jamais l'objectif configuré.
    candidate_names = [e.name for e in entries]
    task_affinity = {name: avg_history_by_model[name] for name in candidate_names}

    # BUG (fix, gpu_load toujours à 0%) : current_gpu_load() lit un cache
    # (_native_cache dans core/live_load.py) qui n'est rempli QUE par
    # refresh_native_load() — et cette fonction n'était appelée NULLE PART
    # dans le vrai chemin d'exécution (seulement dans les tests). Résultat :
    # le cache restait vide en permanence, et current_gpu_load() retombait
    # systématiquement sur le compteur interne _active (souvent 0 entre deux
    # requêtes) — d'où le "0%" affiché sur TOUTES les cartes modèle du
    # dashboard, y compris en mode vLLM où de vraies métriques Prometheus
    # sont pourtant exposées par chaque serveur. On rafraîchit ici, en
    # parallèle pour toutes les entrées, juste avant de lire gpu_utilization.
    # Ne rafraîchir les métriques natives vLLM QUE si le mode courant est
    # "vllm". En mode Groq, `entries` contient ~340 modèles (registre
    # complet) — lancer un appel HTTP /metrics en parallèle vers chacun
    # d'eux à CHAQUE GET /models rend l'appel très lent et peut bloquer
    # d'autres routes derrière lui.
    if get_backend_mode() == "vllm":
        endpoints = get_model_endpoints()
        await asyncio.gather(
            *[
                live_load.refresh_native_load(e.name, e.endpoint_url or endpoints.get(e.name))
                for e in entries
            ],
            return_exceptions=True,
        )
    live_health = {
        e.name: {
            "latency_ms": (e.avg_latency_s or 0.5) * 1000.0,
            "cost_per_1k_tokens": e.cost_per_1k_usd if e.cost_per_1k_usd is not None else 0.005,
            "gpu_utilization": live_load.current_gpu_load(e.name),
        }
        for e in entries
    }
    scores_by_model = scoring_engine.score_models(
        candidate_models=candidate_names,
        task_affinity=task_affinity,
        live_health=live_health,
        business_objective=settings.default_business_goal,
    )

    models = []
    for entry in entries:
        models.append(
            {
                "name": entry.name,
                "status": entry.availability,
                "source": entry.source,
                "domain": entry.domain,
                "size": entry.size,
                "quality": entry.quality,
                "latency": entry.latency,
                "cost": entry.cost,
                "cost_per_1k_usd": entry.cost_per_1k_usd,
                "avg_latency_s": entry.avg_latency_s,
                "gpu_load": live_load.current_gpu_load(entry.name),
                "gpu_load_baseline": entry.gpu_load_baseline,
                "history": avg_history_by_model[entry.name],
                "score_default_goal": scores_by_model.get(entry.name, 0.0),
                "requests_total": n_requests_by_model[entry.name],
                "checked_at": entry.checked_at.isoformat() if entry.checked_at else None,
                "last_latency_ms": entry.last_latency_ms,
            }
        )
    return {
        "models": models,
        # BUG 3 (fix) : dérivé des poids RÉELLEMENT utilisés par le calcul
        # (scoring_engine.objective_weights), voir core.scoring.weights_by_goal_display.
        "weights_by_goal": weights_by_goal_display(scoring_engine),
        "openrouter_key_configured": bool(settings.openrouter_api_key),
    }


@app.post("/models/register", response_model=ModelRegisterResponse)
async def register_new_model(
    payload: ModelRegisterRequest, db: Session = Depends(get_db)
) -> ModelRegisterResponse:
    entry = register_model(
        db,
        {
            "name": payload.name,
            "api_name": payload.api_name or payload.name,
            "endpoint_url": payload.endpoint_url,
            "domain": payload.domain,
            "size": payload.size,
            "quality": payload.quality,
            "latency": payload.latency,
            "cost": payload.cost,
            "gpu_load_baseline": payload.gpu_load_baseline,
            "cost_per_1k_usd": payload.cost_per_1k_usd,
            "avg_latency_s": payload.avg_latency_s,
            "availability": "online",
            "source": "manual",
        },
    )
    return ModelRegisterResponse(
        name=entry.name,
        message=f"Modèle '{entry.name}' enregistré.",
    )


@app.patch("/models/{model_name:path}/domain", response_model=ModelRegisterResponse)
async def update_model_domain(
    model_name: str, payload: ModelDomainUpdateRequest, db: Session = Depends(get_db)
) -> ModelRegisterResponse:
    """Précise le `domain` déclaré d'un modèle déjà dans le registre —
    utile notamment après une découverte automatique (/models/discover),
    qui ne peut pas deviner la spécialité réelle d'un modèle à partir de
    son seul id et lui assigne donc "general" par défaut. Une description
    précise ici (ex: "génération et débogage de code informatique") est ce
    qui permet au mécanisme sémantique de bien router "code", "résumé",
    "explications", etc. vers le bon modèle."""
    entry = db.get(ModelRegistryEntry, model_name)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Modèle '{model_name}' introuvable dans le registre.")
    entry.domain = payload.domain
    db.commit()
    return ModelRegisterResponse(
        name=entry.name,
        message=f"Domaine de '{entry.name}' mis à jour : \"{entry.domain}\".",
    )


@app.post("/models/discover")
async def discover_models(
    skip_existing: bool = Query(True),
    db: Session = Depends(get_db),
) -> dict:
    result = await discover_all(db)
    existing_names = {row.name for row in list_registry(db, only_available=False)}

    registered, skipped = [], []
    for model in result["models"]:
        if skip_existing and model["name"] in existing_names:
            skipped.append(model["name"])
            continue
        entry = dict(model)
        if entry.get("source") == "openrouter" and not settings.openrouter_api_key:
            entry["availability"] = "offline"
        else:
            entry["availability"] = "online"
        register_model(db, entry)
        registered.append(model["name"])

    return {"registered": registered, "skipped": skipped, "total_found": len(result["models"]), "errors": result["errors"]}


@app.post("/models/health-check")
async def run_health_check(db: Session = Depends(get_db)) -> dict:
    status_by_name = await check_all_models(db)
    offline = [name for name, status in status_by_name.items() if status == "offline"]
    return {"checked": len(status_by_name), "offline": offline, "status": status_by_name}


@app.get("/decisions")
async def list_decisions(
    limit: int = Query(50, ge=1, le=500),
    all_modes: bool = Query(
        False,
        description=(
            "Par défaut, ne renvoie que les décisions du mode backend "
            "courant (groq ou vllm). Passe à true pour voir l'historique "
            "complet toutes époques/modes confondus (ex: page Logs)."
        ),
    ),
    db: Session = Depends(get_db),
) -> dict:
    query = db.query(Decision).order_by(Decision.timestamp.desc())
    if not all_modes:
        # Même logique que "Activité récente" côté Vue d'ensemble : en
        # mode vLLM, on ne veut voir QUE les décisions réellement servies
        # par les 3 modèles vLLM Azure, pas d'anciennes décisions
        # OpenRouter/Groq d'un mode précédent (c'était le bug visible sur
        # la capture : codestral-2508/qwen3-coder-next alors que le
        # toggle affichait "vLLM").
        query = query.filter(Decision.backend_mode == get_backend_mode())
    rows = query.limit(limit).all()
    return {
        "backend_mode": get_backend_mode(),
        "decisions": [
            {
                "id": r.id,
                "timestamp": r.timestamp.isoformat() if r.timestamp else None,
                "task_type": r.task_type,
                "business_goal": r.business_goal,
                "chosen_model": r.chosen_model,
                "score": r.score,
                "latency_ms": r.latency_ms,
                "cost": r.cost,
                "quality_estimate": r.quality_estimate,
                "reasoning": r.reasoning,
                "decision_source": r.decision_source,
                "global_utility_score": r.global_utility_score,
                "verdict": r.verdict,
                "semantic_neighbors": r.semantic_neighbors,
                "user_feedback": r.user_feedback,
                "backend_mode": r.backend_mode,
            }
            for r in rows
        ]
    }


CHAT_MLOPS_SYSTEM_PROMPT = """Tu es le Chatbot MLOps d'un routeur LLM..."""


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    context, source_ids = build_chat_context(db, payload.question)
    user_prompt = f'Question : "{payload.question}"\n\nCONTEXTE :\n{context}'
    try:
        answer = await ask_llm_text(CHAT_MLOPS_SYSTEM_PROMPT, user_prompt, max_tokens=400)
        source = "llm"
    except ReasoningError:
        answer = f"Le LLM est indisponible. Contexte brut :\n\n{context}"
        source = "context_only_fallback"
    return ChatResponse(answer=answer, source_decision_ids=source_ids, source=source)


# =====================================================================
# NOUVELLES ROUTES SÉCURISÉES CONTRE LES CRASHES DES FOURNISSEURS API
# =====================================================================

ARENA_TASK_TYPE = "arena_battle"


def _arena_skill_score(db: Session, model_name: str, fallback_quality: float) -> float:
    """Score de niveau utilisé pour l'appariement Arena.

    Priorité au score H (historique des votes humains, table history_scores,
    task_type="arena_battle"). Si le modèle n'a encore aucun vote enregistré
    (cold start), on retombe sur son score `quality` statique du registre.
    """
    row = (
        db.query(HistoryScore)
        .filter(HistoryScore.model_name == model_name, HistoryScore.task_type == ARENA_TASK_TYPE)
        .first()
    )
    return row.score if row is not None else fallback_quality


def select_arena_pair(db: Session, models: list[ModelRegistryEntry]) -> tuple[ModelRegistryEntry, ModelRegistryEntry]:
    """Choisit 2 modèles de niveau proche parmi les modèles disponibles.

    1. Calcule un score de niveau par modèle (H arena si dispo, sinon `quality`).
    2. Trie les modèles par score et ne considère que les paires *adjacentes*
       dans ce classement (= les paires les plus proches en niveau possible).
    3. Tire une paire au hasard parmi ces paires adjacentes, en donnant plus
       de poids aux paires les plus proches en score (évite de rejouer
       systématiquement le même duo à chaque combat).
    4. Randomise également le côté A/B pour ne pas biaiser le vote.
    """
    scored = sorted(
        ((m, _arena_skill_score(db, m.name, m.quality or 0.5)) for m in models),
        key=lambda pair: pair[1],
    )

    candidates = []
    weights = []
    for (model_x, score_x), (model_y, score_y) in zip(scored, scored[1:]):
        diff = abs(score_x - score_y)
        candidates.append((model_x, model_y))
        weights.append(1.0 / (diff + 0.01))  # + petite constante pour éviter la division par 0

    model_1, model_2 = random.choices(candidates, weights=weights, k=1)[0]
    return (model_1, model_2) if random.random() < 0.5 else (model_2, model_1)


@app.post("/arena")
async def arena_battle(payload: ArenaRequest, db: Session = Depends(get_db)) -> dict:
    """Envoie une requête à 2 modèles en parallèle et capture proprement les erreurs 400/500."""
    models = list_registry(db, only_available=True)
    if len(models) < 2:
        raise HTTPException(status_code=400, detail="Au moins 2 modèles en ligne requis")

    if payload.model_a and payload.model_b:
        # Choix explicite (ex. appel API direct) : on respecte la demande.
        model_entry_a = next((m for m in models if m.name == payload.model_a), models[0])
        model_entry_b = next((m for m in models if m.name == payload.model_b), models[1])
    else:
        # Mode Arena normal (frontend n'envoie pas de noms) : appariement
        # automatique par niveau proche.
        model_entry_a, model_entry_b = select_arena_pair(db, models)
    
    # Préparation des tâches asynchrones
    task_a = vllm_client.chat_completion(
        model_entry_a.name, 
        payload.prompt,
        base_url=model_entry_a.endpoint_url,
        api_model_name=model_entry_a.api_name
    )
    task_b = vllm_client.chat_completion(
        model_entry_b.name, 
        payload.prompt,
        base_url=model_entry_b.endpoint_url,
        api_model_name=model_entry_b.api_name
    )
    
    # return_exceptions=True empêche httpx.HTTPStatusError de faire crasher le routeur global
    results = await asyncio.gather(task_a, task_b, return_exceptions=True)
    res_a, res_b = results[0], results[1]
    
    # Extraction / Formatage de la réponse du Modèle A
    if isinstance(res_a, Exception):
        response_a = f"⚠️ Erreur API ({model_entry_a.name}) : Nom de modèle rejeté (400 Bad Request) ou clé incorrecte sur {model_entry_a.source}."
        latency_a = 0.0
    else:
        response_a = res_a["text"]
        latency_a = res_a["latency_ms"]
        
    # Extraction / Formatage de la réponse du Modèle B
    if isinstance(res_b, Exception):
        response_b = f"⚠️ Erreur API ({model_entry_b.name}) : Nom de modèle rejeté (400 Bad Request) ou clé incorrecte sur {model_entry_b.source}."
        latency_b = 0.0
    else:
        response_b = res_b["text"]
        latency_b = res_b["latency_ms"]

    return {
        "task_type": "arena_battle",
        "model_a": {
            "name": model_entry_a.name,
            "response": response_a,
            "latency_ms": latency_a
        },
        "model_b": {
            "name": model_entry_b.name,
            "response": response_b,
            "latency_ms": latency_b
        }
    }

@app.post("/arena/vote")
async def arena_vote(payload: ArenaVoteRequest, db: Session = Depends(get_db)) -> dict:
    """Enregistre le vote humain et met à jour l'historique EMA du vainqueur."""
    if payload.winner not in ["model_a", "model_b", "tie"]:
        raise HTTPException(status_code=400, detail="Vainqueur invalide")
        
    score_a = 1.0 if payload.winner == "model_a" else (0.5 if payload.winner == "tie" else 0.2)
    score_b = 1.0 if payload.winner == "model_b" else (0.5 if payload.winner == "tie" else 0.2)
    
    # 1. Récupération dynamique et sécurisée des paramètres requis depuis tes settings
    alpha_val = getattr(settings, "history_alpha", getattr(settings, "history_ema_alpha", 0.2))
    seed_val = getattr(settings, "history_seed_score", 0.5)
    
    # 2. Appel de la fonction d'origine avec l'ensemble des arguments attendus
    update_history_ema(
        db, 
        payload.model_a, 
        payload.task_type, 
        score_a, 
        alpha=alpha_val, 
        seed_score=seed_val
    )
    update_history_ema(
        db, 
        payload.model_b, 
        payload.task_type, 
        score_b, 
        alpha=alpha_val, 
        seed_score=seed_val
    )
    
    return {"status": "ok", "message": "Vote enregistré et historique mis à jour"}

@app.get("/savings")
async def get_savings(days: int = 30, db: Session = Depends(get_db)) -> dict:
    return get_savings_summary(db, days)

@app.post("/simulate-policy")
async def run_policy_simulation(payload: SimulatePolicyRequest, db: Session = Depends(get_db)) -> dict:
    return simulate_policy(db, payload.business_goal, payload.custom_weights, payload.limit)

@app.post("/decisions/{decision_id}/replay")
async def replay_decision(decision_id: int, db: Session = Depends(get_db)) -> dict:
    prompt = get_experience_prompt(db, decision_id)
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt non trouvé")
    return {"prompt": prompt}


@app.post("/decisions/{decision_id}/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    decision_id: int, payload: FeedbackRequest, db: Session = Depends(get_db)
) -> FeedbackResponse:
    """Feedback humain explicite (👍/👎) sur une décision passée.

    Contrairement à `quality_estimate` (proxy longueur ou juge LLM,
    automatiques), c'est ici un humain qui juge la réponse réelle — le
    signal le plus fiable dont dispose le système. Le feedback est :
    1. persisté sur la décision (traçabilité, page Logs) ;
    2. injecté dans le score historique H du couple (modèle, tâche) via une
       EMA dédiée, avec un alpha plus conservateur (`feedback_alpha`, 0.9 par
       défaut) que l'apprentissage automatique (`adaptation_alpha`, 0.8) —
       un seul clic humain ne doit pas swinguer trop fort un score déjà
       construit sur des dizaines de requêtes automatiques.
    """
    decision = get_decision(db, decision_id)
    if decision is None:
        raise HTTPException(status_code=404, detail="Décision non trouvée")

    updated = record_feedback(db, decision_id, payload.feedback)
    performance = 1.0 if payload.feedback == "up" else 0.0

    history_row = update_history_ema(
        db,
        model_name=decision.chosen_model,
        task_type=decision.task_type,
        performance=performance,
        alpha=settings.feedback_alpha,
        seed_score=settings.history_seed_score,
    )

    return FeedbackResponse(
        decision_id=updated.id,
        chosen_model=updated.chosen_model,
        task_type=updated.task_type,
        user_feedback=updated.user_feedback,
        updated_history_score=history_row.score,
    )


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)