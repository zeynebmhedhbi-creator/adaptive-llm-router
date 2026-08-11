"""
Agent Décision (section 5.4/5.5/5.7 du document de conception).

Rôle : choisir le meilleur modèle candidat en combinant l'objectif métier
et l'affinité tâche — SAUF quand la requête exige une capacité qu'aucun
LLM de chat ne possède (ex: génération d'image). Dans ce cas :
  1. Si le registre contient DÉJÀ un modèle avec cette capacité (provisionné
     lors d'une requête précédente, ou enregistré manuellement), on route
     directement vers lui — c'est un choix normal, pas un repli.
  2. Sinon, on déclenche le provisioning automatique (core.provisioning),
     qui enregistre immédiatement le modèle dans le registre. On route
     alors VERS CE MODÈLE FRAÎCHEMENT PROVISIONNÉ pour la requête en
     cours (pas de repli chat) si le provisioning a réussi.
  3. Seulement si le provisioning échoue (capacité inconnue de
     core.provisioning) on retombe sur le comportement transparent
     précédent : repli chat en étant honnête que ce n'est pas un choix
     spécialisé.

Flux normal (chat, pas de capacité spéciale) — routage intelligent et
adaptatif à TROIS niveaux, dans cet ordre de priorité (section 5.7) :
  a) Exploration epsilon-greedy : avec probabilité `exploration_epsilon`
     (core.config, section 2.4.b), on tire un candidat au hasard plutôt
     que le meilleur score, pour continuer à évaluer les modèles peu
     utilisés et éviter que le routeur se fige sur ses premiers choix.
  b) Raisonnement LLM (core.reasoning_llm, même pattern que
     core.task_router / core.capability_router) : le LLM reçoit les N
     meilleurs candidats du score formule (avec leurs métriques réelles :
     qualité historique, latence, coût) et choisit celui qui convient le
     mieux à CETTE requête précise et à l'objectif métier — il peut
     confirmer le meilleur score formule ou s'en écarter avec une
     justification. C'est ce qui doit produire `decision_source="llm"`.
  c) Repli formule pondérée : si le LLM échoue (timeout, JSON invalide,
     modèle halluciné hors présélection) ou si le registre ne contient
     qu'un seul candidat, on retombe sur le score composite déterministe
     (`decision_source="formula_fallback"`) — jamais de crash.
"""
from __future__ import annotations

import asyncio
import logging
import random
from typing import Dict, Any

from sqlalchemy.orm import Session

from agents.state import RouterState
from core import live_load
from core.config import get_model_endpoints, get_settings
from core.reasoning_llm import ReasoningError, ask_llm_json
from core.scoring import ScoringEngine

logger = logging.getLogger(__name__)

scoring_engine = ScoringEngine()

# BUG 4 (fix) : "llama-3.1-8b" n'existe dans AUCUNE entrée réelle du Model
# Registry (vérifié en base client — les vrais noms sont
# "llama-3.1-8b-instant" côté Groq ou
# "openrouter/meta-llama/llama-3.1-8b-instruct" côté OpenRouter). On aligne
# la constante statique sur le nom de bootstrap garanti par
# core.database.seed_model_registry_if_empty ("llama-3-8b-instruct"), et on
# préfère de toute façon un vrai modèle du registre quand il y en a un
# (voir decision_routing_node ci-dessous) : cette constante n'est utilisée
# que si le registre est totalement vide.
_FALLBACK_MODEL = "llama-3-8b-instruct"

# Nombre de candidats (les mieux classés par le score formule) présentés au
# LLM pour la décision finale. On ne lui envoie jamais TOUS les candidats :
# ça garde le prompt court/pas cher et empêche le LLM de "halluciner" un nom
# de modèle hors de toute présélection déjà filtrée (task_affinity, capacité).
_LLM_DECISION_TOP_K = 5

_DECISION_LLM_SYSTEM_PROMPT = """Tu es l'Agent Décision d'un routeur LLM \
adaptatif. On te donne la requête d'un utilisateur, le type de tâche \
détecté, l'objectif métier choisi (cost/quality/latency/balanced) et une \
courte présélection de modèles candidats déjà classés par un score formule \
(qualité historique, latence, coût, charge GPU).

Ta mission : choisir, PARMI CETTE PRÉSÉLECTION UNIQUEMENT, le modèle le \
plus adapté à cette requête précise compte tenu de l'objectif métier. Tu \
peux confirmer le meilleur score formule s'il te semble déjà optimal, ou \
choisir un autre candidat de la présélection si le contenu réel de la \
requête le justifie mieux (ex: une requête très courte et simple peut \
préférer un modèle plus rapide/moins cher même en objectif 'quality' \
modéré ; une requête technique complexe peut préférer le modèle le plus \
qualifié même en objectif 'cost' si l'écart de coût entre candidats est \
faible).

Réponds en JSON strict, sans texte avant ni après :
{"chosen_model": "<nom exact d'un des candidats listés>", "reasoning": "<une phrase courte expliquant le choix>"}
"""


async def _llm_pick_best_candidate(
    ranked_candidates: list[str],
    scores: Dict[str, float],
    live_health: Dict[str, Dict[str, float]],
    registry_by_name: dict[str, Any],
    business_objective: str,
    task_type: str,
    prompt: str,
) -> tuple[str, str]:
    """Fait raisonner le LLM sur les meilleurs candidats du score formule.

    Lève `ReasoningError` (via ask_llm_json, ou levée ici si la réponse
    pointe vers un modèle hors présélection) — à charge de l'appelant de
    retomber sur le score formule, jamais de laisser planter la requête.
    """
    top_candidates = ranked_candidates[:_LLM_DECISION_TOP_K]
    if not top_candidates:
        raise ReasoningError("Aucun candidat à soumettre au LLM de décision.")

    lines = []
    for name in top_candidates:
        entry = registry_by_name.get(name)
        quality = round(entry.quality, 3) if entry is not None and entry.quality is not None else "inconnue"
        health = live_health.get(name, {})
        lines.append(
            f"- {name}: score_formule={scores.get(name, 0.0):.4f}, "
            f"qualité_historique={quality}, "
            f"latence_ms={health.get('latency_ms', 0):.0f}, "
            f"coût_par_1k_tokens=${health.get('cost_per_1k_tokens', 0):.6f}"
        )
    candidates_desc = "\n".join(lines)

    user_prompt = (
        f"Requête utilisateur : {prompt!r}\n"
        f"Type de tâche détecté : {task_type}\n"
        f"Objectif métier : {business_objective}\n\n"
        f"Candidats présélectionnés (meilleur score formule en premier) :\n{candidates_desc}"
    )

    result = await ask_llm_json(_DECISION_LLM_SYSTEM_PROMPT, user_prompt, max_tokens=200)
    chosen = str(result.get("chosen_model", "")).strip()
    if chosen not in top_candidates:
        raise ReasoningError(
            f"Le LLM de décision a choisi '{chosen}', hors de la présélection {top_candidates}."
        )
    return chosen, str(result.get("reasoning", "")).strip()


def _build_score_breakdown(candidates, scores, live_health, registry_by_name):
    return [
        {
            "model_name": name,
            "quality": round((registry_by_name.get(name).quality if registry_by_name.get(name) else 0.5) or 0.5, 4),
            "latency": round(live_health[name]["latency_ms"], 2),
            "cost": round(live_health[name]["cost_per_1k_tokens"], 6),
            "gpu_load": round(live_health[name]["gpu_utilization"], 4),
            "history": round((registry_by_name.get(name).quality if registry_by_name.get(name) else 0.5) or 0.5, 4),
            "score": scores.get(name, 0.0),
            "task_affinity_bonus": 0.0,
        }
        for name in sorted(candidates, key=lambda n: scores.get(n, 0.0), reverse=True)
    ]


async def _live_health_for(candidates, registry_by_name, affinities):
    # BUG (fix, gpu_load toujours à 0%) : current_gpu_load() lit un cache
    # (_native_cache dans core/live_load.py) qui n'est rempli QUE par
    # refresh_native_load() — et cette fonction n'était jamais appelée dans
    # le vrai chemin de routage (seulement dans les tests). Résultat : le
    # cache restait vide en permanence, et current_gpu_load() retombait
    # systématiquement sur le compteur interne _active, qui redescend à 0
    # dès que la requête précédente est terminée (donc 0% la plupart du
    # temps, y compris en mode vLLM où de vraies métriques Prometheus sont
    # pourtant exposées par chaque serveur). On rafraîchit ici, en parallèle
    # pour tous les candidats, juste avant de construire live_health.
    #
    # base_url : priorité à entry.endpoint_url (modèle enregistré
    # dynamiquement avec sa propre URL, section Model Registry), sinon
    # get_model_endpoints() (les 3 modèles bootstrap, Groq OU vLLM Azure
    # selon get_backend_mode() courant — voir core/config.py). Pour Groq,
    # refresh_native_load() essaiera quand même /metrics, ne trouvera rien
    # (pas un serveur vLLM), et current_gpu_load() retombera proprement sur
    # gpu_load_baseline — comportement inchangé pour Groq, corrigé pour vLLM.
    endpoints = get_model_endpoints()
    await asyncio.gather(
        *[
            live_load.refresh_native_load(
                name,
                (registry_by_name.get(name).endpoint_url if registry_by_name.get(name) else None)
                or endpoints.get(name),
            )
            for name in candidates
        ],
        return_exceptions=True,
    )

    live_health: dict[str, dict[str, float]] = {}
    for name in candidates:
        entry = registry_by_name.get(name)
        if entry is not None:
            live_health[name] = {
                "latency_ms": (entry.avg_latency_s or 1.0) * 1000.0,
                "cost_per_1k_tokens": entry.cost_per_1k_usd if entry.cost_per_1k_usd is not None else 0.001,
                "gpu_utilization": live_load.current_gpu_load(name) or (entry.gpu_load_baseline or 0.2),
            }
            affinities.setdefault(name, entry.quality or 0.5)
        else:
            live_health[name] = {"latency_ms": 500.0, "cost_per_1k_tokens": 0.005, "gpu_utilization": 0.5}
            affinities.setdefault(name, 0.5)
    return live_health


async def decision_routing_node(state: RouterState, db: Session | None = None) -> Dict[str, Any]:
    candidates = list(state.get("candidate_models") or [])
    affinities: Dict[str, float] = dict(state.get("task_affinity") or {})
    business_objective = state.get("business_objective") or state.get("business_goal") or "balanced"
    task_type = state.get("domain") or state.get("task_type") or "general"

    registry_by_name: dict[str, Any] = {}
    if db is not None:
        from core.database import list_registry
        from core.model_capabilities import is_chat_completion_model

        entries = list_registry(db, only_available=True)
        registry_by_name = {e.name: e for e in entries}
        if not candidates:
            candidates = [n for n in registry_by_name if is_chat_completion_model(n)]
            for name in candidates:
                entry = registry_by_name[name]
                affinities.setdefault(name, entry.quality or 0.5)

    # BUG (fix, objectif "vitesse" incohérent) : les modèles ":free"
    # d'OpenRouter sont souvent fortement rate-limités / congestionnés en
    # pratique — leur latence réelle observée (jusqu'à 25s en test) n'a
    # aucun rapport avec la latence déclarée dans le registre, qui ne
    # reflète que des conditions idéales. Pour un objectif "latency"/
    # "speed", les exclure évite de recommander un modèle qui, en réalité,
    # est justement le plus lent des candidats disponibles. On ne les
    # exclut PAS pour les autres objectifs (cost/quality/balanced), où un
    # modèle gratuit reste un choix légitime malgré une latence variable.
    if business_objective in ("latency", "speed") and len(candidates) > 1:
        non_free = [n for n in candidates if ":free" not in n]
        if non_free:
            candidates = non_free

    if not candidates:
        # BUG 4 (fix) : ne jamais renvoyer un nom statique aveuglément si le
        # registre contient au moins une entrée exploitable (même hors
        # capacité "chat_completion" stricte) — un vrai nom du registre est
        # toujours préférable à une constante qui peut devenir obsolète.
        fallback_name = _FALLBACK_MODEL
        if registry_by_name:
            fallback_name = next(iter(registry_by_name))
        reason = f"Aucun modèle disponible dans le registre — repli d'urgence sur '{fallback_name}'."
        return {
            "selected_model": fallback_name,
            "chosen_model": fallback_name,
            "scores": {},
            "score_breakdown": [],
            "routing_reason": reason,
            "decision_reasoning": reason,
            "decision_source": "emergency_fallback",
            "history_before": get_settings().history_seed_score,  # BUG (fix) : baseline harmonisee avec agent_evaluation.py (etait 0.5 ici, 0.27 la-bas)
        }

    capability_gap = bool(state.get("capability_gap"))
    required_capability = state.get("required_capability")

    # --- Capacité spéciale requise (image, audio...) --------------------
    # Important : on route vers ce bloc dès que la TÂCHE exige une capacité
    # spéciale (required_capability est défini), que le registre ait déjà
    # ou non un modèle qui la possède. `capability_gap` ne dit pas "la tâche
    # a besoin d'une capacité spéciale" — il dit "le registre a un trou à
    # combler MAINTENANT". Une fois le modèle provisionné lors d'une requête
    # précédente, capability_gap redevient False alors que la tâche exige
    # toujours cette capacité : il ne faut PAS retomber sur le flux normal
    # (qui traiterait Stable Diffusion comme un candidat "chat" perdant
    # face à un LLM de chat sur la vitesse/coût, alors que ce dernier ne
    # peut même pas générer d'image).
    if required_capability and db is not None:
        from core.model_capabilities import filter_models_by_capability
        from core.database import list_registry as _list_registry

        # Le registre a pu changer depuis l'analyse (provisioning d'une
        # requête précédente) : on relit à jour avant de décider.
        fresh_entries = _list_registry(db, only_available=True)
        fresh_by_name = {e.name: e for e in fresh_entries}
        capable_models = filter_models_by_capability(list(fresh_by_name.keys()), required_capability)

        if not capable_models:
            # Rien dans le registre : on tente le provisioning maintenant.
            from core.provisioning import trigger_capability_provisioning

            detection_source = state.get("capability_detection_source") or "inconnue"
            job = trigger_capability_provisioning(required_capability, task_type, db=db)

            if job.status == "provisioned" and job.candidate_model_ref:
                fresh_entries = _list_registry(db, only_available=True)
                fresh_by_name = {e.name: e for e in fresh_entries}
                capable_models = filter_models_by_capability(list(fresh_by_name.keys()), required_capability)

            if not capable_models:
                # Provisioning impossible (capacité inconnue) : repli
                # transparent sur le meilleur généraliste texte, honnête
                # sur le fait que ce n'est pas un choix spécialisé.
                selected_model = candidates[0]
                reason = (
                    f"Capacité requise détectée : '{required_capability}' (méthode : {detection_source}). "
                    f"Aucun backend d'exécution connu pour cette capacité ({job.note}). "
                    f"Repli transparent sur '{selected_model}' — ce n'est PAS un modèle "
                    "spécialisé pour cette tâche."
                )
                live_health = await _live_health_for(candidates, registry_by_name, affinities)
                scores = scoring_engine.score_models(
                    candidate_models=candidates, task_affinity=affinities,
                    live_health=live_health, business_objective=business_objective,
                )
                return {
                    "selected_model": selected_model,
                    "chosen_model": selected_model,
                    "scores": scores,
                    "score_breakdown": _build_score_breakdown(candidates, scores, live_health, registry_by_name),
                    "routing_reason": reason,
                    "decision_reasoning": reason,
                    "decision_source": "capability_gap_no_backend",
                    "history_before": get_settings().history_seed_score,  # BUG (fix) : baseline harmonisee avec agent_evaluation.py (etait 0.5 ici, 0.27 la-bas)
                    "capability_gap": True,
                    "provisioning_job_id": job.id,
                }

        # On a (maintenant) au moins un modèle capable : c'est un choix
        # RÉEL, pas un repli. On score parmi ces candidats capables.
        live_health = await _live_health_for(capable_models, fresh_by_name, affinities)
        scores = scoring_engine.score_models(
            candidate_models=capable_models, task_affinity=affinities,
            live_health=live_health, business_objective=business_objective,
        )
        selected_model = max(scores, key=scores.get) if scores else capable_models[0]
        history_before = get_settings().history_seed_score  # BUG (fix) : baseline harmonisee avec agent_evaluation.py (etait 0.5 ici, 0.27 la-bas)
        if db is not None:
            from core.database import get_history_score
            history_before = get_history_score(db, selected_model, task_type)

        reason = (
            f"Capacité requise '{required_capability}' détectée pour la tâche '{task_type}'. "
            f"Modèle '{selected_model}' choisi — spécialisé pour cette capacité "
            f"({len(capable_models)} candidat(s) disponible(s))."
        )
        return {
            "selected_model": selected_model,
            "chosen_model": selected_model,
            "scores": scores,
            "score_breakdown": _build_score_breakdown(capable_models, scores, live_health, fresh_by_name),
            "routing_reason": reason,
            "decision_reasoning": reason,
            "decision_source": "capability_match",
            "history_before": history_before,
            "capability_gap": False,
        }

    # --- Flux normal (chat, pas de capacité spéciale) --------------------
    live_health = await _live_health_for(candidates, registry_by_name, affinities)
    scores = scoring_engine.score_models(
        candidate_models=candidates, task_affinity=affinities,
        live_health=live_health, business_objective=business_objective,
    )
    ranked_candidates = sorted(candidates, key=lambda n: scores.get(n, 0.0), reverse=True)
    formula_best = ranked_candidates[0] if ranked_candidates else candidates[0]
    prompt_text = state.get("prompt") or state.get("query") or ""

    settings = get_settings()
    llm_reasoning_text: str | None = None
    llm_error: str | None = None

    # a) Exploration epsilon-greedy (section 5.7/2.4.b) : uniquement s'il y a
    #    un vrai choix à faire (>1 candidat), sinon inutile de tirer au sort.
    if len(candidates) > 1 and random.random() < max(0.0, min(1.0, settings.exploration_epsilon)):
        selected_model = random.choice(candidates)
        decision_source = "exploration"
        reason = (
            f"Tirage d'exploration epsilon-greedy (ε={settings.exploration_epsilon}) : "
            f"'{selected_model}' sélectionné au hasard parmi {len(candidates)} modèle(s) candidat(s) "
            "pour continuer à évaluer les modèles peu utilisés, plutôt que le meilleur score formule "
            f"('{formula_best}')."
        )
    elif len(candidates) > 1:
        # b) Raisonnement LLM sur les meilleurs candidats du score formule.
        try:
            selected_model, llm_reasoning_text = await _llm_pick_best_candidate(
                ranked_candidates, scores, live_health, registry_by_name,
                business_objective, task_type, prompt_text,
            )
            decision_source = "llm"
            reason = (
                f"Modèle '{selected_model}' choisi par raisonnement LLM pour la tâche '{task_type}' "
                f"avec l'objectif métier '{business_objective}' (score formule : {scores.get(selected_model, 0.0)}). "
                f"Justification : {llm_reasoning_text or 'non fournie'}."
            )
        except ReasoningError as exc:
            llm_error = str(exc)
            logger.info(
                "agent_decision: raisonnement LLM indisponible (%s) — repli sur le score formule.",
                llm_error,
            )
            selected_model = formula_best
            decision_source = "formula_fallback"
            reason = (
                f"Modèle '{selected_model}' choisi pour la tâche '{task_type}' avec l'objectif "
                f"métier '{business_objective}' (score composite : {scores.get(selected_model, 0.0)}). "
                f"Affinité tâche : {affinities.get(selected_model, 0.0):.2f} — "
                f"parmi {len(candidates)} modèle(s) candidat(s) du registre. "
                f"(Raisonnement LLM indisponible : {llm_error})"
            )
    else:
        # Un seul candidat : rien à explorer ni à faire trancher par un LLM.
        selected_model = formula_best
        decision_source = "formula_fallback"
        reason = (
            f"Modèle '{selected_model}' choisi pour la tâche '{task_type}' avec l'objectif "
            f"métier '{business_objective}' (score composite : {scores.get(selected_model, 0.0)}). "
            f"Affinité tâche : {affinities.get(selected_model, 0.0):.2f} — "
            "seul candidat disponible dans le registre."
        )

    history_before = get_settings().history_seed_score  # BUG (fix) : baseline harmonisee avec agent_evaluation.py (etait 0.5 ici, 0.27 la-bas)
    if db is not None:
        from core.database import get_history_score
        history_before = get_history_score(db, selected_model, task_type)

    return {
        "selected_model": selected_model,
        "chosen_model": selected_model,
        "scores": scores,
        "score_breakdown": _build_score_breakdown(candidates, scores, live_health, registry_by_name),
        "routing_reason": reason,
        "decision_reasoning": reason,
        "decision_source": decision_source,
        "history_before": history_before,
    }