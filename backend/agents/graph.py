"""
agents/graph.py — assemble les agents dans le graphe LangGraph :

    Analyse -> Décision -> Exécution (vLLM ou HF Image) -> Monitoring -> Evaluation -> Adaptation
"""
from __future__ import annotations

import inspect
import logging
from typing import Any, Dict

import httpx
from langgraph.graph import END, StateGraph
from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

from agents.agent_adaptation import agent_adaptation
from agents.agent_analyse import analyze_query_node
from agents.agent_decision import decision_routing_node
from agents.agent_evaluation import evaluation_node
from agents.agent_monitoring import monitoring_node, ROUTING_ERRORS_TOTAL

from agents.state import RouterState as RoutingState, RouterState
from core import live_load
from core.config import get_model_endpoints
from core.database import ModelRegistryEntry
from core.model_capabilities import capabilities_for
from core.providers import detect_provider, detect_image_provider
from core.vllm_client import vllm_client
from core.hf_image_client import hf_image_client
from core.image_fallback import generate_image_pollinations


def build_graph(db: Session):
    async def _call_node(func: Any, state: RouterState, **kwargs) -> RouterState:
        if inspect.iscoroutinefunction(func):
            return await func(state, **kwargs)
        return func(state, **kwargs)

    async def _analyse_node(state: RouterState) -> RouterState:
        return await _call_node(analyze_query_node, state, db=db)

    async def _decision_node(state: RouterState) -> RouterState:
        return await _call_node(decision_routing_node, state, db=db)

    async def _execution_node(state: RouterState) -> dict:
        """Envoie la requête au modèle choisi. Si le modèle a la capacité
        `image_generation`, appelle l'API HF Inference (pas de protocole
        chat) ; sinon, comportement inchangé (vLLM/Groq chat completion
        avec repli automatique sur le candidat suivant en cas d'échec).

        NOUVEAU : chaque chemin détecte et propage le fournisseur RÉEL
        (`provider`, voir core/providers.py) déduit de l'URL effectivement
        appelée — pas du nom du modèle, qui est identique dans les deux
        modes du toggle dashboard Groq/vLLM. Ce label est utilisé pour le
        compteur d'erreurs ET pour le sélecteur dynamique côté Grafana.
        """
        original_chosen = state.get("chosen_model") or state.get("selected_model") or "llama-3.1-8b"
        prompt_text = state.get("prompt") or state.get("query") or ""

        registry_entry = db.get(ModelRegistryEntry, original_chosen) if hasattr(ModelRegistryEntry, "__table__") else None
        caps = capabilities_for(original_chosen)

        # --- Chemin génération d'image : pas de repli multi-modèle ici,
        # (un seul candidat capable existe généralement) mais on garde une
        # erreur claire en cas d'échec plutôt qu'un crash silencieux. ------
        if "image_generation" in caps:
            api_model_name = getattr(registry_entry, "api_name", None) or original_chosen
            fallback_used = False
            try:
                img_result = await hf_image_client.generate_image(
                    model_ref=api_model_name, prompt=prompt_text
                )
            except Exception as primary_exc:
                # HF indisponible pour une raison quelconque (crédits épuisés,
                # panne fournisseur tiers persistante malgré le retry déjà
                # tenté dans hf_image_client, etc.) : on bascule sur
                # Pollinations.ai (gratuit, sans clé API) plutôt que de
                # laisser planter toute la requête en 500.
                logger.warning(
                    "Échec génération image sur %s (%s) — bascule sur le "
                    "repli Pollinations.ai.",
                    original_chosen, primary_exc,
                )
                ROUTING_ERRORS_TOTAL.labels(
                    model=original_chosen,
                    error_type="image_primary_failed",
                    provider=detect_image_provider(fallback_used=False),
                ).inc()
                try:
                    img_result = await generate_image_pollinations(prompt_text)
                    fallback_used = True
                except Exception as fallback_exc:
                    # Les deux fournisseurs ont échoué : on dégrade
                    # proprement (réponse 200 avec message explicite) plutôt
                    # que de renvoyer un 500 brut côté UI.
                    logger.error(
                        "Échec image sur %s ET sur le repli Pollinations : %s",
                        original_chosen, fallback_exc,
                    )
                    ROUTING_ERRORS_TOTAL.labels(
                        model="pollinations-fallback",
                        error_type="image_fallback_failed",
                        provider=detect_image_provider(fallback_used=True),
                    ).inc()
                    return {
                        **state,
                        "_exec_result": {
                            "text": (
                                "Génération d'image indisponible pour le moment : "
                                "le fournisseur principal (Hugging Face) et le "
                                f"repli gratuit ont tous deux échoué. Détail : {primary_exc}"
                            ),
                            "latency_ms": 0.0,
                            "usage": {"total_tokens": 0},
                            "is_image": False,
                            "image_cost_usd": 0.0,
                        },
                        "execution_attempts": [
                            {"model": original_chosen, "ok": False, "error": str(primary_exc)},
                            {"model": "pollinations-fallback", "ok": False, "error": str(fallback_exc)},
                        ],
                        "execution_fallback_used": True,
                        "chosen_model": original_chosen,
                        "selected_model": original_chosen,
                        "provider": detect_image_provider(fallback_used=True),
                    }

            effective_model = "pollinations-fallback" if fallback_used else original_chosen
            provider = detect_image_provider(fallback_used)
            data_uri = f"data:{img_result['mime_type']};base64,{img_result['image_base64']}"
            return {
                **state,
                "_exec_result": {
                    "text": data_uri,
                    "latency_ms": img_result["latency_ms"],
                    "usage": {"total_tokens": 0},
                    "is_image": True,
                    "image_cost_usd": 0.0 if fallback_used else (
                        registry_entry.cost_per_1k_usd if registry_entry else 0.04
                    ),
                },
                "execution_attempts": [
                    {"model": effective_model, "ok": True, "error": None}
                ],
                "execution_fallback_used": fallback_used,
                "chosen_model": effective_model,
                "selected_model": effective_model,
                "provider": provider,
            }

        # --- Chemin normal : chat completion (comportement inchangé,
        # + résolution explicite du provider par candidat) --------------
        score_breakdown = state.get("score_breakdown") or []
        scores_map = state.get("scores") or {}

        ranked_order = [b["model_name"] for b in score_breakdown if isinstance(b, dict) and "model_name" in b]
        if not ranked_order and isinstance(scores_map, dict):
            ranked_order = sorted(scores_map.keys(), key=lambda k: scores_map[k], reverse=True)

        attempt_order: list[str] = []
        for m in [original_chosen, *ranked_order, *state.get("candidate_models", [])]:
            if m and m not in attempt_order:
                attempt_order.append(m)

        attempts_log: list[dict] = []
        last_exc: Exception | None = None

        for model in attempt_order:
            entry = db.get(ModelRegistryEntry, model) if hasattr(ModelRegistryEntry, "__table__") else None
            base_url = getattr(entry, "endpoint_url", None)
            api_model_name = getattr(entry, "api_name", None)

            # Le provider doit être déduit de l'URL RÉELLEMENT résolue pour
            # cette tentative, pas du nom du modèle : sans ce repli explicite
            # sur get_model_endpoints(), un candidat sans entrée registry
            # (les 3 modèles bootstrap) se retrouverait avec base_url=None
            # et un provider "unknown" alors que vllm_client, lui, résout
            # correctement le même endpoint en interne.
            resolved_base_url = base_url or get_model_endpoints().get(model)
            provider = detect_provider(resolved_base_url)

            await live_load.acquire(model)
            try:
                exec_result = await vllm_client.chat_completion(
                    model_name=model, prompt=prompt_text, base_url=base_url, api_model_name=api_model_name,
                )
            except Exception as exc:
                attempts_log.append({"model": model, "ok": False, "error": str(exc)})
                last_exc = exc
                logger.warning("Échec d'exécution sur %s, repli en cours : %s", model, exc)
                ROUTING_ERRORS_TOTAL.labels(
                    model=model, error_type="http_error", provider=provider
                ).inc()
                if entry is not None and hasattr(entry, "availability"):
                    entry.availability = "offline"
                    try:
                        db.commit()
                    except Exception:
                        db.rollback()
                continue
            finally:
                await live_load.release(model)

            # BUG (fix) : une réponse vide/None n'est PAS une réussite,
            # même si l'appel HTTP a réussi sans exception. Avant ce
            # correctif, ce cas était marqué "ok: True" et retourné tel
            # quel — le modèle scoré comme "optimal" sur le papier pouvait
            # renvoyer un texte vide (ex: content: null d'un fournisseur,
            # réponse tronquée, filtre de contenu silencieux...) sans que
            # le routeur ne tente le candidat suivant. Constaté en test
            # réel : objectif "vitesse", modèle top-score exécuté "avec
            # succès" mais sans aucun texte de réponse. On traite
            # désormais une réponse vide comme un échec d'exécution, avec
            # repli sur le candidat suivant — exactement le même mécanisme
            # que pour une erreur HTTP.
            response_text = (exec_result or {}).get("text") or ""
            if not response_text.strip():
                empty_note = "réponse vide reçue du fournisseur (contenu null/vide)"
                attempts_log.append({"model": model, "ok": False, "error": empty_note})
                last_exc = RuntimeError(empty_note)
                logger.warning("Réponse vide sur %s, repli en cours : %s", model, empty_note)
                ROUTING_ERRORS_TOTAL.labels(
                    model=model, error_type="empty_response", provider=provider
                ).inc()
                continue

            attempts_log.append({"model": model, "ok": True, "error": None})
            fallback_used = model != original_chosen

            new_state = {
                **state,
                "_exec_result": exec_result,
                "execution_attempts": attempts_log,
                "execution_fallback_used": fallback_used,
                "chosen_model": model,
                "selected_model": model,
                "provider": provider,
            }

            if fallback_used:
                fallback_note = f"\n[Repli exécution] {original_chosen} injoignable — bascule automatique sur {model}."
                existing_reasoning = state.get("decision_reasoning") or state.get("routing_reason") or ""
                new_state["decision_reasoning"] = existing_reasoning + fallback_note
                new_state["routing_reason"] = existing_reasoning + fallback_note

            return new_state

        raise last_exc if last_exc is not None else RuntimeError(
            "Aucun modèle candidat disponible pour exécuter la requête."
        )

    async def _monitoring_node(state: RouterState) -> RouterState:
        exec_result = state.get("_exec_result")
        return await _call_node(monitoring_node, state, exec_result=exec_result, db=db)

    async def _evaluation_node(state: RouterState) -> RouterState:
        return await _call_node(evaluation_node, state)

    async def _adaptation_node(state: RouterState) -> RouterState:
        return await _call_node(agent_adaptation, state, db=db)

    graph = StateGraph(RouterState)
    graph.add_node("analyse", _analyse_node)
    graph.add_node("decision", _decision_node)
    graph.add_node("execution", _execution_node)
    graph.add_node("monitoring", _monitoring_node)
    graph.add_node("evaluate_step", _evaluation_node)
    graph.add_node("adaptation", _adaptation_node)

    graph.set_entry_point("analyse")
    graph.add_edge("analyse", "decision")
    graph.add_edge("decision", "execution")
    graph.add_edge("execution", "monitoring")
    graph.add_edge("monitoring", "evaluate_step")
    graph.add_edge("evaluate_step", "adaptation")
    graph.add_edge("adaptation", END)

    return graph.compile()


async def run_routing_cycle(
    prompt: str,
    business_goal: str = "balanced",
    db: Session | None = None,
    custom_weights: dict[str, float] | None = None,
    content_type_hint: str | None = None,
) -> RouterState:
    compiled_graph = build_graph(db)
    initial_state: RouterState = {
        "prompt": prompt,
        "query": prompt,
        "business_goal": business_goal,
        "business_objective": business_goal,
        "custom_weights": custom_weights,
        "content_type_hint": content_type_hint,
    }
    final_state = await compiled_graph.ainvoke(initial_state)
    return final_state