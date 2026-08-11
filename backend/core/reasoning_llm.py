"""
core/reasoning_llm.py — couche de raisonnement utilisée par les agents
"agentiques" (Analyse, Décision, Objective Parser).

Contrairement à agent_analyse.py (mots-clés) et core/scoring.py (formule
pondérée figée) qui existaient avant, ce module fait appel à un vrai LLM
(hébergé sur vLLM / Groq en attendant) pour RAISONNER sur la requête et
justifier sa décision, au lieu d'appliquer un ensemble de règles écrites
à l'avance.

Principe de robustesse : un appel LLM peut échouer (timeout, JSON invalide,
modèle halluciné) — chaque fonction ici lève une exception claire en cas
d'échec, à charge de l'appelant (agents/*) de retomber sur un plan B
déterministe (mots-clés / formule) plutôt que de planter toute la requête.
"""
from __future__ import annotations

import json
import re
from typing import Any

from core.vllm_client import vllm_client

# Modèle utilisé pour le raisonnement lui-même (rapide et pas cher — on ne
# veut pas payer le prix d'un gros modèle juste pour choisir vers quel
# modèle router).
#
# IMPORTANT : ceci doit être le nom INTERNE déclaré dans core.config
# (MODEL_PROFILES / get_model_endpoints), PAS le nom réel côté fournisseur
# (settings.model_llama). vllm_client.endpoints est indexé par nom interne ;
# c'est vllm_client qui traduit ensuite vers le vrai nom API via
# get_model_api_names(). Utiliser settings.model_llama ici faisait échouer
# CHAQUE appel de raisonnement ("Pas d'endpoint vLLM configuré pour
# llama-3.1-8b-instant"), forçant un repli permanent sur la formule pondérée
# et donnant l'impression d'un routeur statique.
#
# "qwen-2.5-7b-instruct" plutôt que "llama-3-8b-instruct" : en mode vLLM (VM
# Azure), le nom interne "llama-3-8b-instruct" est servi par TinyLlama-1.1B,
# qui échoue très souvent à produire du JSON strict ("réponds UNIQUEMENT en
# JSON") et forçait un repli quasi systématique sur la formule pondérée
# (badge "repli formule" visible sur presque chaque décision). Le nom interne
# "qwen-2.5-7b-instruct" est nettement plus fiable pour du JSON strict dans
# les deux modes : Qwen2.5-1.5B en vLLM (bien meilleur suivi d'instructions
# que TinyLlama à taille comparable), llama-3.3-70b-versatile en Groq (70B,
# plus capable que le 8B utilisé avant).
ROUTER_REASONING_MODEL = "qwen-2.5-7b-instruct"


class ReasoningError(RuntimeError):
    """Levée quand l'appel LLM échoue ou renvoie un JSON inexploitable."""


def _extract_json(text: str) -> dict[str, Any]:
    """Extrait un objet JSON d'une réponse LLM, même si elle est entourée
    de texte ou de balises ```json ... ```."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned).strip()
    cleaned = re.sub(r"```$", "", cleaned).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Dernier recours : on cherche le premier bloc { ... } dans le texte
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise ReasoningError(f"JSON invalide dans la réponse LLM : {exc}") from exc

    raise ReasoningError(f"Aucun JSON trouvé dans la réponse LLM : {text[:200]!r}")


async def ask_llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 300) -> dict[str, Any]:
    """Appelle le modèle de raisonnement et force une réponse JSON stricte.

    Lève ReasoningError si l'appel échoue ou si le JSON est inexploitable —
    ne jamais laisser une exception réseau brute remonter jusqu'à l'agent.
    """
    full_prompt = (
        f"{system_prompt}\n\n"
        f"{user_prompt}\n\n"
        "Réponds UNIQUEMENT avec un objet JSON valide, sans texte avant ni "
        "après, sans balises markdown."
    )
    try:
        result = await vllm_client.chat_completion(
            model_name=ROUTER_REASONING_MODEL,
            prompt=full_prompt,
            max_tokens=max_tokens,
            temperature=0.0,
        )
    except Exception as exc:  # noqa: BLE001 — on veut capturer tout type d'échec réseau/API
        raise ReasoningError(f"Appel LLM de raisonnement échoué : {exc}") from exc

    return _extract_json(result["text"])


async def ask_llm_text(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 500,
    temperature: float = 0.3,
) -> str:
    """Variante en texte libre de `ask_llm_json` : pas de JSON attendu ni
    forcé, utilisée par le Chatbot MLOps (POST /chat) pour produire une
    explication en langage naturel plutôt qu'une structure exploitée par un
    agent de routage. Même politique de robustesse : toute erreur réseau ou
    d'API est convertie en `ReasoningError`, jamais laissée remonter brute.
    """
    full_prompt = f"{system_prompt}\n\n{user_prompt}"
    try:
        result = await vllm_client.chat_completion(
            model_name=ROUTER_REASONING_MODEL,
            prompt=full_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
    except Exception as exc:  # noqa: BLE001 — même politique que ask_llm_json
        raise ReasoningError(f"Appel LLM de raisonnement (chat) échoué : {exc}") from exc

    return result["text"].strip()