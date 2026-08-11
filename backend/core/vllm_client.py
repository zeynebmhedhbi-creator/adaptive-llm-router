"""
Client HTTP vers vLLM (API OpenAI-compatible : /v1/chat/completions, /v1/models).
"""
from __future__ import annotations

import time
from typing import Any

import httpx

from core.config import get_model_api_names, get_model_endpoints, get_settings

settings = get_settings()


class VLLMClient:
    def __init__(self, timeout: float = 60.0):
        self.timeout = timeout
        # NB : plus de cache self.endpoints/self.api_names ici. On les
        # relit à CHAQUE appel via get_model_endpoints()/get_model_api_names()
        # (core/config.py), qui dépendent de get_backend_mode() — un état
        # runtime modifiable via PUT /settings/backend-mode. Si on les
        # figeait au constructeur, le toggle Groq/vLLM du dashboard
        # n'aurait plus aucun effet tant que uvicorn ne serait pas relancé.

    async def list_models(self, model_name: str) -> list[str]:
        """Appelle GET /v1/models sur le serveur qui héberge `model_name`.

        Correspond à la preuve de la slide 25 (endpoint /v1/models).
        """
        base_url = get_model_endpoints()[model_name]
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(f"{base_url}/models")
            resp.raise_for_status()
            data = resp.json()
            return [m["id"] for m in data.get("data", [])]

    async def chat_completion(
        self,
        model_name: str,
        prompt: str,
        max_tokens: int = 512,
        temperature: float = 0.7,
        base_url: str | None = None,
        api_model_name: str | None = None,
    ) -> dict[str, Any]:
        """Envoie une requête de chat completion et mesure la latence réelle.

        `base_url`/`api_model_name` permettent d'appeler un modèle enregistré
        dynamiquement via le Model Registry (section 6.5, POST
        /models/register) avec son propre endpoint et son propre nom d'API,
        sans qu'aucun code de ce client n'ait besoin d'être modifié. Si non
        fournis, on retombe sur les endpoints courants de core.config (les 3
        modèles du bootstrap, résolus selon le mode Groq/vLLM en cours).

        Renvoie un dict {"text": str, "latency_ms": float, "usage": dict}.
        """
        base_url = base_url or get_model_endpoints().get(model_name)
        if not base_url:
            raise ValueError(f"Pas d'endpoint vLLM configuré pour {model_name}")

        api_model_name = api_model_name or get_model_api_names().get(model_name, model_name)
        payload = {
            "model": api_model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        # Un modèle découvert via OpenRouter (core.discovery) a besoin de sa
        # propre clé — la clé VLLM_API_KEY n'est valable que pour le
        # fournisseur "provider" par défaut (vLLM local / Groq).
        api_key = settings.vllm_api_key
        if "openrouter.ai" in base_url and settings.openrouter_api_key:
            api_key = settings.openrouter_api_key
        elif "groq.com" not in base_url and "openrouter.ai" not in base_url:
            # Vrai serveur vLLM (Colab/ngrok, VM Azure...) : pas d'auth par
            # défaut côté vLLM (--api-key non configuré côté start_vllm.sh).
            # Envoyer la clé Groq ici n'aurait aucun sens et prêterait à
            # confusion en debug.
            api_key = "not-needed"
        headers = {"Authorization": f"Bearer {api_key}"}

        start = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{base_url}/chat/completions", json=payload, headers=headers
            )
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - start) * 1000

        text = data["choices"][0]["message"]["content"]
        # BUG (fix, crash 500) : certaines API compatibles OpenAI (dont
        # OpenRouter) renvoient `content: null` quand le modèle produit un
        # tool_call au lieu d'une réponse texte, ou en cas de réponse vide
        # côté fournisseur. Sans ce garde-fou, `text=None` se propageait
        # jusqu'à RouteResponse (models/schemas.py, champ `response: str`
        # non-optionnel), provoquant une erreur de validation Pydantic et
        # un 500 Internal Server Error (que le navigateur affiche à tort
        # comme une erreur CORS, car la réponse d'erreur FastAPI n'a pas eu
        # le temps de recevoir les en-têtes CORS avant de planter).
        text = text if text is not None else ""
        usage = data.get("usage", {})

        return {"text": text, "latency_ms": latency_ms, "usage": usage}


# Instance partagée, réutilisée par les agents
vllm_client = VLLMClient()