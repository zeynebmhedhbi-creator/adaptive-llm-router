"""
core/providers.py — détection du fournisseur RÉEL derrière une requête de
routage, pour labelliser les métriques Prometheus (routing_errors_total,
routing_tokens_total, routing_quality_estimate, ...) et permettre un
sélecteur dynamique côté Grafana ("groq" vs "vllm" vs "openrouter" vs
"huggingface"/"pollinations").

Pourquoi détecter via l'URL et pas via le nom du modèle : le toggle
dashboard Groq/vLLM (core.config.get_backend_mode) fait pointer les MÊMES
noms de modèles ("llama-3-8b-instruct", etc.) vers des endpoints
complètement différents selon le mode actif. Le nom du modèle seul ne dit
donc rien du fournisseur réellement appelé au moment T — il faut inspecter
l'URL effectivement résolue (registry entry, ou repli sur
get_model_endpoints()).
"""
from __future__ import annotations

# Valeurs stables utilisées comme label Prometheus `provider` ET comme
# valeurs du sélecteur Grafana (monitoring/grafana/dashboards/routing_dashboard.json).
PROVIDER_GROQ = "groq"
PROVIDER_VLLM = "vllm"
PROVIDER_OPENROUTER = "openrouter"
PROVIDER_HUGGINGFACE = "huggingface"
PROVIDER_POLLINATIONS = "pollinations"
PROVIDER_UNKNOWN = "unknown"

KNOWN_PROVIDERS = [
    PROVIDER_GROQ,
    PROVIDER_VLLM,
    PROVIDER_OPENROUTER,
    PROVIDER_HUGGINGFACE,
    PROVIDER_POLLINATIONS,
]


def detect_provider(base_url: str | None) -> str:
    """Retourne le label de fournisseur à partir de l'URL de base
    effectivement appelée pour une requête chat completion.

    - groq.com                -> "groq"
    - openrouter.ai           -> "openrouter"
    - huggingface.co / hf.co  -> "huggingface" (cas rare en chat, surtout
      utile pour cohérence avec le chemin image)
    - tout le reste (VM Azure, localhost:8001-8003, tunnel ngrok Colab...)
      -> "vllm" (vrai serveur vLLM auto-hébergé, quel que soit l'hôte)
    """
    if not base_url:
        return PROVIDER_UNKNOWN
    url = base_url.lower()
    if "groq.com" in url:
        return PROVIDER_GROQ
    if "openrouter.ai" in url:
        return PROVIDER_OPENROUTER
    if "huggingface.co" in url or "hf.co" in url:
        return PROVIDER_HUGGINGFACE
    return PROVIDER_VLLM


def detect_image_provider(fallback_used: bool) -> str:
    """Cas particulier de la génération d'image (agents/graph.py,
    branche `image_generation`) : deux fournisseurs possibles, mais pas
    d'URL de base à inspecter côté appelant puisque hf_image_client et
    generate_image_pollinations encapsulent chacun leur propre endpoint.
    """
    return PROVIDER_POLLINATIONS if fallback_used else PROVIDER_HUGGINGFACE