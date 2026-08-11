"""
core/hf_image_client.py — client vers l'API Hugging Face Inference Providers
pour la génération d'images (ex: stabilityai/stable-diffusion-3.5-large).

Utilise le SDK officiel `huggingface_hub` (InferenceClient) plutôt que des
appels HTTP faits à la main : HF route désormais chaque modèle vers un
fournisseur tiers précis (fal-ai, replicate, novita, hf-inference...) selon
CE modèle, et ce mapping change dans le temps. Appeler nous-mêmes
`https://router.huggingface.co/hf-inference/models/...` codait en dur un
fournisseur qui ne sert pas tous les modèles (ex: stable-diffusion-3.5-large
est servi par fal-ai, pas hf-inference — d'où l'erreur "Model not supported
by provider hf-inference" qu'on obtenait). Le SDK, avec `provider="auto"`,
route automatiquement chaque modèle vers un fournisseur qui le sert
réellement, sans qu'on ait à maintenir cette correspondance nous-mêmes.
"""
from __future__ import annotations

import base64
import io
import logging
import time
from typing import Any

from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import set_client_factory
import httpx

from core.config import get_settings

logger = logging.getLogger(__name__)

settings = get_settings()


def _ipv4_client_factory() -> httpx.Client:
    """Force les connexions HTTP de `huggingface_hub` en IPv4 pur.

    Sur certains réseaux, la résolution/route IPv6 (souvent via NAT64) vers
    huggingface.co reste bloquée ou traîne au point de faire échouer la
    connexion (timeout ou reset TLS), alors que l'IPv4 direct fonctionne
    normalement (diagnostiqué via `curl --resolve ... <IPv4>` qui réussit
    là où la résolution DNS normale échoue). `local_address="0.0.0.0"`
    force httpcore à n'utiliser que des sockets IPv4. Sans cette factory,
    huggingface_hub crée sa propre session interne (get_session()) qui ne
    bénéficie pas de ce réglage.
    """
    transport = httpx.HTTPTransport(local_address="0.0.0.0")
    return httpx.Client(transport=transport)


set_client_factory(_ipv4_client_factory)


class HFImageClient:
    def __init__(self, timeout: float = 180.0):
        # Génération d'image = souvent plus lent qu'un chat completion,
        # d'où un timeout plus généreux par défaut.
        self.timeout = timeout

    async def generate_image(
        self,
        model_ref: str,
        prompt: str,
    ) -> dict[str, Any]:
        """Appelle le modèle text-to-image et renvoie l'image en base64.

        Renvoie un dict {"image_base64": str, "latency_ms": float,
        "mime_type": str}. Lève une exception explicite en cas d'échec —
        à charge de l'appelant (graph.py::_execution_node) de basculer
        sur un repli si besoin.
        """
        if not settings.huggingface_api_key:
            raise RuntimeError(
                "HUGGINGFACE_API_KEY manquante dans .env — impossible "
                "d'appeler l'API HF Inference pour la génération d'image."
            )

        # `InferenceClient` (huggingface_hub) est synchrone : on l'exécute
        # dans un thread pour ne pas bloquer la boucle asyncio de FastAPI.
        import asyncio

        def _call() -> "Image":  # noqa: F821 - type venant de PIL, résolu à l'exécution
            client = InferenceClient(
                provider="auto",  # laisse HF choisir un fournisseur qui sert CE modèle
                api_key=settings.huggingface_api_key,
                timeout=self.timeout,
            )
            return client.text_to_image(prompt, model=model_ref)

        # Retry avec backoff pour les erreurs 5xx : un 502/503/504 du
        # fournisseur tiers (fal-ai, replicate...) derrière router.
        # huggingface.co est le plus souvent une surcharge MOMENTANÉE,
        # pas une panne durable — cohérent avec le warning "health check
        # did not complete successfully" que HF peut afficher juste avant.
        # On retente 2 fois avant d'abandonner, avec un court délai
        # croissant, plutôt que de faire échouer toute la requête sur un
        # premier essai malchanceux.
        MAX_ATTEMPTS = 3
        RETRY_DELAYS_S = (3, 6)

        start = time.perf_counter()
        last_exc: Exception | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                image = await asyncio.to_thread(_call)
                last_exc = None
                break
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                last_exc = exc
                if status is not None and 500 <= status < 600 and attempt < MAX_ATTEMPTS:
                    delay = RETRY_DELAYS_S[attempt - 1]
                    logger.warning(
                        "HF Inference Providers : erreur %s pour '%s' (essai %d/%d), "
                        "nouvelle tentative dans %ds — probablement une surcharge "
                        "momentanée côté fournisseur tiers.",
                        status, model_ref, attempt, MAX_ATTEMPTS, delay,
                    )
                    await asyncio.sleep(delay)
                    continue
                raise RuntimeError(
                    f"HF Inference Providers a renvoyé une erreur pour "
                    f"'{model_ref}' après {attempt} tentative(s) : {exc}"
                ) from exc
            except Exception as exc:  # noqa: BLE001 - message explicite quel que soit le type
                raise RuntimeError(
                    f"Erreur ({type(exc).__name__}) en générant l'image via "
                    f"'{model_ref}' : {exc or '(pas de détail — probablement réseau/connexion)'}"
                ) from exc

        if last_exc is not None:
            raise RuntimeError(
                f"HF Inference Providers indisponible pour '{model_ref}' après "
                f"{MAX_ATTEMPTS} tentatives : {last_exc}"
            ) from last_exc

        latency_ms = (time.perf_counter() - start) * 1000

        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        image_base64 = base64.b64encode(buffer.getvalue()).decode("ascii")

        return {
            "image_base64": image_base64,
            "mime_type": "image/png",
            "latency_ms": latency_ms,
        }


# Instance partagée, réutilisée par les agents
hf_image_client = HFImageClient()