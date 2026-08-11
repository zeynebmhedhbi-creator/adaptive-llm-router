"""
core/image_fallback.py — repli gratuit de génération d'image quand Hugging
Face Inference Providers est indisponible (crédits épuisés, panne fournisseur
tiers, etc.).

Utilise Pollinations.ai (https://pollinations.ai) : endpoint text-to-image
public, sans clé API, sans coût. Moins contrôlable que HF (pas de choix fin
de modèle/fournisseur, qualité variable), mais sert de filet de sécurité
pour ne jamais renvoyer un crash brut à l'utilisateur quand le fournisseur
principal est à sec — cohérent avec le principe déjà appliqué au retry HF :
dégrader proprement plutôt qu'échouer sur un problème transitoire ou externe.
"""
from __future__ import annotations

import base64
import time
import urllib.parse
from typing import Any

import httpx

POLLINATIONS_BASE_URL = "https://image.pollinations.ai/prompt"
_TIMEOUT_S = 60.0


async def generate_image_pollinations(
    prompt: str, width: int = 1024, height: int = 1024
) -> dict[str, Any]:
    """Génère une image via Pollinations.ai (gratuit, sans clé API).

    Renvoie le même format que HFImageClient.generate_image :
    {"image_base64": str, "mime_type": str, "latency_ms": float}, pour que
    l'appelant (graph.py) puisse traiter les deux fournisseurs de façon
    interchangeable. Lève RuntimeError en cas d'échec.
    """
    encoded_prompt = urllib.parse.quote(prompt, safe="")
    url = f"{POLLINATIONS_BASE_URL}/{encoded_prompt}"
    params = {"width": width, "height": height, "nologo": "true"}

    start = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=_TIMEOUT_S, follow_redirects=True) as client:
            response = await client.get(url, params=params)
            response.raise_for_status()
            image_bytes = response.content
            mime_type = response.headers.get("content-type", "image/jpeg")
    except Exception as exc:  # noqa: BLE001 - message explicite quel que soit le type
        raise RuntimeError(f"Repli Pollinations.ai indisponible : {exc}") from exc

    if not image_bytes:
        raise RuntimeError("Repli Pollinations.ai : réponse vide (aucune image générée).")

    latency_ms = (time.perf_counter() - start) * 1000
    return {
        "image_base64": base64.b64encode(image_bytes).decode("ascii"),
        "mime_type": mime_type.split(";")[0].strip() or "image/jpeg",
        "latency_ms": latency_ms,
    }