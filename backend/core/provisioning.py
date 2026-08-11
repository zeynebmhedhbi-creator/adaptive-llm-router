"""
core/provisioning.py

Quand aucun modèle du registre ne possède la capacité requise par la
requête (ex: "je veux générer une image" alors que le registre ne contient
que des LLM de chat Groq), ce module enregistre AUTOMATIQUEMENT et
IMMÉDIATEMENT un modèle candidat connu pour cette capacité dans le Model
Registry (table model_registry), avec un endpoint réel (API Hugging Face
Inference pour l'instant). Les requêtes suivantes trouveront alors ce
modèle comme candidat valide, sans intervention manuelle.

Portée actuelle : uniquement les modèles pour lesquels on sait déjà
comment les appeler (cf. core/hf_image_client.py). Si le candidat n'a pas
de "backend" d'exécution connu, le job reste au statut "failed" et le
comportement de repli transparent (chat généraliste) continue de
s'appliquer — jamais de fausse promesse.
"""
from __future__ import annotations

import itertools
import logging
import time
from dataclasses import dataclass, field
from typing import Literal

from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

_job_id_seq = itertools.count(1)
_JOBS: dict[int, "ProvisioningJob"] = {}

JobStatus = Literal["queued", "provisioned", "failed"]


@dataclass
class ProvisioningJob:
    id: int
    capability: str
    task_type: str
    status: JobStatus
    candidate_model_ref: str | None
    created_at: float = field(default_factory=time.time)
    note: str = ""


# Mapping capacité -> liste de candidats (nom réel du modèle côté
# fournisseur HF Inference, estimation coût/latence/qualité pour le
# scoring). Plusieurs candidats par capacité pour que l'objectif métier
# (coût/qualité/vitesse/équilibré) ait réellement un arbitrage à faire —
# avec un seul candidat, peu importe l'objectif, le "choix" est forcé.
# Purement des modèles pour lesquels on sait déjà exécuter une vraie
# requête (cf. core/hf_image_client.py) — pas de fausse promesse pour une
# capacité qu'on ne sait pas encore appeler.
_PROVISIONABLE_CAPABILITIES: dict[str, list[dict]] = {
    "image_generation": [
        {
            # Haute qualité, plus lent, plus cher — pour l'objectif "qualité".
            "model_ref": "stabilityai/stable-diffusion-3.5-large",
            "cost_per_1k_usd": 0.04,
            "avg_latency_s": 12.0,
            "quality": 0.9,
        },
        {
            # Variante "turbo" du même modèle : moins d'étapes de diffusion,
            # nettement plus rapide et moins chère, qualité un cran en
            # dessous — bon compromis pour l'objectif "équilibré".
            "model_ref": "stabilityai/stable-diffusion-3.5-large-turbo",
            "cost_per_1k_usd": 0.02,
            "avg_latency_s": 4.0,
            "quality": 0.75,
        },
        {
            # FLUX.1-schnell ("schnell" = rapide) : optimisé pour la vitesse
            # et le coût minimal, qualité correcte mais la plus modeste des
            # trois — pour les objectifs "coût" et "vitesse".
            "model_ref": "black-forest-labs/FLUX.1-schnell",
            "cost_per_1k_usd": 0.01,
            "avg_latency_s": 2.0,
            "quality": 0.7,
        },
    ],
}


def trigger_capability_provisioning(
    capability: str, task_type: str, db: Session | None = None
) -> ProvisioningJob:
    """Enregistre (et si possible, active immédiatement) TOUS les modèles
    candidats connus pour la capacité manquante — pas un seul — pour que
    le scoring qui suit ait un vrai arbitrage à faire selon l'objectif
    métier plutôt qu'un candidat unique forcé.

    Si `db` est fourni ET que la capacité est dans `_PROVISIONABLE_CAPABILITIES`,
    chaque modèle de la liste est inséré/mis à jour dans le Model Registry
    tout de suite (via core.database.register_model), avec
    `source="auto_provisioned"`. Les requêtes suivantes les verront tous
    comme candidats valides.
    """
    job_id = next(_job_id_seq)
    specs = _PROVISIONABLE_CAPABILITIES.get(capability)

    if not specs:
        job = ProvisioningJob(
            id=job_id,
            capability=capability,
            task_type=task_type,
            status="failed",
            candidate_model_ref=None,
            note=f"Aucun backend d'exécution connu pour la capacité '{capability}'.",
        )
        _JOBS[job_id] = job
        logger.info("Provisioning job #%s : %s", job_id, job.note)
        return job

    candidates = [spec["model_ref"] for spec in specs]
    status: JobStatus = "failed"
    note = (
        f"Candidats connus pour '{capability}' : {', '.join(candidates)}, "
        "mais aucune session DB fournie."
    )

    if db is not None:
        from core.database import register_model  # import local anti-cycle

        for spec in specs:
            candidate = spec["model_ref"]
            register_model(
                db,
                {
                    "name": candidate,
                    "api_name": candidate,
                    "endpoint_url": "https://api-inference.huggingface.co/models",
                    "domain": capability,
                    "size": "?",
                    "quality": spec["quality"],
                    "latency": 0.5,
                    "cost": 0.5,
                    "gpu_load_baseline": 0.0,
                    "cost_per_1k_usd": spec["cost_per_1k_usd"],
                    "avg_latency_s": spec["avg_latency_s"],
                    "availability": "online",
                    "source": "auto_provisioned",
                },
            )
        status = "provisioned"
        note = (
            f"{len(candidates)} modèles enregistrés automatiquement dans le "
            f"registre pour la capacité '{capability}' (via API Hugging Face "
            f"Inference) : {', '.join(candidates)}."
        )

    job = ProvisioningJob(
        id=job_id,
        capability=capability,
        task_type=task_type,
        status=status,
        candidate_model_ref=candidates[0],
        note=note,
    )
    _JOBS[job_id] = job
    logger.info("Provisioning job #%s : %s", job_id, job.note)
    return job


def list_provisioning_jobs() -> list[ProvisioningJob]:
    return sorted(_JOBS.values(), key=lambda j: j.created_at, reverse=True)