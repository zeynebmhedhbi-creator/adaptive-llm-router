"""
Agent Analyse (Première étape du cycle de routage)

Rôle : Analyser la requête de l'utilisateur pour déterminer sa nature 
(code, mathématiques, texte général, etc.). Cette classification 
alimentera la matrice d'affinité dans l'Agent Décision.
"""
from __future__ import annotations

import logging
from typing import Dict, Any

from sqlalchemy.orm import Session

# Import correct de l'état
from agents.state import RouterState

logger = logging.getLogger(__name__)


async def classify_task(prompt: str) -> str:
    """
    Classifie la nature de la tâche.
    C'est cette fonction que main.py essaie d'importer ligne 50 !
    
    Amélioration possible : utiliser un LLM rapide ou un modèle NLP local 
    pour une classification plus poussée. Ici, une heuristique de base rapide.
    """
    if not prompt:
        return "general"
        
    prompt_lower = prompt.lower()
    
    # Détection basique (heuristique)
    if any(kw in prompt_lower for kw in ["code", "python", "javascript", "html", "def ", "function", "bug", "script"]):
        return "code"
    elif any(kw in prompt_lower for kw in ["math", "calcul", "équation", "résoudre", "+", "="]):
        return "math"
    elif any(kw in prompt_lower for kw in ["traduis", "translate", "résume", "summary", "rédige"]):
        return "text_processing"
        
    return "general"


def _affinity_for_entry(entry, task_type: str) -> float:
    """Affinité d'un modèle du registre pour le type de tâche détecté.

    Basée sur la SIMILARITÉ SÉMANTIQUE (embeddings, core.task_router) entre
    la description du task_type et le `domain` réel du modèle — pas sur une
    égalité de chaînes. `domain` est un texte libre inféré par LLM
    (ex: "génération, complétion et débogage de code informatique"), quasi
    jamais égal au mot-clé `task_type` ("code") : l'ancienne comparaison
    exacte ne déclenchait donc le bonus spécialiste presque jamais, même
    pour du vrai code — un généraliste et un spécialiste recevaient le même
    score neutre. La similarité cosinus résout ça sans mot-clé et sans
    seuil arbitraire : plus le `domain` du modèle parle du même sujet que
    le task_type, plus son score monte, en continu.

    "general" reste un cas neutre explicite (une requête générale ne doit
    avantager ni pénaliser aucun modèle).
    """
    base_quality = entry.quality if entry.quality is not None else 0.5
    task_type = (task_type or "general").lower()

    if task_type == "general":
        return base_quality

    from core.task_router import semantic_domain_affinity

    similarity = semantic_domain_affinity(task_type, entry.domain or "")
    # similarity in [0,1] : 0 = aucun rapport, 1 = correspondance forte.
    # Mappé sur un multiplicateur [0.6, 1.15] pour garder le même ordre de
    # grandeur que l'ancien système (malus 0.6 / neutre 0.9 / bonus +0.25)
    # tout en étant continu plutôt qu'à 3 paliers discrets.
    multiplier = 0.6 + similarity * 0.55
    return min(1.0, base_quality * multiplier)


async def analyze_query_node(state: RouterState, db: Session | None = None) -> Dict[str, Any]:
    """
    Nœud LangGraph : lit le 'prompt', détermine le 'task_type', puis construit
    les 'candidate_models' et le 'task_affinity' à partir du VRAI Model
    Registry (base de données), pour que l'Agent Décision travaille sur les
    modèles réellement disponibles plutôt que sur une liste figée.

    Si l'Objective Parser Agent a déjà fourni un indice (content_type_hint),
    on le réutilise pour gagner du temps et pour éviter que les deux agents
    se contredisent sur le même texte (ex: "je veux coder" -> content_type
    "code" déjà détecté par /parse-objective).
    """
    prompt = state.get("prompt") or state.get("query") or ""

    # 1. Vérifier si un hint a déjà été fourni par un agent en amont
    task_type = state.get("content_type_hint")
    task_classification_source = "content_type_hint"

    # 2. Sinon, classification intelligente (embeddings + LLM, avec repli
    #    mots-clés seulement si les deux échouent — core/task_router.py).
    if not task_type:
        from core.task_router import classify_task_intelligent

        classification = await classify_task_intelligent(prompt)
        task_type = classification.task_type
        task_classification_source = classification.source

    logger.info(
        "Agent Analyse : Requête classifiée en tant que '%s' (source=%s)",
        task_type, task_classification_source,
    )

    candidate_models: list[str] = []
    task_affinity: Dict[str, float] = {}

    capability_gap = False
    required_capability = None
    capability_source = "no_db"

    if db is not None:
        from core.database import list_registry  # import local pour éviter tout cycle
        from core.model_capabilities import is_chat_completion_model, registry_has_capability
        from core.capability_router import detect_required_capability, registry_has_capability_semantic

        entries = list_registry(db, only_available=True)
        all_names = [e.name for e in entries]
        domains_by_name = {e.name: (e.domain or "") for e in entries}

        # --- Détection INTELLIGENTE de la capacité requise -----------------
        # Plan A (embeddings) + Plan B (LLM tranche) dans capability_router.py,
        # plan C (mots-clés figés) seulement si les deux précédents échouent.
        decision = await detect_required_capability(prompt, task_type)
        capability_source = decision.source

        if decision.is_gap_if_absent:
            # On vérifie d'abord sémantiquement (embeddings sur le `domain`
            # réel de chaque modèle, pas un motif de nom codé en dur) — ça
            # généralise à n'importe quel modèle/fournisseur ajouté
            # dynamiquement. Si l'embedder est indisponible, repli sur les
            # motifs de nom connus (core/model_capabilities.py).
            has_capability, similarity_scores = await registry_has_capability_semantic(
                domains_by_name, decision.capability
            )
            if not similarity_scores:  # embedder indisponible -> plan de repli
                has_capability = registry_has_capability(all_names, decision.capability)
                capability_source += "+name_pattern_fallback"

            required_capability = decision.capability
            capability_gap = not has_capability
        else:
            required_capability = None
            capability_gap = False

        logger.info(
            "Agent Analyse : capacité requise='%s' gap=%s (source=%s, présélection=%s)",
            required_capability, capability_gap, capability_source, decision.preselected,
        )

        for entry in entries:
            # Exclut les modèles non-chat (transcription audio, synthèse
            # vocale, classifieurs de sécurité...) que le fournisseur
            # expose sur le même endpoint /models que ses vrais modèles de
            # chat — ils ne répondent pas à /chat/completions de la même
            # façon et ne doivent jamais être proposés comme "meilleur
            # modèle" pour une requête de chat/code/texte.
            if not is_chat_completion_model(entry.name):
                continue
            candidate_models.append(entry.name)
            if required_capability:
                from core.model_capabilities import capabilities_for

                # Condition sur `required_capability`, PAS sur `capability_gap` :
                # `capability_gap` ne dit que "il manquait un candidat capable
                # au tout premier passage" — une fois le modèle provisionné
                # (ou s'il était déjà dans le registre), capability_gap
                # redevient False alors que la tâche exige TOUJOURS cette
                # capacité. Si on gate sur capability_gap, l'affinité retombe
                # sur `_affinity_for_entry(task_type, domain)`, qui compare le
                # task_type détecté (souvent mal classifié, ex: image ->
                # "text_processing") au domain du modèle ("image_generation")
                # — une similarité sans rapport avec la qualité réelle.
                if required_capability in capabilities_for(entry.name):
                    # Ce modèle possède RÉELLEMENT la capacité requise (ex:
                    # FLUX, Stable Diffusion pour image_generation) : il doit
                    # être noté sur sa qualité réelle (entry.quality), pas
                    # neutralisé à 0 — sinon aucun objectif métier
                    # (coût/qualité/vitesse) ne peut jamais différencier les
                    # candidats capables entre eux, et le scoring composite
                    # ne discrimine plus que sur coût/latence, quel que soit
                    # l'objectif choisi.
                    task_affinity[entry.name] = round(
                        entry.quality if entry.quality is not None else 0.5, 4
                    )
                else:
                    # Modèle SANS la capacité (ex: LLM de chat face à une
                    # demande d'image) : aucune affinité positive mensongère,
                    # affinité neutre à 0, jamais présentée comme "spécialisé
                    # pour cette tâche".
                    task_affinity[entry.name] = 0.0
            else:
                task_affinity[entry.name] = round(_affinity_for_entry(entry, task_type), 4)

    return {
        "task_type": task_type,
        "domain": task_type,
        "candidate_models": candidate_models,
        "task_affinity": task_affinity,
        "capability_gap": capability_gap,
        "required_capability": required_capability,
        "capability_detection_source": capability_source,
        "analysis_source": task_classification_source,
    }

# Alias pour garantir la compatibilité absolue avec les imports 
# des autres fichiers (comme graph.py qui pourrait utiliser l'un ou l'autre nom).
agent_analyse = analyze_query_node