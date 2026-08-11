"""
core/task_router.py — dernier maillon "règles figées" du routeur, converti
au même principe que core/capability_router.py : embeddings pour
présélectionner, LLM pour trancher/justifier, mots-clés uniquement en
dernier recours si les deux précédents échouent.

Couvre les deux endroits qui restaient à base de règles écrites à l'avance :

1. `classify_task_intelligent()` — remplace le if/elif à mots-clés de
   `agents/agent_analyse.classify_task()` pour déterminer le task_type
   (code / math / general / text_processing).
2. `semantic_domain_affinity()` — remplace la comparaison de chaînes EXACTE
   `domain == task_type` de `agents/agent_analyse._affinity_for_entry()`.
   Problème de cette comparaison : `domain` est un texte libre inféré par
   LLM ("génération, complétion et débogage de code informatique"), jamais
   égal au mot-clé `task_type` ("code") — le "bonus spécialiste" ne se
   déclenchait donc presque jamais en pratique, même pour du vrai code.
   La similarité cosinus entre les deux textes résout ça sans mot-clé.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from core.capability_router import cosine, get_embedder
from core.reasoning_llm import ReasoningError, ask_llm_json

logger = logging.getLogger(__name__)

TASK_TYPE_CATALOG: dict[str, str] = {
    "code": "écriture, complétion, correction ou explication de code informatique, débogage, script",
    "math": "calcul mathématique, résolution d'équation, problème numérique",
    "text_processing": "traduction, résumé, reformulation ou rédaction d'un texte existant",
    "general": "conversation générale, question-réponse, explication, brainstorming",
}
_TASK_TYPE_NAMES = list(TASK_TYPE_CATALOG.keys())
_TASK_TYPE_TEXTS = list(TASK_TYPE_CATALOG.values())


@dataclass
class TaskClassification:
    task_type: str
    source: str  # "embeddings+llm" | "embeddings_only" | "keywords_fallback"
    reasoning: str


def _keyword_fallback(prompt: str) -> str:
    """Plan C — l'ancienne heuristique à mots-clés, gardée UNIQUEMENT comme
    dernier recours si embeddings et LLM échouent tous les deux."""
    if not prompt:
        return "general"
    p = prompt.lower()
    if any(kw in p for kw in ["code", "python", "javascript", "html", "def ", "function", "bug", "script"]):
        return "code"
    if any(kw in p for kw in ["math", "calcul", "équation", "résoudre"]):
        return "math"
    if any(kw in p for kw in ["traduis", "translate", "résume", "summary", "rédige"]):
        return "text_processing"
    return "general"


def _preselect_task_types(prompt: str, top_k: int = 2) -> list[str]:
    embedder = get_embedder()
    vectors = embedder([prompt, *_TASK_TYPE_TEXTS])
    prompt_vec, task_vecs = vectors[0], vectors[1:]
    ranked = sorted(
        zip(_TASK_TYPE_NAMES, task_vecs),
        key=lambda item: cosine(prompt_vec, item[1]),
        reverse=True,
    )
    return [name for name, _vec in ranked[:top_k]]


_TASK_TYPE_LLM_SYSTEM_PROMPT = """Tu es le module de classification de
tâche d'un routeur LLM. On te donne la requête d'un utilisateur et une
présélection de types de tâche candidats (issue d'une recherche par
similarité). Choisis LE type qui décrit le mieux la nature de la requête.

Types possibles : code, math, text_processing, general.

Réponds en JSON strict : {"task_type": "...", "reasoning": "..."}
"""


async def classify_task_intelligent(prompt: str) -> TaskClassification:
    """Détecte le task_type par embeddings (présélection) + LLM (décision
    finale), avec repli sur l'heuristique à mots-clés si l'un des deux
    échoue. Ne lève jamais d'exception."""
    preselected: list[str] = []
    try:
        preselected = _preselect_task_types(prompt)
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("task_router: présélection par embeddings échouée")

    if preselected:
        try:
            candidates_desc = "\n".join(f"- {t}: {TASK_TYPE_CATALOG[t]}" for t in preselected)
            result = await ask_llm_json(
                system_prompt=_TASK_TYPE_LLM_SYSTEM_PROMPT,
                user_prompt=f"Requête : {prompt!r}\n\nCandidats présélectionnés :\n{candidates_desc}",
                max_tokens=120,
            )
            task_type = str(result.get("task_type", "")).strip().lower()
            if task_type in TASK_TYPE_CATALOG:
                return TaskClassification(task_type, "embeddings+llm", str(result.get("reasoning", "")))
        except ReasoningError:
            logger.info("task_router: appel LLM de classification échoué, repli embeddings seuls")

        return TaskClassification(
            preselected[0], "embeddings_only",
            "LLM indisponible — décision basée uniquement sur la similarité sémantique.",
        )

    return TaskClassification(
        _keyword_fallback(prompt), "keywords_fallback",
        "Embeddings et LLM indisponibles — repli sur l'heuristique mots-clés.",
    )


def semantic_domain_affinity(task_type: str, model_domain: str) -> float:
    """Similarité cosinus (0..1) entre la description du task_type détecté
    et le `domain` réel (texte libre inféré par LLM) d'un modèle. Remplace
    la comparaison de chaînes exacte, qui échouait quasi systématiquement
    puisque `domain` est une phrase et `task_type` un seul mot.

    Renvoie 0.5 (neutre) si l'embedder est indisponible ou si task_type
    n'est pas dans le catalogue (ex: "general") — l'appelant applique alors
    son propre traitement neutre plutôt qu'un score fabriqué."""
    description = TASK_TYPE_CATALOG.get((task_type or "").lower())
    if not description or not model_domain:
        return 0.5
    try:
        embedder = get_embedder()
        vec_task, vec_domain = embedder([description, model_domain])
        return max(0.0, min(1.0, cosine(vec_task, vec_domain)))
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("task_router: similarité sémantique domain/task_type échouée")
        return 0.5