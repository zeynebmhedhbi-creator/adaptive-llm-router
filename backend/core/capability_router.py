"""
core/capability_router.py — détection INTELLIGENTE de la capacité requise
par une requête, et de la capacité réelle d'un modèle du registre.

Remplace le mapping figé `REQUIRED_CAPABILITY_BY_TASK_TYPE` (mots-clés →
capacité) de core/model_capabilities.py comme mécanisme PRINCIPAL. Ce
dernier devient un plan C, jamais le premier réflexe :

  Plan A — Embeddings : on encode le prompt et on le compare (cosinus) à
           un petit catalogue de descriptions de capacités ET aux
           `domain` réels des modèles du registre (déjà inférés par LLM
           dans core/discovery.py). Ça présélectionne sans mot-clé codé
           en dur : une requête formulée différemment ("fais-moi un
           visuel", "illustre ça") matche quand même "image_generation"
           par proximité sémantique.
  Plan B — LLM : le LLM de raisonnement (core/reasoning_llm.py, déjà
           utilisé par l'Objective Parser et discovery.py) tranche entre
           les candidats présélectionnés par les embeddings et justifie
           sa décision. C'est lui qui a le dernier mot, jamais une règle
           écrite à l'avance — SAUF quand aucun candidat spécialisé ne
           se distingue nettement de "chat" (voir garde-fou ci-dessous) :
           dans ce cas on ne l'interroge même pas, pour ne pas l'exposer
           à un arbitrage inutile et risqué sur un signal faible.
  Plan C — Mots-clés (core/model_capabilities.py) : uniquement si les
           embeddings ET le LLM échouent tous les deux (réseau down,
           modèle d'embedding pas encore téléchargé...). Ne doit jamais
           être le chemin normal en usage réel.

Chaque couche est traçable (`source` dans CapabilityDecision) pour que le
dashboard et les logs de la démo montrent honnêtement laquelle a tranché.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

from core.model_capabilities import (
    capabilities_for,
    required_capability_for_task,
)
from core.reasoning_llm import ReasoningError, ask_llm_json

logger = logging.getLogger(__name__)

# Catalogue des capacités connues, décrites en langage naturel (pas des
# mots-clés isolés) pour que l'embedding capte le SENS, pas la présence
# d'un token précis.
CAPABILITY_CATALOG: dict[str, str] = {
    "chat": (
        "réponse conversationnelle en texte : question-réponse, rédaction, "
        "résumé, traduction, code, mathématiques, raisonnement général"
    ),
    "image_generation": (
        "génération ou création d'une image, d'une illustration, d'un "
        "visuel, d'une photo, d'un dessin ou d'une affiche à partir d'une "
        "description textuelle"
    ),
    "audio_transcription": (
        "transcription d'un fichier audio ou d'une voix vers du texte "
        "écrit (speech-to-text)"
    ),
    "tts": (
        "synthèse vocale : transformer un texte écrit en voix audio, "
        "générer une narration ou une voix off"
    ),
    "embedding": (
        "calcul d'un vecteur d'embedding pour de la recherche sémantique "
        "ou du regroupement de documents"
    ),
}

_CAPABILITY_NAMES = list(CAPABILITY_CATALOG.keys())
_CAPABILITY_TEXTS = list(CAPABILITY_CATALOG.values())

# --- Garde-fou "chat par défaut" -------------------------------------------
# Un prompt de code brut ("if n <= 1: ... return fibonacci(n-1) + ...") n'a
# quasiment aucun signal de langage naturel : l'embedder (ONNX MiniLM, un
# modèle de PHRASES) peut alors renvoyer des scores de similarité proches
# du bruit pour les capacités spécialisées (tts, image_generation...), au
# point qu'une capacité sans rapport ("tts") ressorte en tête et soit
# transmise au LLM d'arbitrage. Un petit modèle (Qwen2.5-1.5B en vLLM),
# recevant du code brut sans framing, peut alors trancher à tort pour ce
# candidat bruité — observé en usage réel (fonction fibonacci() classée
# "tts", d'où repli formule car aucun backend "tts" n'existe).
#
# "chat" couvre déjà explicitement le code, les maths et le texte général
# dans sa description (voir CAPABILITY_CATALOG ci-dessus). Il doit donc
# rester la capacité par défaut tant qu'aucun signal spécialisé NET ne le
# contredit — et dans ce cas, on n'interroge même pas le LLM : ça supprime
# à la fois le risque de confusion et un appel réseau inutile.
MIN_SPECIALIZED_SCORE = 0.35
MIN_SPECIALIZED_MARGIN_OVER_CHAT = 0.05

ROUTER_REASONING_MODEL_NOTE = "core.reasoning_llm.ROUTER_REASONING_MODEL"


@dataclass
class CapabilityDecision:
    capability: str  # une clé de CAPABILITY_CATALOG
    is_gap_if_absent: bool  # False pour "chat" (toujours couvert par un LLM de chat)
    source: str  # "embeddings+llm" | "embeddings_only" | "embeddings_chat_default" | "keywords_fallback"
    reasoning: str
    preselected: list[str]  # capacités proposées par les embeddings avant tranche LLM


@lru_cache
def get_embedder():
    """Réutilise le même embedder léger (ONNX MiniLM, aucune clé API) que
    core/semantic_memory.py — un seul modèle d'embedding pour tout le
    projet, pas de dépendance supplémentaire. Exposé (sans underscore) pour
    être réutilisé par core/task_router.py plutôt que dupliqué."""
    from chromadb.utils import embedding_functions

    return embedding_functions.ONNXMiniLM_L6_V2()


# Alias interne (compat historique dans ce fichier)
_get_embedder = get_embedder


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


_cosine = cosine


def _score_all_capabilities(prompt: str) -> list[tuple[str, float]]:
    """Renvoie TOUTES les capacités du catalogue avec leur score de
    similarité au prompt, triées par score décroissant.

    Contrairement à l'ancien comportement (uniquement le top_k), on a
    besoin ici du score de "chat" même s'il n'est pas dans le top_k, pour
    pouvoir comparer un candidat spécialisé à "chat" et appliquer le
    garde-fou ci-dessus."""
    embedder = _get_embedder()
    vectors = embedder([prompt, *_CAPABILITY_TEXTS])
    prompt_vec, capability_vecs = vectors[0], vectors[1:]

    scored = sorted(
        zip(_CAPABILITY_NAMES, capability_vecs),
        key=lambda item: _cosine(prompt_vec, item[1]),
        reverse=True,
    )
    return [(name, _cosine(prompt_vec, vec)) for name, vec in scored]


def _preselect_via_embeddings(prompt: str, top_k: int = 2) -> list[tuple[str, float]]:
    """Conservé pour compatibilité (signature identique à l'ancienne
    version) : renvoie uniquement les `top_k` meilleures capacités,
    dérivées de `_score_all_capabilities`."""
    return _score_all_capabilities(prompt)[:top_k]


_CAPABILITY_LLM_SYSTEM_PROMPT = """Tu es le module de détection de capacité
d'un routeur LLM. On te donne la requête d'un utilisateur et une
présélection de capacités candidates (issues d'une recherche par
similarité). Choisis LA capacité qui décrit le mieux ce que la requête
demande RÉELLEMENT de produire (pas le sujet de la conversation, la
MODALITÉ de sortie attendue).

Capacités possibles : chat, image_generation, audio_transcription, tts,
embedding.

Réponds en JSON strict : {"capability": "...", "reasoning": "..."}
"""


async def detect_required_capability(prompt: str, task_type: str) -> CapabilityDecision:
    """Détecte la capacité (modalité) réellement requise par la requête.

    Ordre de tentative :
      1. Embeddings sur TOUTES les capacités (pas juste un top_k) pour
         pouvoir comparer le meilleur candidat spécialisé au score de
         "chat".
      2. Garde-fou : si aucun candidat spécialisé ne devance nettement
         "chat" (score absolu ET marge, voir MIN_SPECIALIZED_*), retour
         direct à "chat" SANS appeler le LLM — "chat" couvre déjà le
         texte général, le code et les maths.
      3. Sinon, LLM pour trancher entre les candidats présélectionnés
         (dont "chat" est toujours ajouté comme option).
      4. Repli embeddings seuls si le LLM échoue.
      5. Repli mots-clés figés si embeddings ET LLM échouent tous les
         deux.

    Ne lève jamais d'exception : dégrade toujours vers un plan inférieur
    plutôt que de faire planter le cycle de routage.
    """
    all_scores: list[tuple[str, float]] = []
    try:
        all_scores = _score_all_capabilities(prompt)
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("capability_router: présélection par embeddings échouée")

    if all_scores:
        scores_by_name = dict(all_scores)
        chat_score = scores_by_name.get("chat", 0.0)
        top_name, top_score = all_scores[0]

        specialized_leads = (
            top_name != "chat"
            and top_score >= MIN_SPECIALIZED_SCORE
            and (top_score - chat_score) >= MIN_SPECIALIZED_MARGIN_OVER_CHAT
        )

        if not specialized_leads:
            logger.info(
                "capability_router: aucun candidat spécialisé net (top=%s score=%.3f, "
                "chat=%.3f) -> 'chat' par défaut, pas d'appel LLM",
                top_name, top_score, chat_score,
            )
            return CapabilityDecision(
                capability="chat",
                is_gap_if_absent=False,
                source="embeddings_chat_default",
                reasoning=(
                    "Aucune capacité spécialisée ne se distingue nettement de "
                    "'chat' par similarité sémantique — 'chat' couvre déjà le "
                    "texte général, le code et les maths, donc pas d'arbitrage "
                    "LLM nécessaire."
                ),
                preselected=[name for name, _ in all_scores[:2]],
            )

        preselected = [name for name, _score in all_scores[:2]]
        try:
            # Garde-fou historique : "chat" est la capacité par défaut (tout
            # modèle de chat généraliste la couvre) et NE DOIT JAMAIS être
            # totalement exclue de ce que voit le LLM de décision.
            llm_candidates = list(preselected)
            if "chat" not in llm_candidates:
                llm_candidates.append("chat")

            candidates_desc = "\n".join(
                f"- {name}: {CAPABILITY_CATALOG[name]}" for name in llm_candidates
            )
            result = await ask_llm_json(
                system_prompt=_CAPABILITY_LLM_SYSTEM_PROMPT,
                user_prompt=(
                    f"Requête utilisateur : {prompt!r}\n\n"
                    f"Candidats présélectionnés par similarité sémantique :\n{candidates_desc}"
                ),
                max_tokens=150,
            )
            capability = str(result.get("capability", "")).strip().lower()
            if capability in CAPABILITY_CATALOG:
                return CapabilityDecision(
                    capability=capability,
                    is_gap_if_absent=capability != "chat",
                    source="embeddings+llm",
                    reasoning=str(result.get("reasoning", "")),
                    preselected=preselected,
                )
            logger.info("capability_router: LLM a renvoyé une capacité inconnue (%r), repli embeddings", capability)
        except ReasoningError:
            logger.info("capability_router: appel LLM de décision échoué, repli embeddings seuls")

        top = preselected[0]
        return CapabilityDecision(
            capability=top,
            is_gap_if_absent=top != "chat",
            source="embeddings_only",
            reasoning="LLM indisponible — décision basée uniquement sur la similarité sémantique.",
            preselected=preselected,
        )

    # Plan C : mots-clés figés (core/model_capabilities.py), seulement si
    # les embeddings ont échoué.
    fallback = required_capability_for_task(task_type)
    capability = fallback or "chat"
    return CapabilityDecision(
        capability=capability,
        is_gap_if_absent=capability != "chat",
        source="keywords_fallback",
        reasoning="Embeddings indisponibles — repli sur le mapping mots-clés figé.",
        preselected=[],
    )


async def registry_has_capability_semantic(
    model_domains: dict[str, str], capability: str, similarity_threshold: float = 0.45
) -> tuple[bool, dict[str, float]]:
    """Vérifie, par similarité sémantique entre la description de la
    capacité et le `domain` réel (texte libre inféré par LLM, voir
    core/discovery.py) de chaque modèle du registre, si un modèle est
    réellement capable de traiter cette modalité — sans dépendre d'un nom
    de modèle codé en dur. Utile dès qu'un nouveau fournisseur/modèle est
    ajouté dynamiquement : aucune mise à jour manuelle de patterns requise.

    Repli : si l'embedder échoue, renvoie (False, {}) — l'appelant doit
    alors se rabattre sur `core.model_capabilities.registry_has_capability`
    (motifs de nom en dur) plutôt que de planter.
    """
    if capability not in CAPABILITY_CATALOG or not model_domains:
        return False, {}
    try:
        embedder = _get_embedder()
        names = list(model_domains.keys())
        texts = [model_domains[n] or "assistant généraliste" for n in names]
        vectors = embedder([CAPABILITY_CATALOG[capability], *texts])
        cap_vec, model_vecs = vectors[0], vectors[1:]
        scores = {name: _cosine(cap_vec, vec) for name, vec in zip(names, model_vecs)}
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("capability_router: vérification sémantique du registre échouée")
        return False, {}

    has_match = any(score >= similarity_threshold for score in scores.values())
    return has_match, scores