"""
core/semantic_memory.py — Mémoire sémantique (RAG) de l'Experience Memory.

Complète l'historique EMA classique (core.database.HistoryScore, agrégé par
(modèle, task_type) — un type de tâche grossier détecté par mot-clé) par une
recherche de similarité sur le TEXTE de la requête elle-même : au lieu de
comparer seulement les requêtes du même task_type, on va chercher les k
requêtes passées les plus proches sémantiquement, quel que soit leur type
détecté, et on regarde comment chaque modèle candidat s'est comporté sur
CES requêtes précises.

Backend : ChromaDB en mode PersistentClient (fichier local, aucun service à
déployer), embeddings ONNX MiniLM-L6 intégrés à chromadb — pas de clé API
externe, ce qui correspond à la contrainte "base vectorielle légère" du
projet. Le module expose une fonction pure (`semantic_history_scores`) que
l'Agent Décision consomme, et une fonction d'écriture (`add_experience`)
que l'Agent Adaptation appelle après chaque cycle de routage.

Design defensif : toute erreur (collection pas encore prête, modèle
d'embedding en cours de téléchargement, etc.) doit dégrader en gracieux
vers "pas de voisin trouvé" plutôt que faire planter le graphe LangGraph —
la RAG sémantique est un raffinement de H, jamais un point de défaillance
critique du routage.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger(__name__)

_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", ".chroma")
_COLLECTION_NAME = "experience_memory"

# Poids du signal sémantique (spécifique à CETTE requête) vs le signal EMA
# global (stable, moins bruitée). Un seul voisin isolé ne doit pas pouvoir
# faire basculer toute la décision à lui seul — voir agent_decision.py.
SEMANTIC_BLEND_WEIGHT = 0.6


@dataclass
class SemanticNeighbor:
    model_name: str
    performance: float
    similarity: float
    task_type: str
    business_goal: str
    prompt_excerpt: str


@lru_cache
def _get_collection():
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=_PERSIST_DIR)
    embedder = embedding_functions.ONNXMiniLM_L6_V2()
    return client.get_or_create_collection(
        name=_COLLECTION_NAME,
        embedding_function=embedder,
        metadata={"hnsw:space": "cosine"},
    )


def add_experience(
    decision_id: int,
    prompt: str,
    task_type: str,
    model_name: str,
    performance: float,
    business_goal: str,
) -> None:
    """Indexe une requête traitée + sa performance mesurée (Global Utility
    Score, section 6.3) dans la base vectorielle. Appelé par l'Agent
    Adaptation juste après la mise à jour de l'EMA (core.database)."""
    try:
        collection = _get_collection()
        collection.upsert(
            ids=[str(decision_id)],
            documents=[prompt],
            metadatas=[{
                "model_name": model_name,
                "performance": float(performance),
                "task_type": task_type,
                "business_goal": business_goal,
            }],
        )
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("semantic_memory.add_experience a échoué (ignoré)")


def query_similar(prompt: str, k: int = 5) -> list[SemanticNeighbor]:
    """Renvoie les k requêtes passées les plus proches sémantiquement du
    prompt courant, tous task_type confondus. Renvoie [] si la collection
    est vide ou indisponible, plutôt que de lever une exception."""
    try:
        collection = _get_collection()
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(query_texts=[prompt], n_results=min(k, count))
    except Exception:  # pragma: no cover - dégradation gracieuse
        logger.exception("semantic_memory.query_similar a échoué (ignoré)")
        return []

    neighbors: list[SemanticNeighbor] = []
    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    dists = result.get("distances", [[]])[0]
    for doc, meta, distance in zip(docs, metas, dists):
        similarity = max(0.0, 1.0 - distance)  # distance cosine -> similarité
        neighbors.append(SemanticNeighbor(
            model_name=meta["model_name"],
            performance=meta["performance"],
            similarity=similarity,
            task_type=meta["task_type"],
            business_goal=meta["business_goal"],
            prompt_excerpt=doc[:120],
        ))
    return neighbors


def semantic_history_scores_from_neighbors(
    neighbors: list[SemanticNeighbor],
    candidates: list[str],
) -> dict[str, float]:
    """Même calcul que `semantic_history_scores`, mais à partir d'une liste
    de voisins déjà récupérée (évite une deuxième requête ChromaDB quand
    l'appelant a déjà besoin des voisins bruts pour la trace d'explicabilité,
    voir agents/agent_decision.py)."""
    weighted_sum: dict[str, float] = {}
    weight_total: dict[str, float] = {}
    for nb in neighbors:
        if nb.model_name not in candidates or nb.similarity <= 0:
            continue
        weighted_sum[nb.model_name] = weighted_sum.get(nb.model_name, 0.0) + nb.similarity * nb.performance
        weight_total[nb.model_name] = weight_total.get(nb.model_name, 0.0) + nb.similarity

    return {
        model: round(weighted_sum[model] / weight_total[model], 4)
        for model in weighted_sum
        if weight_total[model] > 0
    }


def semantic_history_scores(
    prompt: str,
    candidates: list[str],
    k: int = 5,
) -> dict[str, float]:
    """Pour chaque modèle candidat, moyenne pondérée par similarité de la
    performance observée sur les requêtes passées les plus proches
    sémantiquement où CE modèle a été choisi. Un modèle absent du dict
    signifie "aucun voisin pertinent" -> l'appelant retombe sur l'EMA
    classique pour ce modèle (voir agent_decision.py)."""
    neighbors = query_similar(prompt, k=k)
    return semantic_history_scores_from_neighbors(neighbors, candidates)
