"""
Schémas Pydantic utilisés par l'API et par les agents.
"""
from __future__ import annotations

from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

BusinessGoal = Literal["cost", "quality", "latency", "balanced"]


class RouteRequest(BaseModel):
    """Requête entrante envoyée par le client (POST /route)."""

    prompt: str = Field(..., min_length=1, description="Texte de la requête utilisateur")
    business_goal: Optional[BusinessGoal] = Field(
        default=None,
        description="Objectif métier pour cette requête. Si absent, utilise le "
        "DEFAULT_BUSINESS_GOAL de la configuration.",
    )
    custom_weights: Optional[dict[str, float]] = Field(
        default=None,
        description=(
            "Poids continus optionnels {wQ,wL,wC,wG,wH} (ex. piste bonus "
            "\"optimiser le coût à 90%\" -> {\"wC\": 0.9}). Prend le pas sur "
            "business_goal s'il est fourni ; renormalisé automatiquement pour "
            "sommer à 1."
        ),
    )
    content_type_hint: Optional[str] = Field(
        default=None,
        description=(
            "Type de contenu déjà détecté en amont par l'Objective Parser Agent "
            "(page Politiques de routage, POST /parse-objective -> content_type). "
            "Si fourni, l'Agent Analyse l'utilise directement comme task_type au "
            "lieu de relancer sa propre classification — évite que les deux "
            "agents se contredisent sur le même texte."
        ),
    )


class ModelScore(BaseModel):
    """Score calculé pour un modèle candidat (slide 20/21)."""

    model_config = {"protected_namespaces": ()}

    model_name: str
    quality: float
    latency: float
    cost: float
    gpu_load: float
    history: float
    score: float
    task_affinity_bonus: float = 0.0


class SemanticNeighborOut(BaseModel):
    """Un voisin sémantique retourné par la recherche vectorielle
    (core.semantic_memory.SemanticNeighbor), exposé tel quel au frontend
    pour la Traceability View — c'est la preuve concrète, requête par
    requête, de POURQUOI le score d'historique H a été ajusté."""

    model_config = {"protected_namespaces": ()}

    model_name: str
    performance: float
    similarity: float
    task_type: str
    business_goal: str
    prompt_excerpt: str


class RouteResponse(BaseModel):
    """Réponse renvoyée au client après exécution du cycle complet."""

    prompt: str
    task_type: str
    complexity: Optional[str] = None
    business_goal: BusinessGoal
    chosen_model: str
    response: str
    scores: list[ModelScore]
    latency_ms: float
    estimated_cost: float
    # Justification du choix par l'Agent Décision (LLM, repli formule, ou
    # tirage d'exploration epsilon-greedy — section 5.7/2.4.b)
    reasoning: Optional[str] = None
    decision_source: Optional[str] = None  # "llm" | "formula_fallback" | "exploration"
    analysis_reasoning: Optional[str] = None
    analysis_source: Optional[str] = None  # "llm" | "keywords_fallback"
    # Ajoutés pour l'Agent Evaluation (section 6.3)
    global_utility_score: Optional[float] = None
    verdict: Optional[str] = None  # "optimal" | "sous-optimal"
    # BUG (fix, transparence) : composants bruts du Global Utility Score
    # (quality/cost_norm/latency_norm/poids/score avant clamp) — évite de
    # devoir deviner/recalculer à la main pourquoi un score donné est bas,
    # ex: latence au-delà de settings.latency_norm_ceiling_ms.
    global_utility_detail: Optional[dict] = None
    custom_weights_used: Optional[dict[str, float]] = None
    # Explicabilité RAG sémantique (core.semantic_memory) : score agrégé par
    # modèle (semantic_history_used) + trace brute des voisins qui ont
    # produit ce score (semantic_neighbors), pour la Traceability View.
    semantic_history_used: Optional[dict[str, float]] = None
    semantic_neighbors: Optional[list[SemanticNeighborOut]] = None
    # Repli automatique d'exécution (section 6.5/11) : True si le modèle
    # initialement choisi par l'Agent Décision a échoué à l'appel réel et
    # que le routeur a basculé sur le candidat suivant du classement.
    execution_fallback_used: Optional[bool] = None
    # Vrai si aucun modèle du registre ne possède la capacité (modalité)
    # requise par la requête (ex: génération d'image) — le modèle choisi
    # n'est alors qu'un repli de secours transparent, jamais un
    # "spécialiste", et un job de provisioning a été déclenché.
    capability_gap: Optional[bool] = None
    provisioning_job_id: Optional[int] = None
    required_capability: Optional[str] = None
    # "embeddings+llm" (chemin normal, intelligent) | "embeddings_only" |
    # "keywords_fallback" (dernier recours, mapping figé) — traçabilité de
    # QUELLE couche a tranché, pour la démo.
    capability_detection_source: Optional[str] = None
    # Détail de chaque tentative d'exécution : [{"model", "ok", "error"}]
    execution_attempts: Optional[list[dict]] = None
    # NOUVEAU (sélecteur Grafana par fournisseur) : fournisseur RÉEL
    # ("groq"/"vllm"/"openrouter"/"huggingface"/"pollinations") détecté par
    # core/providers.py dans agents/graph.py à partir de l'URL effectivement
    # appelée, et propagé jusqu'ici pour affichage/traçabilité côté client.
    provider: Optional[str] = None


class DecisionRecord(BaseModel):
    """Enregistrement stocké en base par l'Agent Adaptation (historique H)."""

    id: Optional[int] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    task_type: str
    business_goal: BusinessGoal
    chosen_model: str
    score: float
    latency_ms: float
    cost: float
    quality_estimate: float
    reasoning: Optional[str] = None
    decision_source: Optional[str] = None


class ObjectiveParseRequest(BaseModel):
    """Requête en langage naturel décrivant un objectif métier (page Policies)."""

    text: str = Field(..., min_length=1)


class ObjectiveParseResponse(BaseModel):
    business_goal: BusinessGoal
    content_type: Optional[str] = Field(
        default=None,
        description=(
            "Type de contenu/tâche détecté dans le texte (ex: 'code', 'traduction', "
            "'resume') quand le texte le précise, distinct de business_goal. "
            "None si le texte ne mentionne aucun type de contenu identifiable."
        ),
    )
    reasoning: str
    source: str  # "llm" | "keywords_fallback"
    weights: Optional[dict[str, float]] = Field(
        default=None,
        description=(
            "Poids continus {wQ,wL,wC,wG,wH} interprétés depuis le texte libre "
            "(piste bonus : \"optimiser le coût à 90%\"). None si la phrase ne "
            "donne pas de niveau précis (repli sur le preset business_goal)."
        ),
    )


class FeedbackRequest(BaseModel):
    """Feedback humain explicite sur une décision passée (page Logs /
    ChatPanel). C'est le signal de qualité le plus fiable du système."""

    feedback: Literal["up", "down"]


class FeedbackResponse(BaseModel):
    decision_id: int
    chosen_model: str
    task_type: str
    user_feedback: str
    updated_history_score: float


class ModelRegisterRequest(BaseModel):
    """Enregistrement d'un nouveau modèle dans le Model Registry dynamique
    (section 6.5 : "aucun agent n'a besoin d'être modifié")."""

    name: str = Field(..., min_length=1, description="Nom interne unique du modèle")
    api_name: Optional[str] = Field(
        default=None, description="Nom réel attendu par l'API distante (défaut: identique à `name`)"
    )
    endpoint_url: Optional[str] = Field(
        default=None, description="URL de base si différente de VLLM_BASE_URL"
    )
    domain: str = Field(default="general", description="Ex: code, general, traduction...")
    size: str = Field(default="?", description="Ex: 7B, 13B...")
    quality: float = Field(default=0.5, ge=0.0, le=1.0)
    latency: float = Field(default=0.5, ge=0.0, le=1.0)
    cost: float = Field(default=0.5, ge=0.0, le=1.0)
    gpu_load_baseline: float = Field(default=0.2, ge=0.0, le=1.0)
    cost_per_1k_usd: float = Field(default=0.001, ge=0.0)
    avg_latency_s: float = Field(default=2.0, ge=0.0)


class ModelDomainUpdateRequest(BaseModel):
    """Corps de PATCH /models/{name}/domain — précise/corrige le `domain`
    déclaré d'un modèle déjà enregistré (ex: après une découverte
    automatique qui l'a laissé à "general")."""

    domain: str = Field(..., min_length=1, description="Ex: génération et débogage de code informatique")


class ModelRegisterResponse(BaseModel):
    name: str
    message: str


class HealthResponse(BaseModel):
    status: str
    vllm_models_available: list[str] = []


class ChatRequest(BaseModel):
    """Question en langage naturel posée au Chatbot MLOps (POST /chat)."""

    question: str = Field(..., min_length=1, description="Ex: \"Pourquoi la facture a explosé hier ?\"")


class ChatResponse(BaseModel):
    """Réponse du Chatbot MLOps, avec ses sources pour rester traçable."""

    answer: str
    # ids de la table `decisions` réellement utilisés pour construire le
    # contexte injecté au LLM — l'admin peut les retrouver dans la page
    # Logs pour vérifier la réponse plutôt que de faire confiance en aveugle.
    source_decision_ids: list[int] = []
    source: str = "llm"  # "llm" | "context_only_fallback" (LLM indisponible)