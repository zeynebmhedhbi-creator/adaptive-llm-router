from typing import TypedDict, Optional, Dict, Any, List

class RouterState(TypedDict, total=False):
    query: str
    prompt: str
    chat_history: List[Dict[str, str]]
    domain: Optional[str]
    task_type: Optional[str]
    complexity_score: float
    complexity: Optional[str]
    content_type_hint: Optional[str]
    capability_gap: Optional[bool]
    required_capability: Optional[str]
    capability_detection_source: Optional[str]
    provisioning_job_id: Optional[int]
    business_objective: Optional[str]
    business_goal: Optional[str]
    custom_weights: Optional[Dict[str, float]]
    task_affinity: Dict[str, float]
    historical_context: Dict[str, Any]
    candidate_models: List[str]
    selected_model: Optional[str]
    chosen_model: Optional[str]
    routing_reason: Optional[str]
    decision_reasoning: Optional[str]
    decision_source: Optional[str]
    analysis_reasoning: Optional[str]
    analysis_source: Optional[str]
    score_breakdown: List[Dict[str, Any]]
    history_before: float
    response: Optional[str]
    latency_ms: float
    cost_estimate: float
    cost: float
    tokens_used: int
    metrics: Dict[str, Any]
    evaluation: Dict[str, Any]
    global_utility_score: Optional[float]
    # BUG (fix, transparence GUS) : DOIT être déclaré ici, sinon LangGraph
    # ignore silencieusement cette clé lors de la fusion d'état (voir note
    # sur _exec_result juste au-dessus) et evaluation_node aurait beau la
    # renvoyer, elle n'arriverait jamais jusqu'à RouteResponse.
    global_utility_detail: Optional[Dict[str, Any]]
    verdict: Optional[str]
    semantic_neighbors: Optional[List[Any]]
    semantic_history_used: Optional[Dict[str, float]]
    scores: Dict[str, float]
    system_metrics: Dict[str, Any]
    adaptation_applied: bool
    adaptation_note: Optional[str]
    # Résultat brut de l'appel vLLM (nœud d'exécution -> nœud de monitoring).
    # Préfixé "_" volontairement (donnée interne au graphe, pas exposée
    # telle quelle dans RouteResponse) mais DOIT quand même être déclarée
    # ici : sans ça, LangGraph ignore la clé lors de la fusion d'état et
    # monitoring_node reçoit `None` -> AttributeError.
    _exec_result: Optional[Dict[str, Any]]
    execution_attempts: Optional[List[Dict[str, Any]]]
    execution_fallback_used: Optional[bool]
    # NOUVEAU (sélecteur Grafana par fournisseur) : le fournisseur RÉEL
    # ("groq"/"vllm"/"openrouter"/"huggingface"/"pollinations") détecté
    # dans _execution_node à partir de l'URL effectivement appelée — pas
    # du nom du modèle, qui est identique dans les deux modes du toggle
    # dashboard. Même remarque que ci-dessus : doit être déclaré dans le
    # TypedDict pour survivre à la fusion d'état LangGraph et arriver
    # jusqu'à monitoring_node (label `provider` des métriques Prometheus).
    provider: Optional[str]