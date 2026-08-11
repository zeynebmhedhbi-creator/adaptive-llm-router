"""
Scoring Engine (Moteur de calcul des scores)
Évalue les modèles en fonction de l'objectif métier (cost, speed, quality),
de l'affinité avec la tâche et de l'état de santé (health).
"""
import numpy as np
from typing import Dict, Any, List

def _minmax_normalize(values: Dict[str, float], invert: bool = True) -> Dict[str, float]:
    """
    Normalisation min-max RELATIVE aux candidats du batch courant.

    Pourquoi : les anciennes formules absolues (norm_cost basé sur un
    max_cost_budget fixe de 0.01 $, norm_latency basé sur une sigmoïde
    calibrée pour des latences ~100-500ms) sont conçues pour des LLM de
    chat. Pour des modèles de génération d'image (coût 0.01-0.04 $,
    latence 2000-12000ms), ces formules saturent à 0 pour TOUS les
    candidats — le composant cost/latence du score composite devient
    alors constant (0) quel que soit le modèle, et seul `aff` (qualité)
    discrimine, peu importe l'objectif métier choisi. Une normalisation
    relative au batch fonctionne à n'importe quelle échelle économique.

    invert=True : la plus petite valeur (coût/latence) obtient le score
    le plus élevé (1.0) — utilisé pour coût et latence.
    """
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi == lo:
        # Un seul niveau parmi les candidats : pas de pénalité artificielle.
        return {k: 1.0 for k in values}
    return {
        k: (1.0 - (v - lo) / (hi - lo)) if invert else ((v - lo) / (hi - lo))
        for k, v in values.items()
    }


def weights_by_goal_display(engine: "ScoringEngine") -> Dict[str, Dict[str, float]]:
    """BUG 3 (fix) : dérive l'affichage dashboard (5 axes wQ/wL/wC/wG/wH,
    format attendu par dashboard/src/pages/Policies.jsx et
    components/Omnibar.jsx) DIRECTEMENT depuis les poids réellement
    utilisés par le calcul de score (engine.objective_weights, 4 axes
    aff/lat/cost/health). Avant ce correctif, `config.WEIGHTS_BY_GOAL`
    était une constante séparée, à la main, jamais utilisée par le calcul
    réel : le dashboard pouvait donc afficher des poids différents de ceux
    réellement appliqués. Il n'existe pas d'axe "charge GPU" séparé dans la
    formule réelle (gpu_utilization est déjà fondu dans health_score, voir
    ScoringEngine.score_models) : wG vaut donc toujours 0.0 ici — c'est
    exact, pas un oubli.
    """
    return {
        goal: {
            "wQ": weights["aff"],
            "wL": weights["lat"],
            "wC": weights["cost"],
            "wG": 0.0,
            "wH": weights["health"],
        }
        for goal, weights in engine.objective_weights.items()
        if goal != "speed"  # alias de "latency" (compat historique), pas un objectif distinct à afficher
    }


def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    """
    Normalise un dictionnaire de poids pour que leur somme soit égale à 1.0.
    Fonction requise par main.py.
    """
    if not weights:
        return {}
        
    total = sum(weights.values())
    if total <= 0:
        count = len(weights)
        return {k: 1.0 / count for k in weights}
        
    return {k: round(v / total, 4) for k, v in weights.items()}


class ScoringEngine:
    def __init__(self):
        # Configuration des poids selon l'objectif métier détecté
        self.objective_weights = {
            "cost":     {"aff": 0.35, "lat": 0.10, "cost": 0.45, "health": 0.10},
            "latency":  {"aff": 0.25, "lat": 0.55, "cost": 0.10, "health": 0.10},
            # aff monté à 0.80 (au lieu de 0.60) : avec la normalisation
            # coût/latence relative au batch (voir _minmax_normalize), un
            # écart extrême de coût/latence entre candidats (ex: capacités
            # provisionnées comme image_generation, où le rapport peut
            # atteindre 4-6x) peut sinon l'emporter sur un écart de qualité
            # modeste et faire gagner un modèle moins bon même en objectif
            # "quality". 0.80 aligne ce poids sur WEIGHTS_BY_GOAL["quality"]
            # ["wQ"] déjà utilisé côté /models (endpoint list_model_registry).
            "quality":  {"aff": 0.80, "lat": 0.05, "cost": 0.05, "health": 0.10},
            "balanced": {"aff": 0.40, "lat": 0.20, "cost": 0.20, "health": 0.20}
        }
        # Alias de compatibilité : certains appelants historiques utilisent
        # encore "speed" au lieu de "latency" (même valeur de business_goal).
        self.objective_weights["speed"] = self.objective_weights["latency"]

    def score_models(
        self,
        candidate_models: List[str],
        task_affinity: Dict[str, float],
        live_health: Dict[str, Dict[str, float]],
        business_objective: str = "balanced",
        max_cost_budget: float = 0.01
    ) -> Dict[str, float]:
        scores: Dict[str, float] = {}
        if not candidate_models:
            return scores

        weights = self.objective_weights.get(business_objective, self.objective_weights["balanced"])

        # Normalisation coût/latence RELATIVE à l'ensemble des candidats de
        # ce batch (voir _minmax_normalize) — remplace les anciennes
        # formules absolues qui saturaient à 0 pour des modèles hors de
        # l'échelle "chat texte" (ex: génération d'image).
        raw_latency = {
            m: live_health.get(m, {}).get("latency_ms", 500.0) for m in candidate_models
        }
        raw_cost = {
            m: live_health.get(m, {}).get("cost_per_1k_tokens", 0.005) for m in candidate_models
        }
        norm_latencies = _minmax_normalize(raw_latency, invert=True)
        norm_costs = _minmax_normalize(raw_cost, invert=True)

        for model in candidate_models:
            aff_score = task_affinity.get(model, 0.5)

            health_data = live_health.get(model, {})
            gpu_util = health_data.get("gpu_utilization", 0.5)

            norm_latency = norm_latencies.get(model, 0.5)
            norm_cost = norm_costs.get(model, 0.5)

            # Disponibilité
            health_score = max(0.0, 1.0 - gpu_util)
            
            # Formule globale de score composite
            composite_score = (
                weights["aff"] * aff_score +
                weights["lat"] * norm_latency +
                weights["cost"] * norm_cost +
                weights["health"] * health_score
            )
            
            scores[model] = float(np.round(composite_score, 4))

        return scores


# --- Wrapper de compatibilité pour main.py ---

def compute_score(
    model_name: str, 
    task_type: str = "general", 
    business_goal: str = "balanced", 
    history_score: float = 0.5,
    custom_weights: Dict[str, float] | None = None,
    live_metrics: Dict[str, float] | None = None,
    **kwargs  # Capture tous les autres arguments surprises que main.py pourrait envoyer
) -> float:
    """
    Interface appelée par main.py. Elle instancie le ScoringEngine 
    et intègre les métriques en temps réel (live_metrics).
    """
    engine = ScoringEngine()
    
    # 1. Construction de l'affinité
    task_affinity = {model_name: history_score}
    if task_type == "code" and "coder" in model_name.lower():
        task_affinity[model_name] = min(1.0, history_score + 0.3)
    elif task_type == "math" and "math" in model_name.lower():
        task_affinity[model_name] = min(1.0, history_score + 0.3)

    # 2. Utilisation des vraies métriques live de main.py (fallback si non fournies)
    if live_metrics is None:
        live_metrics = {
            "latency_ms": 250.0,
            "cost_per_1k_tokens": 0.001,
            "gpu_utilization": 0.3
        }
        
    live_health = {
        model_name: live_metrics
    }
    
    # Si l'utilisateur envoie ses propres poids
    if custom_weights:
        engine.objective_weights[business_goal] = normalize_weights(custom_weights)

    # 3. Calcul via votre moteur NumPy
    scores = engine.score_models(
        candidate_models=[model_name],
        task_affinity=task_affinity,
        live_health=live_health,
        business_objective=business_goal
    )
    
    return scores.get(model_name, 0.5)