from typing import Dict, Any

class TaskAffinityEvaluator:
    def __init__(self):
        # Matrice d'affinité révisée : les modèles de code reçoivent de vrais scores élevés
        self.affinity_matrix: Dict[str, Dict[str, float]] = {
            "code": {
                "deepseek-coder": 0.98,
                "qwen-2.5-coder": 0.92,
                "llama-3.3-70b-versatile": 0.75,
                "llama-3.1-8b": 0.50
            },
            "math": {
                "qwen-2.5-coder": 0.88,
                "deepseek-coder": 0.85,
                "llama-3.3-70b-versatile": 0.90,
                "llama-3.1-8b": 0.45
            },
            "general": {
                "llama-3.3-70b-versatile": 0.95,
                "llama-3.1-8b": 0.80,
                "qwen-2.5-coder": 0.65,
                "deepseek-coder": 0.60
            }
        }

    def compute_affinity(self, domain: str, complexity: float) -> Dict[str, float]:
        domain_scores = self.affinity_matrix.get(domain, self.affinity_matrix["general"])
        adjusted_scores: Dict[str, float] = {}

        for model, base_score in domain_scores.items():
            # Bonus explicite pour les modèles spécialisés si la tâche est complexe
            if complexity > 0.7 and domain == "code":
                if "coder" in model:
                    boost = 1.15
                else:
                    boost = 0.85
            else:
                boost = 1.0

            adjusted_scores[model] = min(1.0, base_score * boost)

        return adjusted_scores