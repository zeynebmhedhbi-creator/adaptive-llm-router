"""
Configuration centrale : connexions, modèles disponibles, et surtout les poids
(wQ, wL, wC, wG, wH) de la formule de score (slide 20) :

    Score = wQ·Q + wL·L - wC·C - wG·G + wH·H

Les poids changent selon le business_goal (slide 14 / slide 29) :
- "cost"     -> une startup qui veut réduire les coûts
- "quality"  -> un hôpital qui veut la meilleure qualité possible
- "latency"  -> un chatbot bancaire qui veut répondre en < 1s
- "balanced" -> compromis par défaut
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/core/config.py -> on cherche le .env à 2 endroits possibles :
# - backend/.env (à côté de main.py)
# - la racine du projet, un niveau au-dessus de backend/
# Les deux chemins sont passés à pydantic-settings ; le dernier fichier
# trouvé dans la liste a la priorité s'il existe.
_BACKEND_DIR = Path(__file__).resolve().parents[1]
_PROJECT_ROOT = _BACKEND_DIR.parent
_ENV_FILES = (str(_PROJECT_ROOT / ".env"), str(_BACKEND_DIR / ".env"))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=_ENV_FILES, extra="ignore", protected_namespaces=("settings_",)
    )

    # vLLM
    vllm_base_url: str = "http://localhost:8001/v1"
    vllm_api_key: str = "not-needed"

    # VM Azure vLLM (mode "vllm" du toggle dashboard) : IP publique du VM,
    # + surcharges optionnelles par modèle si les ports diffèrent du
    # standard 8001/8002/8003 de start_vllm.sh.
    #
    # BUG (fix) : ces valeurs DOIVENT être lues via pydantic-settings
    # (donc via `settings.vllm_host`, pas `os.getenv("VLLM_HOST")`).
    # Charger un .env avec pydantic-settings ne l'injecte PAS dans
    # os.environ du process — os.getenv() ne voyait donc jamais ces
    # valeurs, même correctement définies dans .env et même après
    # redémarrage complet du backend (RuntimeError "VLLM_HOST n'est pas
    # défini" systématique dès qu'on passait en mode vLLM).
    vllm_host: str = ""
    vllm_url_reasoning: str = ""
    vllm_url_qwen: str = ""
    vllm_url_deepseek: str = ""

    # Clé pour les modèles découverts/appelés via OpenRouter (core.discovery,
    # source "openrouter/*" du Model Registry). Vide = les modèles OpenRouter
    # restent listés (le catalogue public ne nécessite pas de clé) mais ne
    # pourront pas être réellement appelés en génération.
    openrouter_api_key: str = ""
    huggingface_api_key: str = ""
    model_llama: str = "llama-3.1-8b-instant"
    model_qwen: str = "llama-3.3-70b-versatile"
    model_deepseek: str = "llama-3.1-8b-instant"

    default_business_goal: str = "balanced"

    # PostgreSQL
    database_url: str = "postgresql://router_user:router_pass@localhost:5432/router_db"

    # Redis
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_password: str = ""

    log_level: str = "INFO"

    # CORS : liste d'origines autorisées séparées par des virgules.
    # Par défaut on limite au dashboard Vite en local (ports par défaut de
    # `npm run dev` / `vite preview`) plutôt que "*" — un wildcard combiné à
    # une API qui accepte des credentials ou tourne un jour derrière une IP
    # publique est une porte ouverte inutile pour un projet qui n'a besoin
    # que du dashboard local comme client. Surchargeable via .env
    # (CORS_ALLOWED_ORIGINS=https://mon-domaine.example,http://autre-host).
    cors_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173"

    @property
    def cors_allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    # -----------------------------------------------------------------
    # Politique d'apprentissage adaptatif (section 5.5/5.7 du document de
    # conception). Tout est configurable via .env pour pouvoir l'ajuster
    # sans toucher au code.
    # -----------------------------------------------------------------

    # Moyenne mobile de mise à jour du score historique H :
    # Score_nouveau = ALPHA * Score_ancien + (1 - ALPHA) * Performance
    # proche de 1 = mémoire longue et stable ; proche de 0 = adaptation rapide.
    adaptation_alpha: float = 0.8

    # Exploration epsilon-greedy (section 5.7 "Phase d'exploration" / 2.4.b) :
    # probabilité d'ignorer volontairement le score et de tester un modèle
    # au hasard, pour que les modèles peu utilisés restent évalués.
    #
    # DÉCISION PRODUIT (mise à 0 par défaut) : ce mécanisme contredit
    # directement l'exigence "je veux vraiment le meilleur modèle quand je
    # choisis un objectif" — avec 0.15, un choix sur ~7 est un modèle
    # aléatoire sans rapport avec l'objectif métier choisi, ce qui a été
    # observé et signalé comme "sous-optimal"/déroutant lors des tests
    # (badge "exploration" peu visible pour l'utilisateur final). Le
    # mécanisme reste disponible et fonctionnel — il suffit de remettre
    # EXPLORATION_EPSILON à une valeur > 0 dans .env — mais désactivé par
    # défaut pour un comportement 100% déterministe et présentable à un
    # client. Si vous le réactivez un jour en production pour un vrai
    # apprentissage continu, prévoyez un indicateur plus visible côté
    # dashboard que le badge actuel, pour ne pas donner l'impression d'un
    # bug quand un modèle "hors sujet" est choisi.
    exploration_epsilon: float = 0.0

    # Poids adaptatif de l'historique (section 2.4.a) : un modèle jamais
    # testé (n_requests=0) a un historique peu fiable (poids h_weight_min),
    # un modèle avec au moins h_weight_ramp requêtes voit son historique
    # peser au maximum (h_weight_max) dans la formule de décision.
    h_weight_min: float = 0.1
    h_weight_max: float = 0.9
    h_weight_ramp: int = 6

    # Score de départ neutre et réaliste (section 2.4.c) pour un couple
    # (modèle, type de tâche) jamais observé — recalibré à 0.27 (pas 0.5)
    # pour être cohérent avec l'échelle réelle du Global Utility Score.
    history_seed_score: float = 0.27

    # Nombre de requêtes concurrentes considéré comme "pleine charge" (100%)
    # pour le calcul du gpu_load LIVE par modèle (core/live_load.py). Utilisé
    # en repli quand les métriques natives vLLM (voir plus bas) ne sont pas
    # disponibles (ex. Groq/OpenRouter qui n'exposent pas /metrics).
    max_concurrent_per_model: int = 4

    # -----------------------------------------------------------------
    # Métriques natives vLLM (amélioration du critère G / gpu_load,
    # core/live_load.py) : au lieu de compter uniquement les requêtes
    # envoyées PAR CE PROCESS, on interroge directement l'endpoint
    # Prometheus natif de vLLM (GET {base_url}/metrics), qui connaît la
    # vraie charge du serveur (toutes requêtes confondues, tous workers
    # confondus). Repli automatique sur le compteur interne si /metrics
    # n'est pas joignable (cas Groq/OpenRouter, ou vLLM non démarré).
    # -----------------------------------------------------------------
    use_vllm_native_metrics: bool = True
    vllm_metrics_cache_seconds: float = 3.0
    vllm_metrics_timeout_seconds: float = 2.0

    # -----------------------------------------------------------------
    # Juge de qualité LLM (amélioration d'agent_monitoring.py) : remplace
    # progressivement le proxy "longueur de la réponse" par un vrai
    # jugement LLM (0..1) de la pertinence de la réponse par rapport à la
    # question posée. Activé par échantillonnage (quality_judge_sample_rate)
    # pour ne pas alourdir la latence/coût de CHAQUE requête — les requêtes
    # non échantillonnées gardent l'ancien proxy comme avant.
    # -----------------------------------------------------------------
    quality_judge_enabled: bool = True
    quality_judge_sample_rate: float = 1.0
    # Modèle interne utilisé comme juge — volontairement DIFFÉRENT du
    # modèle de raisonnement du routeur (ROUTER_REASONING_MODEL dans
    # reasoning_llm.py) pour limiter le biais d'auto-évaluation quand le
    # modèle jugé est aussi llama-3-8b-instruct.
    quality_judge_model: str = "qwen-2.5-7b-instruct"

    # -----------------------------------------------------------------
    # Feedback utilisateur explicite (POST /decisions/{id}/feedback) :
    # alpha DÉDIÉ, plus conservateur que adaptation_alpha (0.8 par défaut)
    # -> un seul clic humain ne doit pas faire basculer trop fort le score
    # H d'un modèle sur lequel des dizaines de requêtes automatiques ont
    # déjà voté. 0.9 = le feedback ne compte que pour 10% de la mise à jour
    # (contre 20% pour une mesure automatique classique).
    # -----------------------------------------------------------------
    feedback_alpha: float = 0.9

    # -----------------------------------------------------------------
    # Global Utility Score (agents/agent_evaluation.py) : plafond de
    # normalisation de la latence, en millisecondes. Au-delà de ce plafond,
    # latency_norm est plafonné à 1.0 (pénalité latence maximale).
    #
    # IMPORTANT (calibration) : la valeur par défaut ci-dessus (30s) est
    # calée sur les latences RÉELLEMENT observées en test sur ce
    # déploiement (16 600 ms à 25 900 ms, capture d'écran client du
    # 08/08/2026, objectifs cost/quality/latency/balanced) — pas une
    # estimation théorique. Cette valeur DOIT être réajustée si tu changes
    # d'infrastructure (ex: modèle de raisonnement plus rapide pour l'Agent
    # Décision, cache de embeddings, etc.) : mesure ta latence p95 réelle
    # (colonne latency_ms de la table `decisions`) et fixe le plafond
    # légèrement au-dessus, sinon la métrique perd sa capacité à
    # discriminer les requêtes "normales" des requêtes "anormalement
    # lentes". Avec l'ancienne valeur codée en dur (5000ms), toute requête
    # dépassant 5s — quasi systématique dès qu'un raisonnement LLM est
    # impliqué — plafonnait latency_norm à 1.0, écrasant le Global Utility
    # Score vers 0 pour presque toutes les décisions, quel que soit
    # l'objectif métier.
    # -----------------------------------------------------------------
    latency_norm_ceiling_ms: float = 30000.0


@lru_cache
def get_settings() -> Settings:
    return Settings()


# ---------------------------------------------------------------------------
# BUG 3 (fix) : cette constante a été SUPPRIMÉE. Elle dupliquait, avec des
# valeurs différentes et jamais synchronisées, les poids réellement
# utilisés par le calcul de score (core.scoring.ScoringEngine.objective_weights).
# Le dashboard pouvait donc afficher des poids qui n'étaient pas ceux
# réellement appliqués lors du routage.
#
# Remplacement : core.scoring.weights_by_goal_display(scoring_engine) dérive
# maintenant cet affichage 5 axes DIRECTEMENT depuis les poids réels — une
# seule source de vérité. Voir backend/main.py, endpoint GET /models.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Profil de DÉPART (bootstrap seed) de chaque modèle, valeurs normalisées 0..1.
# ---------------------------------------------------------------------------
MODEL_PROFILES: dict[str, dict[str, float]] = {
    "llama-3-8b-instruct": {
        "quality": 0.75,      # Q : bon généraliste
        "latency": 0.90,      # L : rapide
        "cost": 0.30,         # C : faible coût
        "gpu_load": 0.20,     # G : disponible
    },
    "qwen-2.5-7b-instruct": {
        "quality": 0.72,
        "latency": 0.85,
        "cost": 0.25,
        "gpu_load": 0.30,
    },
    "deepseek-coder-6.7b": {
        "quality": 0.95,
        "latency": 0.40,
        "cost": 0.80,
        "gpu_load": 0.90,
    },
}

# ---------------------------------------------------------------------------
# Mode runtime Groq <-> vLLM (bouton dashboard, comme le toggle clair/sombre).
# État en mémoire process (pas besoin de Redis/DB pour ça) : par défaut
# "groq" à chaque démarrage du backend, ce qui est le choix le plus sûr
# (jamais de démo qui démarre accidentellement en mode vLLM si le VM Azure
# n'est pas allumé). Le switch se fait à chaud via PUT /settings/backend-mode
# (backend/main.py), sans relancer uvicorn.
# ---------------------------------------------------------------------------
_backend_mode: str = "groq"


def get_backend_mode() -> str:
    return _backend_mode


def set_backend_mode(mode: str) -> str:
    global _backend_mode
    if mode not in ("groq", "vllm"):
        raise ValueError(f"Mode invalide : {mode!r} (attendu 'groq' ou 'vllm')")
    _backend_mode = mode
    return _backend_mode


# ---------------------------------------------------------------------------
# Endpoint par modèle — dépend du mode runtime ci-dessus.
#   - "groq"  : les 3 modèles appellent Groq (settings.vllm_base_url),
#     comportement historique, aucun risque.
#   - "vllm"  : les 3 modèles appellent le VM Azure (VLLM_HOST + ports
#     8001/8002/8003, réglage identique à start_vllm.sh).
# ---------------------------------------------------------------------------
def get_model_endpoints() -> dict[str, str]:
    settings = get_settings()
    if get_backend_mode() == "vllm":
        # BUG (fix) : on lit désormais `settings.vllm_host` (champ
        # pydantic-settings, alimenté par .env) au lieu de
        # `os.getenv("VLLM_HOST")`. pydantic-settings charge le .env dans
        # l'objet Settings mais N'INJECTE PAS ces valeurs dans os.environ
        # du process — os.getenv() ne les voyait donc jamais, même avec un
        # .env correctement rempli et le backend redémarré (RuntimeError
        # "VLLM_HOST n'est pas défini" systématique en mode vLLM).
        host = settings.vllm_host
        if not host:
            raise RuntimeError(
                "Mode vLLM activé mais VLLM_HOST n'est pas défini dans .env "
                "(IP publique du VM Azure, ex. http://20.x.x.x)."
            )
        return {
            "llama-3-8b-instruct": settings.vllm_url_reasoning or f"{host}:8001/v1",
            "qwen-2.5-7b-instruct": settings.vllm_url_qwen or f"{host}:8002/v1",
            "deepseek-coder-6.7b": settings.vllm_url_deepseek or f"{host}:8003/v1",
        }
    return {
        "llama-3-8b-instruct": settings.vllm_base_url,
        "qwen-2.5-7b-instruct": settings.vllm_base_url,
        "deepseek-coder-6.7b": settings.vllm_base_url,
    }


def get_model_api_names() -> dict[str, str]:
    settings = get_settings()
    if get_backend_mode() == "vllm":
        # Doit correspondre exactement aux --served-model-name de start_vllm.sh
        return {
            "llama-3-8b-instruct": "llama-3-8b-instruct",
            "qwen-2.5-7b-instruct": "qwen-2.5-7b-instruct",
            "deepseek-coder-6.7b": "deepseek-coder-6.7b",
        }
    return {
        "llama-3-8b-instruct": settings.model_llama,
        "qwen-2.5-7b-instruct": settings.model_qwen,
        "deepseek-coder-6.7b": settings.model_deepseek,
    }


# Tâches simples associées à un mot-clé (filet de sécurité)
TASK_KEYWORDS: dict[str, list[str]] = {
    "code": ["code", "python", "fonction", "bug", "script", "programme", "debug"],
    "traduction": ["traduis", "traduction", "translate"],
    "resume": ["résume", "résumé", "summary", "synthèse"],
    "general": [],  # fallback
}