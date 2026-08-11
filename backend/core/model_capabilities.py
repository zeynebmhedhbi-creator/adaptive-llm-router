"""
core/model_capabilities.py

Le endpoint GET /models d'un fournisseur OpenAI-compatible (Groq en
particulier) renvoie TOUS ses modèles hébergés, sans distinction de
modalité : des modèles de chat (llama-3.3-70b-versatile...) mais aussi des
modèles de transcription audio (whisper-*), de synthèse vocale
(canopylabs/orpheus-*), et des classifieurs de sécurité/modération
(*-prompt-guard-*, *-guard-*, gpt-oss-safeguard-*).

`core/discovery.py` les enregistrait tous dans le Model Registry comme des
candidats de routage valides, avec pour seule conséquence observée : un
modèle de transcription (whisper-large-v3) choisi comme "meilleur pour le
code", qui échoue ensuite à l'exécution (il ne répond pas à
/chat/completions) et déclenche un repli automatique — masquant le vrai
bug plutôt que de le corriger.

Ce module fournit un filtre simple, appliqué à la construction de
`candidate_models` (agents/agent_analyse.py et agent_decision.py) : seuls
les modèles réellement capables de chat completion sont proposés au
routeur.

Deuxième catégorie exclue, découverte le 03/08/2026 : les MÉTA-ROUTEURS
d'OpenRouter (ex: "openrouter/auto", "openrouter/pareto-code",
"openrouter/fusion"). Ce ne sont PAS des modèles — ce sont eux-mêmes des
routeurs qui redirigent en coulisses vers un modèle choisi par LEUR propre
logique, avec une facturation variable (somme des appels réels).

La correction PRINCIPALE est désormais dans `core/discovery.py`
(`_is_variable_pricing` exclut ces entrées dès la découverte, avant même
qu'elles entrent dans le Registre). Les motifs ci-dessous ne servent plus
que de FILET DE SÉCURITÉ pour :
  1. Les entrées déjà enregistrées en base AVANT ce correctif (elles
     gardent leur ancien nom, parfois même doublé :
     "openrouter/openrouter/pareto-code") — un simple redéploiement backend
     suffit à les faire disparaître des candidats grâce à ce filtre, sans
     purge manuelle de la table.
  2. Un futur fournisseur qui exposerait un méta-routeur SANS le signaler
     par un prix variable (-1) — cas non couvert par discovery.py.
"""
from __future__ import annotations

# Motifs (sous-chaînes, en minuscules) identifiant des modèles connus pour
# NE PAS être des modèles de chat-completion généralistes. Basé sur le
# catalogue Groq actuel ; à étendre si de nouveaux fournisseurs/modalités
# sont ajoutés au registre.
_NON_CHAT_PATTERNS: tuple[str, ...] = (
    "whisper",          # transcription audio (Whisper large v3 / turbo)
    "orpheus",          # synthèse vocale (text-to-speech)
    "tts",              # synthèse vocale (autres fournisseurs)
    "playai",           # synthèse vocale (PlayAI sur Groq)
    "prompt-guard",      # classifieur de sécurité (détection de prompt injection)
    "llama-guard",      # classifieur de modération de contenu
    "-guard-",           # motif générique pour d'autres classifieurs *-guard-*
    "safeguard",         # ex: gpt-oss-safeguard-20b (classifieur de politique)
    "embed",             # modèles d'embedding (pas de génération de texte)
    "rerank",            # modèles de reranking (recherche, pas de chat)
    "openrouter/auto",   # méta-routeur OpenRouter "Auto Router" — filet de sécurité (voir discovery.py)
    "pareto-code",       # méta-routeur OpenRouter "Pareto Code Router" — idem
    "pareto-router",     # variante/alias éventuel du même méta-routeur
    "fusion",            # méta-routeur OpenRouter "Fusion" (panel de modèles + juge) — idem
)


def is_chat_completion_model(name: str) -> bool:
    """True si `name` désigne vraisemblablement un modèle de chat-completion
    généraliste (candidat valide pour le routeur), False s'il s'agit d'une
    modalité différente (audio, TTS, classifieur...) ou d'un méta-routeur
    (délègue lui-même à un autre modèle) qui ne doit jamais être proposé
    comme réponse directe à une requête de chat/code/texte."""
    lowered = name.lower()
    return not any(pattern in lowered for pattern in _NON_CHAT_PATTERNS)


def filter_chat_models(names: list[str]) -> list[str]:
    """Filtre une liste de noms de modèles, ne garde que les candidats
    chat-completion valides."""
    return [n for n in names if is_chat_completion_model(n)]
def filter_models_by_capability(model_names: list[str], capability: str) -> list[str]:
    """Ne garde que les modèles possédant réellement `capability`.

    Utilisé quand une tâche exige une capacité spéciale (ex: image_generation) :
    contrairement à filter_chat_models(), qui exclut seulement les modalités
    connues comme "pas du chat", ce filtre est POSITIF — il n'inclut que les
    modèles confirmés pour la capacité demandée, pour ne jamais proposer un
    modèle de génération d'image comme candidat "chat" (ou l'inverse).
    """
    return [n for n in model_names if capability in capabilities_for(n)]

# ---------------------------------------------------------------------------
# Capacités (modalités) — DISTINCT du `domain` texte libre (core/database.py)
# qui sert uniquement à classer la QUALITÉ d'un modèle *à l'intérieur* d'une
# capacité (ex: quel modèle de chat est le meilleur en code). La capacité,
# elle, répond à une question binaire : ce modèle peut-il littéralement
# traiter cette modalité de requête ? Avec l'ancien code, un modèle de chat
# avait toujours task_affinity > 0 pour "image" (repli "general" * 0.9), ce
# qui laissait croire au routeur — et à l'utilisateur via le dashboard —
# qu'un modèle texte est "spécialisé" pour générer des images. C'est FAUX :
# aucun LLM de chat ne peut générer d'image, quel que soit son score de
# qualité. Cette table empêche ce mensonge silencieux.
_CAPABILITY_PATTERNS: dict[str, tuple[str, ...]] = {
    "audio_transcription": ("whisper",),
    "tts": ("orpheus", "tts", "playai"),
    "moderation": ("prompt-guard", "llama-guard", "-guard-", "safeguard"),
    "embedding": ("embed",),
    "rerank": ("rerank",),
    "image_generation": ("flux", "sdxl", "stable-diffusion", "dall-e", "imagen"),
}

# Requêtes dont le task_type détecté exige une capacité qu'AUCUN LLM de chat
# ne possède. Si le registre ne contient aucun modèle avec cette capacité,
# le routeur ne doit jamais se replier silencieusement sur "le meilleur
# généraliste texte" en le faisant passer pour un choix pertinent.
REQUIRED_CAPABILITY_BY_TASK_TYPE: dict[str, str] = {
    "image": "image_generation",
    "image_generation": "image_generation",
    "audio_transcription": "audio_transcription",
    "transcription": "audio_transcription",
    "tts": "tts",
    "text_to_speech": "tts",
}


def capabilities_for(name: str) -> set[str]:
    """Renvoie l'ensemble des capacités (modalités) détectées pour un nom de
    modèle. Un modèle qui ne matche aucun motif spécial est considéré comme
    un modèle de chat-completion généraliste (capacité "chat")."""
    lowered = name.lower()
    caps = {
        cap for cap, patterns in _CAPABILITY_PATTERNS.items()
        if any(p in lowered for p in patterns)
    }
    if not caps and is_chat_completion_model(name):
        caps.add("chat")
    return caps


def required_capability_for_task(task_type: str) -> str | None:
    """Capacité obligatoire pour ce task_type, ou None si un modèle de chat
    généraliste suffit (cas normal : code, math, general, text_processing...)."""
    return REQUIRED_CAPABILITY_BY_TASK_TYPE.get((task_type or "").lower())


def registry_has_capability(model_names: list[str], capability: str) -> bool:
    return any(capability in capabilities_for(name) for name in model_names)