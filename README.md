# 🧭 Adaptive LLM Router

Système agentique adaptatif de routage entre plusieurs LLMs, construit avec **LangGraph**, **FastAPI** et **React**.

Chaque requête traverse un pipeline d'agents qui l'analyse, choisit le meilleur modèle disponible selon un **objectif métier** (coût, qualité, latence...), exécute la requête avec repli automatique en cas d'échec, mesure la qualité réelle de la réponse, puis **ajuste ses scores internes** pour la prochaine requête.

```
Agent Analyse → Agent Décision → Exécution (vLLM / Groq / HF) → Agent Monitoring → Agent Évaluation → Agent Adaptation
```

<p align="center">
  <em>Dashboard React · Backend FastAPI + LangGraph · Monitoring Prometheus/Grafana</em>
</p>

<p align="center">
  <img src="docs/images/pipeline-agentique.jpeg" alt="Pipeline agentique — Adaptive LLM Router" width="900">
</p>

---

## Sommaire

- [Pourquoi ce projet](#-pourquoi-ce-projet)
- [Architecture](#-architecture)
- [La formule de score](#-la-formule-de-score)
- [Fonctionnalités](#-fonctionnalités)
- [Stack technique](#-stack-technique)
- [Structure du dépôt](#-structure-du-dépôt)
- [Démarrage rapide](#-démarrage-rapide)
- [Configuration (.env)](#-configuration-env)
- [API — endpoints principaux](#-api--endpoints-principaux)
- [Monitoring (Prometheus / Grafana)](#-monitoring-prometheus--grafana)
- [Déployer un vrai serveur vLLM (GPU)](#-déployer-un-vrai-serveur-vllm-gpu)
- [Tests](#-tests)
- [Limites connues & roadmap](#-limites-connues--roadmap)
- [Licence](#-licence)

---

## 🎯 Pourquoi ce projet

Router "en dur" toutes les requêtes vers un seul LLM est rarement optimal : un modèle petit et rapide suffit pour une question simple, un modèle plus gros est nécessaire pour du raisonnement complexe, et le bon choix change selon qu'on veut minimiser le **coût**, la **latence** ou maximiser la **qualité**.

Ce projet implémente un routeur adaptatif qui :
- analyse chaque requête (domaine, complexité, longueur attendue) ;
- score chaque modèle candidat selon une formule pondérée configurable par objectif métier ;
- exécute la requête avec **repli automatique** vers le candidat suivant si le premier échoue ou renvoie une réponse vide ;
- mesure la qualité réelle de la réponse (juge LLM échantillonné + feedback humain 👍/👎) ;
- **réinjecte ce signal** dans le score du modèle pour les requêtes suivantes (boucle d'adaptation).

## 🏗️ Architecture

```
                     ┌────────────────┐
   requête ────────► │  Agent Analyse │  domaine, complexité, type de contenu
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │ Agent Décision │  Score = wQ·Q + wL·L − wC·C − wG·G + wH·H
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │   Exécution    │  vLLM / Groq / OpenRouter / HF Image
                     │ (+ repli auto) │  avec repli en cascade sur le candidat suivant
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │Agent Monitoring│  latence, coût, qualité (proxy ou juge LLM)
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │Agent Évaluation│  compare résultat vs objectif métier
                     └───────┬────────┘
                             ▼
                     ┌────────────────┐
                     │Agent Adaptation│  met à jour le score historique H (EMA)
                     └────────────────┘
```

Le graphe est implémenté avec **LangGraph** (`backend/agents/graph.py`) ; chaque agent est un nœud indépendant et testable (`backend/agents/agent_*.py`).

<p align="center">
  <img src="docs/images/architecture-systeme.jpeg" alt="Architecture du système — Dashboard, Backend API, ChromaDB, PostgreSQL, Redis, Fournisseurs LLM, Monitoring" width="900">
</p>

## 📐 La formule de score

Chaque modèle candidat est noté par :

```
Score = wQ·Q + wL·L − wC·C − wG·G + wH·H
```

| Critère | Signification | Direction |
|---|---|---|
| `Q` | Qualité attendue du modèle sur ce type de tâche | ↑ favorisé |
| `L` | Vitesse (inverse de la latence) | ↑ favorisé |
| `C` | Coût par requête | ↓ pénalisé |
| `G` | Charge GPU actuelle (`vllm:num_requests_running/waiting`, `gpu_cache_usage_perc` scrapés en natif depuis vLLM, avec repli sur un compteur interne) | ↓ pénalisé |
| `H` | Score historique appris (EMA des performances passées + feedback humain) | ↑ favorisé |

Les poids `(wQ, wL, wC, wG, wH)` changent selon le **business goal** choisi dans le dashboard (`backend/core/config.py`) :

| `business_goal` | Cas d'usage typique |
|---|---|
| `cost` | Startup qui veut minimiser la facture LLM |
| `quality` | Cas d'usage critique (santé, juridique) qui veut la meilleure réponse possible |
| `latency` | Chatbot temps réel qui doit répondre en < 1s |
| `balanced` | Compromis par défaut |

Un objectif peut aussi être décrit **en langage naturel** (`POST /parse-objective`) : un LLM (avec repli par mots-clés si indisponible) traduit la phrase en `business_goal` + poids personnalisés.

## ✨ Fonctionnalités

- **Routage multi-critères** entre plusieurs modèles (Groq, OpenRouter, vLLM auto-hébergé, génération d'image via Hugging Face avec repli Pollinations.ai).
- **Repli en cascade** : en cas d'échec HTTP *ou* de réponse vide, le routeur retente automatiquement le candidat suivant du classement.
- **Boucle d'adaptation** : le score historique de chaque modèle est mis à jour après chaque requête (EMA), et encore affiné par le feedback humain 👍/👎.
- **Mémoire sémantique (RAG)** via ChromaDB + embeddings ONNX MiniLM locaux (`backend/core/semantic_memory.py`), sans clé API requise.
- **Découverte automatique de modèles** (`POST /models/discover`) sur OpenRouter, avec health-check périodique (`GET /health/vllm`, latence mesurée et persistée).
- **Juge de qualité LLM échantillonné** (20 % des requêtes par défaut) qui remplace le proxy "longueur de réponse" par une vraie évaluation de pertinence, tout en restant activable/désactivable.
- **Dashboard React** complet : routage en direct, Arena (comparaison A/B de modèles), Model Registry, Policies (objectifs métier), Logs avec replay et feedback, Monitoring (Grafana embarqué), Settings.
- **Métriques Prometheus natives** exposées par le backend (`GET /metrics`) + dashboard Grafana prêt à l'emploi.
- **Deux modes de backend LLM**, bascule à chaud depuis le dashboard : Groq (cloud, sans GPU) ou vrai serveur vLLM (GPU, voir plus bas).

## 🧱 Stack technique

| Composant | Techno |
|---|---|
| Orchestration des agents | [LangGraph](https://github.com/langchain-ai/langgraph) |
| API | FastAPI + Pydantic v2 (Pydantic Settings) |
| Base de données | PostgreSQL ([Neon](https://neon.tech) en cloud, ou local via Docker) |
| Cache / compteurs | Redis ([Upstash](https://upstash.com) en cloud, ou local) |
| Mémoire vectorielle | ChromaDB + embeddings ONNX MiniLM |
| Serving LLM | vLLM (GPU auto-hébergé) ou Groq / OpenRouter (cloud, compatible OpenAI) |
| Dashboard | React 18 + Vite + Recharts + React Flow |
| Monitoring | Prometheus + Grafana |
| Tests | Pytest + pytest-asyncio |

## 📁 Structure du dépôt

```
adaptive-llm-router/
├── .env.example              # Toutes les variables de configuration, commentées
├── backend/
│   ├── main.py                # Point d'entrée FastAPI, toutes les routes
│   ├── requirements.txt
│   ├── agents/                 # graph.py (LangGraph) + un fichier par agent
│   │   ├── agent_analyse.py
│   │   ├── agent_decision.py
│   │   ├── agent_monitoring.py
│   │   ├── agent_evaluation.py
│   │   ├── agent_adaptation.py
│   │   └── state.py
│   ├── core/                   # config, clients LLM, scoring, DB, discovery...
│   │   ├── config.py
│   │   ├── vllm_client.py
│   │   ├── scoring.py
│   │   ├── database.py
│   │   ├── discovery.py
│   │   ├── health.py
│   │   ├── live_load.py        # métriques natives Prometheus de vLLM
│   │   └── semantic_memory.py  # RAG / ChromaDB
│   ├── models/schemas.py       # schémas Pydantic (requêtes/réponses API)
│   ├── scripts/                # utilitaires de maintenance du registry
│   └── tests/                  # suite pytest
├── dashboard/                  # React + Vite
│   └── src/
│       ├── pages/               # Dashboard, Arena, Logs, ModelRegistry, Policies, Monitoring, Settings
│       └── components/
├── monitoring/                 # docker-compose.yml (Prometheus + Grafana), dashboards provisionnés
├── vllm/
│   ├── start_vllm.sh            # lance les 3 modèles vLLM (avec support quantization AWQ/GPTQ)
│   └── preuve_vllm_colab.ipynb  # notebook de preuve (GPU T4 gratuit)
└── AMELIORATIONS.md             # journal détaillé des évolutions du projet
```

## 🚀 Démarrage rapide

Ce mode fonctionne **sans Docker ni GPU** : le LLM est Groq (compatible OpenAI), PostgreSQL est Neon (cloud), Redis est Upstash (cloud).

### 1. Configuration

```bash
cp .env.example .env
```

Renseigne au minimum dans `.env` :
- `VLLM_API_KEY` — ta clé Groq ([console.groq.com/keys](https://console.groq.com/keys))
- `DATABASE_URL` — ton URL de connexion Neon
- `REDIS_HOST` / `REDIS_PASSWORD` — tes identifiants Upstash

### 2. Backend (FastAPI)

```bash
cd backend
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

- API interactive : http://localhost:8000/docs
- Santé : http://localhost:8000/health
- Métriques Prometheus : http://localhost:8000/metrics

Au premier lancement, `init_db()` crée automatiquement les tables nécessaires (`decisions`, registre des modèles...) dans la base configurée.

### 3. Dashboard (React + Vite)

Dans un second terminal :

```bash
cd dashboard
npm install
npm run dev
```

- Dashboard : http://localhost:3000

### 4. Tests

```bash
cd backend
pytest tests/ -v
```

`tests/test_business_goals_shift.py` reproduit un scénario de démonstration : à historique identique, on bascule l'objectif métier de `"cost"` vers `"quality"` et on vérifie que le modèle choisi bascule en conséquence.

## ⚙️ Configuration (.env)

Toutes les variables sont documentées dans [`.env.example`](.env.example). Résumé des groupes principaux :

| Groupe | Variables clés | Rôle |
|---|---|---|
| LLM (Groq) | `VLLM_BASE_URL`, `VLLM_API_KEY`, `MODEL_LLAMA`, `MODEL_QWEN`, `MODEL_DEEPSEEK` | Modèles servis en mode cloud (par défaut) |
| vLLM (GPU) | `VLLM_HOST`, `VLLM_URL_REASONING`, `VLLM_URL_QWEN`, `VLLM_URL_DEEPSEEK` | Endpoints d'un vrai serveur vLLM, activés via le toggle du dashboard |
| Découverte | `OPENROUTER_API_KEY` | Liste + appelle des modèles supplémentaires via OpenRouter |
| Base de données | `DATABASE_URL` | PostgreSQL (Neon ou local) |
| Cache | `REDIS_HOST`, `REDIS_PORT`, `REDIS_PASSWORD` | Redis (Upstash ou local) |
| Mémoire sémantique | `CHROMA_PERSIST_DIR` | Dossier de persistance ChromaDB (RAG local, sans clé API) |
| Objectif métier | `DEFAULT_BUSINESS_GOAL` | `cost` \| `quality` \| `latency` \| `balanced` |
| Métriques natives vLLM | `USE_VLLM_NATIVE_METRICS`, `VLLM_METRICS_CACHE_SECONDS`, `VLLM_METRICS_TIMEOUT_SECONDS` | Lecture de `GET {endpoint}/metrics` pour le critère G, avec repli automatique et silencieux |
| Juge de qualité | `QUALITY_JUDGE_ENABLED`, `QUALITY_JUDGE_SAMPLE_RATE`, `QUALITY_JUDGE_MODEL` | Évaluation LLM échantillonnée de la qualité des réponses |
| Quantization | `QUANTIZATION`, `GPU_MEMORY_UTIL` | Lu uniquement par `vllm/start_vllm.sh` (mode GPU) |

## 🔌 API — endpoints principaux

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/health` | Santé générale de l'API |
| `GET` | `/health/vllm` | Dernier état connu de chaque modèle (lecture seule, pensé pour du polling fréquent) |
| `POST` | `/route` | Fait tourner le pipeline complet (Analyse → ... → Adaptation) et renvoie la décision détaillée |
| `POST` | `/chat` | Requête de chat routée de bout en bout |
| `POST` | `/parse-objective` | Traduit un objectif métier en langage naturel en poids `(wQ, wL, wC, wG, wH)` |
| `GET` | `/models` | Liste des modèles connus (registry) |
| `POST` | `/models/register` | Enregistre un modèle manuellement |
| `POST` | `/models/discover` | Découvre les modèles disponibles via OpenRouter |
| `POST` | `/models/health-check` | Force un ping de tous les modèles |
| `GET` | `/decisions` | Historique des décisions de routage (avec feedback) |
| `POST` | `/decisions/{id}/feedback` | Enregistre un feedback humain 👍/👎 sur une décision |
| `POST` | `/decisions/{id}/replay` | Rejoue une décision passée |
| `POST` | `/arena` / `/arena/vote` | Comparaison A/B de deux modèles sur la même requête |
| `GET` | `/savings` | Estimation des économies réalisées par le routage adaptatif |
| `GET` | `/settings/backend-mode`, `PUT /settings/backend-mode` | Bascule Groq ↔ vLLM depuis le dashboard |
| `GET` | `/metrics` | Métriques Prometheus |

Documentation interactive complète (Swagger) : http://localhost:8000/docs une fois le backend lancé.

## 📊 Monitoring (Prometheus / Grafana)

Un dashboard Grafana préconfiguré est fourni (`monitoring/grafana/dashboards/routing_dashboard.json`).

```bash
cd monitoring
docker-compose up -d
```

- Prometheus : http://localhost:9090
- Grafana : http://localhost:3001 (anonyme activé, lecture seule)

Le backend expose ses métriques sur `GET /metrics` (scrapées par Prometheus via `host.docker.internal`, voir `monitoring/prometheus.yml`).

Pour arrêter uniquement le monitoring sans toucher au reste :

```bash
cd monitoring
docker-compose down
```

## 🖥️ Déployer un vrai serveur vLLM (GPU)

Le mode par défaut (Groq) ne nécessite aucun GPU. Pour tester le routeur contre un **vrai** serveur vLLM (3 modèles servis en parallèle), deux options :

- **Notebook Colab** (`vllm/preuve_vllm_colab.ipynb`) — GPU T4 gratuit, aucune installation locale, preuve rapide de compatibilité.
- **VM GPU dédiée** (ex. Azure NC-series) — voir la procédure complète ci-dessous.

<details>
<summary><strong>Procédure de démarrage/arrêt d'une VM Azure vLLM</strong> (cliquer pour dérouler)</summary>

> Remplace `20.111.33.163` par l'IP publique actuelle de ta VM (récupérée à l'étape 2).

#### Démarrage

```powershell
# 1. Démarrer la VM (PowerShell, en local)
az vm start --resource-group rg-vllm-demo --name vllm-demo

# 2. Récupérer l'IP publique
az vm show --resource-group rg-vllm-demo --name vllm-demo -d --query "publicIps" -o tsv

# 3. Ouvrir le port 8000 si besoin
az vm open-port --resource-group rg-vllm-demo --name vllm-demo --port 8000

# 4. Se connecter en SSH
ssh azureuser@20.111.33.163
```

Puis, dans la session SSH :

```bash
# 5. Nettoyer les anciens processus vLLM
pkill -f "vllm.entrypoints"
sleep 5
nvidia-smi   # doit afficher "No running processes found" avant de continuer
# si des PID restent : sudo kill -9 <PID>

# 6. Activer l'environnement
source vllm-env/bin/activate
export VLLM_USE_FLASHINFER_SAMPLER=0

# 7. Lancer les 3 modèles (ou : bash start_vllm.sh depuis ~/)
nohup python3 -m vllm.entrypoints.openai.api_server \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --served-model-name llama-3-8b-instruct \
  --host 0.0.0.0 --port 8001 --gpu-memory-utilization 0.27 \
  --max-model-len 2048 --enforce-eager > vllm-8001.log 2>&1 &
sleep 40

nohup python3 -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name qwen-2.5-7b-instruct \
  --host 0.0.0.0 --port 8002 --gpu-memory-utilization 0.27 \
  --max-model-len 2048 --enforce-eager > vllm-8002.log 2>&1 &
sleep 20

nohup python3 -m vllm.entrypoints.openai.api_server \
  --model deepseek-ai/deepseek-coder-1.3b-instruct \
  --served-model-name deepseek-coder-6.7b \
  --host 0.0.0.0 --port 8003 --gpu-memory-utilization 0.27 \
  --max-model-len 2048 --enforce-eager > vllm-8003.log 2>&1 &
sleep 20

# 8. Vérifier que les 3 modèles répondent
curl http://localhost:8001/v1/models
curl http://localhost:8002/v1/models
curl http://localhost:8003/v1/models
```

> 💡 Les étapes 6 à 8 peuvent être remplacées par une seule commande si `start_vllm.sh` est présent dans `~/` sur la VM : `bash start_vllm.sh`.

#### Grafana / Prometheus sur la VM (optionnel)

```bash
cd ~/monitoring
docker-compose up -d      # démarrer
docker-compose ps         # vérifier
docker-compose down       # arrêter, sans arrêter vLLM
```

Accès (à adapter avec l'IP courante) : Prometheus `http://<IP>:9090`, Grafana `http://<IP>:3000`.

#### Fin de session — toujours désallouer la VM pour ne pas payer le GPU inutilement

```powershell
az vm deallocate --resource-group rg-vllm-demo --name vllm-demo
az vm get-instance-view --resource-group rg-vllm-demo --name vllm-demo --query "instanceView.statuses[1]" -o tsv
# doit afficher : PowerState/deallocated
```

#### Dépannage rapide

```bash
# "Address already in use" au lancement d'un modèle
sudo lsof -i :8001    # remplace le port concerné
sudo kill -9 <PID>

# État du GPU
nvidia-smi

# Logs d'un modèle en cas de crash
cat vllm-8001.log    # ou 8002 / 8003
```

</details>

Une fois la VM démarrée, bascule le backend en mode vLLM depuis le dashboard (page **Settings**) ou via `PUT /settings/backend-mode`, en renseignant `VLLM_HOST` (et les URLs par modèle si les ports diffèrent) dans `.env`.

Pour activer la **quantization** (AWQ/GPTQ) sur la VM afin de réduire l'empreinte VRAM, voir `QUANTIZATION` et `GPU_MEMORY_UTIL` dans `.env.example` — nécessite de pointer les variables `MODEL_*` vers des variantes déjà quantifiées sur Hugging Face.

## ✅ Tests

```bash
cd backend
pytest tests/ -v
```

La suite couvre notamment :
- le scoring et le classement des candidats (`test_scoring.py`) ;
- le comportement de chaque agent (`test_agents.py`) ;
- la bascule de comportement selon l'objectif métier (`test_business_goals_shift.py`) ;
- le registry de modèles et l'historique (`test_registry_and_history.py`) ;
- la mémoire sémantique / RAG (`test_semantic_memory.py`) ;
- les métriques natives vLLM, le juge de qualité LLM et le feedback humain (`test_improvements.py`, 100 % hors-ligne, aucune vraie base ni réseau requis).

## 🗺️ Limites connues & roadmap

Voir [`AMELIORATIONS.md`](AMELIORATIONS.md) pour le détail complet de chaque évolution, ses fichiers modifiés et ses limites assumées. En résumé :

- Le juge de qualité LLM reste un proxy imparfait (biais possible) — le feedback humain 👍/👎 est le signal le plus fiable disponible aujourd'hui.
- La quantization (AWQ/GPTQ) n'a d'intérêt que si les 3 modèles doivent tenir sur un GPU à VRAM limitée (ex. Colab T4 16 Go) ; elle exige des variantes de modèles déjà quantifiées.
- Le notebook Colab prouve la compatibilité avec un vrai serveur vLLM sur **un seul modèle** à la fois — pas encore les 3 modèles simultanément en production sans GPU plus grand ou quantization.
- Comparaison chiffrée avec vLLM Semantic Router / Production Stack : hypothèse de conception argumentée, pas encore un résultat mesuré.

## 📄 Licence

Projet interne / démonstration — à compléter selon le choix de licence retenu pour la publication (ex. MIT).
