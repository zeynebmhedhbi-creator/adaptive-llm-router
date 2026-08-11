export const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000";

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    let detail = "";
    try {
      detail = (await res.json()).detail || "";
    } catch {
      /* ignore */
    }
    throw new Error(`${res.status} ${res.statusText}${detail ? " — " + detail : ""}`);
  }
  return res.json();
}

// GET /health
export const getHealth = () => request("/health");

// GET /health/vllm — état par modèle (léger, relit la base, pas de re-ping),
// pensé pour être appelé souvent (polling dashboard).
export const getVllmHealth = () => request("/health/vllm");

// GET /settings/backend-mode — "groq" ou "vllm", lu par le toggle Topbar
// au chargement de chaque page.
export const getBackendMode = () => request("/settings/backend-mode");

// PUT /settings/backend-mode — bascule à chaud, sans redémarrer le backend.
export const setBackendMode = (mode) =>
  request("/settings/backend-mode", {
    method: "PUT",
    body: JSON.stringify({ mode }),
  });

// POST /route
export const postRoute = (prompt, business_goal, custom_weights, content_type_hint) =>
  request("/route", {
    method: "POST",
    body: JSON.stringify({
      prompt,
      business_goal,
      custom_weights: custom_weights || undefined,
      content_type_hint: content_type_hint || undefined,
    }),
  });

// GET /history?limit=
export const getHistory = (limit = 15) => request(`/history?limit=${limit}`);

// GET /models
export const getModels = () => request("/models");

// POST /models/register — Model Registry dynamique (section 6.5)
export const postRegisterModel = (payload) =>
  request("/models/register", { method: "POST", body: JSON.stringify(payload) });

// GET /decisions?limit=
export const getDecisions = (limit = 50) => request(`/decisions?limit=${limit}`);

// POST /models/discover?skip_existing= — découverte automatique (OpenRouter
// + fournisseur OpenAI-compatible configuré) : "beaucoup de modèles", pas
// seulement les 3 du bootstrap.
export const postDiscoverModels = (skipExisting = true) =>
  request(`/models/discover?skip_existing=${skipExisting}`, { method: "POST" });

// POST /models/health-check — reping tous les modèles du registre
export const postHealthCheck = () => request("/models/health-check", { method: "POST" });

// POST /parse-objective — pilotage par langage naturel (Objective Parser Agent)
export const postParseObjective = (text) =>
  request("/parse-objective", { method: "POST", body: JSON.stringify({ text }) });

// POST /chat — Chatbot MLOps (RAG structuré sur la table `decisions`).
// Le backend attend { question: str } (voir models/schemas.ChatRequest),
// PAS { message: str } — à respecter côté frontend pour éviter un 422.
export const postChat = (question) =>
  request("/chat", { method: "POST", body: JSON.stringify({ question }) });

// GET /savings?days= — Gamification des économies (idée F).
export const getSavings = (days = 30) => request(`/savings?days=${days}`);

// POST /simulate-policy — Simulateur "what-if" (idée B) : rejoue les
// dernières décisions avec une pondération hypothétique, sans appeler vLLM.
export const postSimulatePolicy = (business_goal, custom_weights, limit = 20) =>
  request("/simulate-policy", {
    method: "POST",
    body: JSON.stringify({ business_goal, custom_weights: custom_weights || undefined, limit }),
  });

// POST /decisions/{id}/replay — Mode replay (idée #7) : rejoue une décision
// passée avec la politique ACTUELLE (vraie ré-exécution, pas une simulation).
export const postReplayDecision = (decisionId) =>
  request(`/decisions/${decisionId}/replay`, { method: "POST" });

// POST /decisions/{id}/feedback — 👍/👎 humain sur une décision passée,
// injecté dans le score historique H (voir backend/main.py).
export const postFeedback = (decisionId, feedback) =>
  request(`/decisions/${decisionId}/feedback`, {
    method: "POST",
    body: JSON.stringify({ feedback }),
  });

// POST /arena — Arena / Battle Mode (idée A) : envoie la même requête à
// deux modèles en parallèle.
export const postArena = (prompt, modelA, modelB) =>
  request("/arena", {
    method: "POST",
    body: JSON.stringify({ prompt, model_a: modelA || undefined, model_b: modelB || undefined }),
  });

// POST /arena/vote — enregistre le vote humain d'un combat Arena.
export const postArenaVote = (prompt, modelA, modelB, winner, taskType) =>
  request("/arena/vote", {
    method: "POST",
    body: JSON.stringify({ prompt, model_a: modelA, model_b: modelB, winner, task_type: taskType || undefined }),
  });