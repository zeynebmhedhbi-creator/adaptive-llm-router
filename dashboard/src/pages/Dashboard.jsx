import React, { useEffect, useMemo, useRef, useState } from "react";
import { getDecisions, getModels, postParseObjective, postRoute } from "../api.js";
import MetricsCharts from "../components/MetricsCharts.jsx";
import AgentFlowGraph from "../components/AgentFlowGraph.jsx";
import ScrollNudge from "../components/ScrollNudge.jsx";
import SavingsWidget from "../components/SavingsWidget.jsx";

// Palette partagée avec MetricsCharts.jsx (même ordre d'apparition ->
// même couleur pour un modèle donné, cohérence visuelle entre les Model
// Cards et le RadarChart).
export const MODEL_COLORS = ["#2DE2FF", "#A742FF", "#4C6EF5", "#F76707", "#12B886"];

function colorFor(name, list) {
  const idx = list.indexOf(name);
  return MODEL_COLORS[idx % MODEL_COLORS.length];
}

const KPI_ICONS = {
  cost: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v10M9.5 9.5a2.5 2.5 0 0 1 2.5-1h.3a2.2 2.2 0 0 1 0 4.4h-.6a2.2 2.2 0 0 0 0 4.4h.3a2.5 2.5 0 0 0 2.5-1" />
    </svg>
  ),
  latency: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="9" />
      <path d="M12 7v5l3.5 2" />
    </svg>
  ),
  quality: (
    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M12 3l2.6 5.9 6.4.6-4.8 4.3 1.4 6.2L12 16.9 6.4 20l1.4-6.2-4.8-4.3 6.4-.6L12 3z" />
    </svg>
  ),
};

function KpiGlassCard({ icon, label, value, sublabel, accent }) {
  return (
    <div className="kpi-glass-card glow-border" style={{ "--accent": accent }}>
      <div className="kpi-glass-top">
        <span className="kpi-glass-icon">{icon}</span>
        <span className="kpi-glass-label">{label}</span>
      </div>
      <div className="kpi-glass-value">{value}</div>
      <div className="kpi-glass-sub text-dim">{sublabel}</div>
    </div>
  );
}

function ModelGauge({ pct, color }) {
  return (
    <div className="gauge" style={{ "--pct": pct, "--gauge-color": color }}>
      <div className="gauge-inner">{Math.round(pct)}%</div>
    </div>
  );
}

function ModelCard({ m, color }) {
  const gpuPct = Math.round((m.gpu_load || 0) * 100);
  const historyPct = Math.round((m.history || 0) * 100);
  const isOnline = m.status === "online";

  return (
    <div className="dash-model-card">
      <div className="dash-model-card-header">
        <span className="dash-model-card-dot" style={{ background: color, boxShadow: `0 0 8px ${color}` }} />
        <span className="dash-model-card-name">{m.name}</span>
        <span className={`badge ${isOnline ? "badge-online" : "badge-offline"}`}>
          {isOnline ? "● online" : "● offline"}
        </span>
      </div>

      <div className="dash-model-card-body">
        <ModelGauge pct={gpuPct} color={color} />
        <div className="dash-model-card-stats">
          <div className="dash-model-card-stat-row">
            <span className="text-dim">Charge GPU</span>
            <span className="mono">{gpuPct}%</span>
          </div>
          <div className="dash-model-card-stat-row">
            <span className="text-dim">Historique</span>
            <span className="mono">{historyPct}%</span>
          </div>
          <div className="dash-model-card-stat-row">
            <span className="text-dim">Requêtes</span>
            <span className="mono">{m.requests_total ?? 0}</span>
          </div>
        </div>
      </div>

      <div className="dash-model-card-footer">
        <div className="dash-model-card-mini">
          <span className="dash-model-card-mini-label">Q</span>
          <span className="mono">{m.quality?.toFixed(2) ?? "—"}</span>
        </div>
        <div className="dash-model-card-mini">
          <span className="dash-model-card-mini-label">L</span>
          <span className="mono">{m.latency?.toFixed(2) ?? "—"}</span>
        </div>
        <div className="dash-model-card-mini">
          <span className="dash-model-card-mini-label">C</span>
          <span className="mono">{m.cost?.toFixed(2) ?? "—"}</span>
        </div>
      </div>
    </div>
  );
}

const GOAL_LABELS = {
  balanced: "Équilibré",
  cost: "Coût",
  quality: "Qualité",
  latency: "Vitesse",
};

export default function Dashboard({ businessGoal, setBusinessGoal, customWeights, contentTypeHint, setContentTypeHint, contentTypeLocked, setPage }) {
  const [decisions, setDecisions] = useState([]);
  const [models, setModels] = useState([]);
  const [loadError, setLoadError] = useState(null);

  const carouselRef = useRef(null);

  const [prompt, setPrompt] = useState("Explique ce code Python");
  const [result, setResult] = useState(null);
  const [routing, setRouting] = useState(false);
  const [routeError, setRouteError] = useState(null);

  async function refresh() {
    try {
      const [d, m] = await Promise.all([getDecisions(20), getModels()]);
      setDecisions(d.decisions || []);
      setModels(m.models || []);
      setLoadError(null);
    } catch (err) {
      setLoadError(err.message);
    }
  }

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 8000);
    return () => clearInterval(t);
  }, []);

  async function handleRoute() {
    setRouting(true);
    setRouteError(null);
    try {
      // Redétecte le content_type à partir du SENS du prompt actuellement
      // tapé (Objective Parser Agent, POST /parse-objective) — même
      // principe que la page Policies (qui reparse à chaque clic sur
      // "Simuler la nouvelle politique"). Sans ça, un contenu détecté lors
      // d'un test précédent restait figé et pouvait fausser le routage
      // d'un prompt totalement différent (ex: "code" resté actif sur une
      // demande de réponse client).
      // EXCEPTION : si l'utilisateur a explicitement forcé un content_type
      // via le sélecteur manuel de la Topbar (contentTypeLocked), on
      // respecte ce choix et on ne le redétecte jamais automatiquement —
      // sinon un réglage manuel explicite serait écrasé dès le test
      // suivant, ce qui n'a pas de sens du point de vue utilisateur.
      let effectiveContentType = contentTypeHint;
      if (!contentTypeLocked) {
        try {
          const parsed = await postParseObjective(prompt);
          effectiveContentType = parsed.content_type || null;
          setContentTypeHint?.(effectiveContentType);
        } catch {
          // Si l'Objective Parser échoue (réseau, LLM down...), on garde le
          // contenu déjà actif plutôt que de bloquer le test.
        }
      }

      const res = await postRoute(prompt, businessGoal, customWeights, effectiveContentType);
      setResult(res);
      refresh();
    } catch (err) {
      setRouteError(err.message);
    } finally {
      setRouting(false);
    }
  }

  function handleKeyDown(e) {
    // Ctrl/Cmd + Enter : envoyer, comme un vrai terminal de commande.
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !routing) {
      handleRoute();
    }
  }

  const kpis = useMemo(() => {
    if (!decisions.length) return { avgCost: null, avgLatency: null, avgQuality: null };
    const n = decisions.length;
    const avgCost = decisions.reduce((a, d) => a + (d.cost || 0), 0) / n;
    const avgLatency = decisions.reduce((a, d) => a + (d.latency_ms || 0), 0) / n;
    const avgQuality = decisions.reduce((a, d) => a + (d.quality_estimate || 0), 0) / n;
    return { avgCost, avgLatency, avgQuality };
  }, [decisions]);

  const modelNames = models.map((m) => m.name);

  return (
    <div>
      {loadError && (
        <div className="error-banner">
          Impossible de charger /decisions ou /models ({loadError}). Vérifie que le backend
          FastAPI tourne bien sur {import.meta.env.VITE_API_BASE || "http://localhost:8000"}.
        </div>
      )}

      {/* ---------- KPI (Dark Glassmorphism) ---------- */}
      <div className="grid grid-4" style={{ marginBottom: 18 }}>
        <KpiGlassCard
          icon={KPI_ICONS.cost}
          label="Coût moyen / requête"
          value={kpis.avgCost !== null ? `$${kpis.avgCost.toFixed(4)}` : "—"}
          sublabel={`Moyenne sur les ${decisions.length} dernières décisions`}
          accent="var(--cyan)"
        />
        <KpiGlassCard
          icon={KPI_ICONS.latency}
          label="Latence moyenne"
          value={kpis.avgLatency !== null ? `${kpis.avgLatency.toFixed(0)} ms` : "—"}
          sublabel="Mesurée à l'exécution vLLM (agent Monitoring)"
          accent="var(--violet)"
        />
        <KpiGlassCard
          icon={KPI_ICONS.quality}
          label="Qualité estimée moyenne"
          value={kpis.avgQuality !== null ? `${(kpis.avgQuality * 100).toFixed(1)}%` : "—"}
          sublabel="Proxy utilisé pour H (historique) dans le score"
          accent="var(--success)"
        />
        <SavingsWidget />
      </div>

      {/* ---------- Terminal IA : tester une requête (action principale,
          au-dessus de la ligne de flottaison, juste après les KPIs) ---------- */}
      <p className="section-title" style={{ marginTop: 0 }}>Tester une requête (cycle complet)</p>
      <div className="terminal-panel glow-border">
        <div className="terminal-header">
          <span className="terminal-dot terminal-dot-red" />
          <span className="terminal-dot terminal-dot-amber" />
          <span className="terminal-dot terminal-dot-green" />
          <span className="terminal-title">router@adaptive-llm</span>
          {setBusinessGoal ? (
            <div style={{ display: "flex", gap: 6, marginLeft: 10 }}>
              {["balanced", "cost", "quality", "latency"].map((goal) => (
                <button
                  key={goal}
                  type="button"
                  onClick={() => setBusinessGoal(goal)}
                  className={`badge ${businessGoal === goal ? "badge-optimal" : ""}`}
                  style={{
                    cursor: "pointer",
                    border: businessGoal === goal ? "1px solid var(--success)" : "1px solid var(--border)",
                    background: businessGoal === goal ? undefined : "transparent",
                    color: businessGoal === goal ? undefined : "var(--text-dim, #888)",
                  }}
                  title={`Router ce test avec l'objectif "${GOAL_LABELS[goal]}"`}
                >
                  {GOAL_LABELS[goal]}
                </button>
              ))}
            </div>
          ) : (
            <span className="terminal-title">— objectif: {businessGoal}</span>
          )}
          {contentTypeHint && (
            <span className="badge badge-online" style={{ marginLeft: customWeights ? 8 : "auto" }}>
              🧩 contenu: {contentTypeHint}
            </span>
          )}
          {customWeights && (
            <span className="badge badge-warning" style={{ marginLeft: "auto" }}>
              ⚡ poids personnalisés (Omnibar)
            </span>
          )}
        </div>

        <div className="terminal-body">
          <span className="terminal-prompt-glyph">❯</span>
          <textarea
            className="terminal-input"
            rows={3}
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            onKeyDown={handleKeyDown}
            spellCheck={false}
          />
        </div>

        <div className="terminal-footer">
          <span className="text-dim" style={{ fontSize: 11.5 }}>
            Ctrl/Cmd + Entrée pour envoyer
          </span>
          <button className="btn btn-glow" onClick={handleRoute} disabled={routing}>
            {routing ? (
              <>
                <span className="btn-glow-spinner" /> Analyse en cours…
              </>
            ) : (
              <>Router la requête →</>
            )}
          </button>
        </div>

        {routeError && <div className="error-banner" style={{ marginTop: 12 }}>{routeError}</div>}

        {result && (
          <div className="result-neon">
            <p style={{ margin: "0 0 8px" }}>
              <span className="result-neon-label">Modèle choisi</span>{" "}
              <span className="result-neon-model">{result.chosen_model}</span>{" "}
              <span className="text-dim">({result.task_type})</span>{" "}
              <span
                className={`badge ${
                  result.decision_source === "llm"
                    ? "badge-online"
                    : result.decision_source === "exploration"
                    ? "badge-warning"
                    : "badge-suboptimal"
                }`}
              >
                {result.decision_source === "llm"
                  ? "🧠 raisonnement LLM"
                  : result.decision_source === "exploration"
                  ? "🎲 exploration"
                  : "⚙️ repli formule"}
              </span>{" "}
              {result.verdict && (
                <span className={`badge ${result.verdict === "optimal" ? "badge-online" : "badge-suboptimal"}`}>
                  {result.verdict === "optimal" ? "✅ optimal" : "⚠️ sous-optimal"}
                </span>
              )}
            </p>
            {result.reasoning && (
              <p style={{ margin: "0 0 8px", fontSize: 13, fontStyle: "italic" }}>« {result.reasoning} »</p>
            )}
            {result.response && result.response.startsWith("data:image") ? (
              <img
                src={result.response}
                alt="Image générée"
                style={{
                  display: "block",
                  maxWidth: "100%",
                  maxHeight: 360,
                  borderRadius: 10,
                  margin: "0 0 8px",
                  border: "1px solid var(--border-subtle, rgba(255,255,255,0.12))",
                }}
              />
            ) : (
              <p style={{ margin: "0 0 8px", fontSize: 13 }}>{result.response}</p>
            )}
            <p className="text-dim" style={{ margin: 0, fontSize: 12.5 }}>
              Latence : {result.latency_ms.toFixed(0)} ms — Coût estimé : ${result.estimated_cost}
              {result.global_utility_score !== null && result.global_utility_score !== undefined && (
                <> — Global Utility Score : {result.global_utility_score}</>
              )}
            </p>
          </div>
        )}

        {result && (
          <div style={{ marginTop: 18 }}>
            <p className="section-title" style={{ marginTop: 0 }}>
              Traçabilité de cette requête à travers les 6 agents
            </p>
            <AgentFlowGraph decision={result} />
          </div>
        )}
      </div>

      <MetricsCharts lastResult={result} />

      {/* ---------- Model Cards (carrousel horizontal) + Flux en direct ---------- */}
      <div className="grid grid-2" style={{ marginTop: 18 }}>
        <div className="dash-carousel-col">
          <div className="card-header" style={{ marginBottom: 12 }}>
            <div>
              <p className="card-title">Modèles actifs — Command Center</p>
              <p className="card-subtitle">
                Charge GPU live, historique EMA et profil (Q / L / C) — fais glisser horizontalement
              </p>
            </div>
          </div>
          {models.length === 0 && <div className="card empty-state">Aucun modèle chargé.</div>}
          <div className="dash-carousel-region">
            <div className="dash-carousel" ref={carouselRef}>
              {models.map((m) => (
                <ModelCard key={m.name} m={m} color={colorFor(m.name, modelNames)} />
              ))}
            </div>
            <ScrollNudge targetRef={carouselRef} orientation="horizontal" deps={[models.length]} />
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <div>
              <p className="card-title">Activité récente</p>
              <p className="card-subtitle">3 dernières décisions (table PostgreSQL)</p>
            </div>
          </div>
          {decisions.length === 0 && (
            <div className="empty-state">
              Aucune décision enregistrée. Envoie une requête ci-dessus pour démarrer.
            </div>
          )}
          {decisions.slice(0, 3).map((d) => (
            <div className="feed-item" key={d.id}>
              <span
                className="verdict-dot"
                style={{ background: d.verdict === "optimal" ? "var(--success)" : "var(--warn)" }}
              />
              <span className="feed-model">{d.chosen_model}</span>
              <span className="text-dim">· {d.task_type}</span>
              <span className="feed-meta">{d.latency_ms.toFixed(0)} ms</span>
            </div>
          ))}
          {decisions.length > 0 && (
            <button
              className="btn btn-ghost"
              style={{ width: "100%", marginTop: 12 }}
              onClick={() => setPage && setPage("logs")}
            >
              Voir tous les logs →
            </button>
          )}
        </div>
      </div>
    </div>
  );
}