import React, { useEffect, useRef, useState } from "react";
import { getDecisions, postReplayDecision, postFeedback } from "../api.js";
import AgentFlowGraph from "../components/AgentFlowGraph.jsx";
import MetricsCharts from "../components/MetricsCharts.jsx";
import ScrollNudge from "../components/ScrollNudge.jsx";

function fmtTime(iso) {
  if (!iso) return "—";
  const d = new Date(iso);
  return d.toLocaleString("fr-FR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

export default function Logs({ focusDecisionId, onFocusHandled }) {
  const [decisions, setDecisions] = useState([]);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);
  const tableRef = useRef(null);

  // --- Mode replay (idée #7) : rejoue une décision passée avec la
  // politique ACTUELLE. Vraie ré-exécution (coûte un vrai appel vLLM),
  // contrairement au simulateur "what-if" de la page Politiques.
  const [replayLoading, setReplayLoading] = useState(false);
  const [replayResult, setReplayResult] = useState(null);
  const [replayError, setReplayError] = useState(null);

  // --- Feedback humain explicite (👍/👎) : le signal de qualité le plus
  // fiable, injecté dans le score historique H (voir POST
  // /decisions/{id}/feedback côté backend). Purement optimiste dans l'UI
  // (pas de rechargement de toute la liste) pour rester réactif.
  const [feedbackLoading, setFeedbackLoading] = useState(false);
  const [feedbackError, setFeedbackError] = useState(null);

  function openDecision(d) {
    setSelected(d);
    setReplayResult(null);
    setReplayError(null);
    setFeedbackError(null);
  }

  async function handleFeedback(vote) {
    if (!selected || feedbackLoading) return;
    setFeedbackLoading(true);
    setFeedbackError(null);
    try {
      const res = await postFeedback(selected.id, vote);
      setSelected((prev) => (prev ? { ...prev, user_feedback: res.user_feedback } : prev));
      setDecisions((prev) =>
        prev.map((d) => (d.id === selected.id ? { ...d, user_feedback: res.user_feedback } : d))
      );
    } catch (err) {
      setFeedbackError(err.message);
    } finally {
      setFeedbackLoading(false);
    }
  }

  async function handleReplay() {
    if (!selected) return;
    setReplayLoading(true);
    setReplayError(null);
    setReplayResult(null);
    try {
      const res = await postReplayDecision(selected.id);
      setReplayResult(res);
    } catch (err) {
      setReplayError(err.message);
    } finally {
      setReplayLoading(false);
    }
  }

  async function refresh() {
    try {
      const d = await getDecisions(100);
      setDecisions(d.decisions || []);
      setError(null);
    } catch (err) {
      setError(err.message);
    }
  }

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 10000);
    return () => clearInterval(t);
  }, []);

  // Deep-link depuis une puce source du Chatbot MLOps (ChatPanel) : ouvre
  // directement la modale de trace de la décision citée dans la réponse,
  // pour que l'admin puisse vérifier l'affirmation du chatbot d'un clic.
  useEffect(() => {
    if (focusDecisionId == null || decisions.length === 0) return;
    const match = decisions.find((d) => d.id === focusDecisionId);
    if (match) openDecision(match);
    onFocusHandled?.();
  }, [focusDecisionId, decisions, onFocusHandled]);

  return (
    <div>
      

      {error && <div className="error-banner">Erreur de chargement : {error}</div>}

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <div>
            <p className="card-title">Pipeline agentique (LangGraph)</p>
            <p className="card-subtitle">
              {decisions[0]
                ? `Annoté avec la dernière décision — #${decisions[0].id} · ${decisions[0].chosen_model}`
                : "Vue d'ensemble des 6 agents (aucune décision encore enregistrée)"}
            </p>
          </div>
        </div>
        <AgentFlowGraph decision={decisions[0]} />
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <p className="card-title">Historique des décisions</p>
            <p className="card-subtitle">{decisions.length} entrée(s) — les plus récentes en premier</p>
          </div>
        </div>
        <div className="scroll-region">
        <div className="scroll-region-viewport" ref={tableRef}>
        <table>
          <thead>
            <tr>
              <th>ID</th>
              <th>Horodatage</th>
              <th>Type de tâche</th>
              <th>Objectif métier</th>
              <th>Modèle choisi</th>
              <th>Source</th>
              <th>Score</th>
              <th>Latence</th>
              <th>Coût</th>
              <th title="Feedback humain">👍/👎</th>
              <th></th>
            </tr>
          </thead>
          <tbody>
            {decisions.map((d) => (
              <tr key={d.id}>
                <td className="mono text-dim">#{d.id}</td>
                <td className="mono">{fmtTime(d.timestamp)}</td>
                <td>{d.task_type}</td>
                <td>{d.business_goal}</td>
                <td style={{ fontWeight: 600 }}>{d.chosen_model}</td>
                <td>
                  <span
                    className={`badge ${
                      d.decision_source === "llm"
                        ? "badge-online"
                        : d.decision_source === "exploration"
                        ? "badge-warning"
                        : "badge-suboptimal"
                    }`}
                  >
                    {d.decision_source === "llm"
                      ? "🧠 LLM"
                      : d.decision_source === "exploration"
                      ? "🎲 exploration"
                      : "⚙️ formule"}
                  </span>
                </td>
                <td className="mono">{d.score?.toFixed(3)}</td>
                <td className="mono">{d.latency_ms?.toFixed(0)} ms</td>
                <td className="mono">${d.cost?.toFixed(4)}</td>
                <td style={{ textAlign: "center", fontSize: 14 }}>
                  {d.user_feedback === "up" && "👍"}
                  {d.user_feedback === "down" && "👎"}
                  {!d.user_feedback && <span className="text-dim" style={{ fontSize: 11 }}>—</span>}
                </td>
                <td>
                  <button className="btn btn-ghost" style={{ padding: "5px 10px", fontSize: 12 }} onClick={() => openDecision(d)}>
                    Détails
                  </button>
                </td>
              </tr>
            ))}
            {decisions.length === 0 && !error && (
              <tr>
                <td colSpan={11} className="empty-state">Aucune décision enregistrée pour le moment.</td>
              </tr>
            )}
          </tbody>
        </table>
        </div>
        <ScrollNudge targetRef={tableRef} orientation="vertical" deps={[decisions.length]} />
        </div>
      </div>

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <p className="card-title" style={{ fontSize: 16 }}>Trace de la requête #{selected.id}</p>
                <p className="card-subtitle">{fmtTime(selected.timestamp)}</p>
              </div>
              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <div className="feedback-buttons" title="Feedback humain sur cette réponse — le signal le plus fiable pour le routage adaptatif">
                  <button
                    className={`feedback-btn ${selected.user_feedback === "up" ? "feedback-btn-active-up" : ""}`}
                    onClick={() => handleFeedback("up")}
                    disabled={feedbackLoading}
                    aria-label="Bonne réponse"
                  >
                    👍
                  </button>
                  <button
                    className={`feedback-btn ${selected.user_feedback === "down" ? "feedback-btn-active-down" : ""}`}
                    onClick={() => handleFeedback("down")}
                    disabled={feedbackLoading}
                    aria-label="Mauvaise réponse"
                  >
                    👎
                  </button>
                </div>
                <button className="btn btn-cyan" style={{ padding: "6px 12px", fontSize: 12.5 }} onClick={handleReplay} disabled={replayLoading}>
                  {replayLoading ? "Rejeu en cours…" : "🔁 Rejouer avec la politique actuelle"}
                </button>
                <button className="modal-close" onClick={() => setSelected(null)}>✕</button>
              </div>
            </div>

            {feedbackError && (
              <div className="error-banner" style={{ marginTop: 12 }}>{feedbackError}</div>
            )}

            <AgentFlowGraph decision={selected} height={170} />

            {selected.score_breakdown && selected.score_breakdown.length > 0 && (
              <MetricsCharts lastResult={{ scores: selected.score_breakdown }} />
            )}

            {replayError && (
              <div className="error-banner" style={{ marginTop: 12 }}>
                {replayError}
                {replayError.includes("404") && (
                  <> — le texte de la requête n'a pas été retrouvé dans la mémoire sémantique (trop ancien, ou store vidé).</>
                )}
              </div>
            )}

            {replayResult && (
              <div style={{ marginTop: 14, padding: 14, background: "var(--bg)", borderRadius: 8, fontSize: 13 }}>
                <p style={{ margin: "0 0 8px", fontWeight: 600 }}>
                  Résultat du replay {replayResult.model_changed ? "— le modèle choisi a changé" : "— même modèle qu'à l'origine"}
                </p>
                <table style={{ fontSize: 12.5 }}>
                  <thead>
                    <tr>
                      <th></th>
                      <th>À l'origine</th>
                      <th>Rejoué maintenant</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr>
                      <td className="text-dim">Modèle choisi</td>
                      <td>{replayResult.original.chosen_model}</td>
                      <td style={{ fontWeight: replayResult.model_changed ? 700 : 400, color: replayResult.model_changed ? "var(--cyan)" : "inherit" }}>
                        {replayResult.replay.chosen_model}
                      </td>
                    </tr>
                    <tr>
                      <td className="text-dim">Coût</td>
                      <td className="mono">${replayResult.original.cost?.toFixed(4)}</td>
                      <td className="mono">${replayResult.replay.cost?.toFixed(4)}</td>
                    </tr>
                    <tr>
                      <td className="text-dim">Latence</td>
                      <td className="mono">{replayResult.original.latency_ms?.toFixed(0)} ms</td>
                      <td className="mono">{replayResult.replay.latency_ms?.toFixed(0)} ms</td>
                    </tr>
                    <tr>
                      <td className="text-dim">Verdict</td>
                      <td>{replayResult.original.verdict || "—"}</td>
                      <td>{replayResult.replay.verdict || "—"}</td>
                    </tr>
                  </tbody>
                </table>
                {replayResult.replay.response && replayResult.replay.response.startsWith("data:image") ? (
                  <img
                    src={replayResult.replay.response}
                    alt="Image générée"
                    style={{
                      display: "block",
                      maxWidth: "100%",
                      maxHeight: 280,
                      borderRadius: 10,
                      margin: "10px 0 0",
                      border: "1px solid var(--border-subtle, rgba(255,255,255,0.12))",
                    }}
                  />
                ) : (
                  <p style={{ margin: "10px 0 0", fontSize: 12.5, fontStyle: "italic" }}>{replayResult.replay.response}</p>
                )}
              </div>
            )}

            <div>
              <div className="trace-step">
                <div className="trace-dot-col"><div className="trace-dot" /><div className="trace-line" /></div>
                <div className="trace-body">
                  <div className="trace-title">1. Request Analyzer</div>
                  <div className="trace-content">task_type: {selected.task_type}</div>
                </div>
              </div>
              <div className="trace-step">
                <div className="trace-dot-col"><div className="trace-dot" /><div className="trace-line" /></div>
                <div className="trace-body">
                  <div className="trace-title">2. Planning</div>
                  <div className="trace-content">objectif métier: {selected.business_goal}</div>
                </div>
              </div>
              <div className="trace-step">
                <div className="trace-dot-col"><div className="trace-dot" /><div className="trace-line" /></div>
                <div className="trace-body">
                  <div className="trace-title">
                    3. Decision / Router{" "}
                    <span
                      className={`badge ${
                        selected.decision_source === "llm"
                          ? "badge-online"
                          : selected.decision_source === "exploration"
                          ? "badge-warning"
                          : "badge-suboptimal"
                      }`}
                    >
                      {selected.decision_source === "llm"
                        ? "🧠 LLM"
                        : selected.decision_source === "exploration"
                        ? "🎲 exploration"
                        : "⚙️ formule (repli)"}
                    </span>
                  </div>
                  <div className="trace-content">
                    modèle choisi: {selected.chosen_model} — score: {selected.score?.toFixed(4)}
                    {selected.reasoning && (
                      <div style={{ marginTop: 6, fontStyle: "italic" }}>« {selected.reasoning} »</div>
                    )}
                  </div>
                </div>
              </div>
              <div className="trace-step">
                <div className="trace-dot-col"><div className="trace-dot" /><div className="trace-line" /></div>
                <div className="trace-body">
                  <div className="trace-title">4. Execution (vLLM)</div>
                  <div className="trace-content">
                    latence: {selected.latency_ms?.toFixed(0)} ms — coût: ${selected.cost?.toFixed(4)}
                  </div>
                </div>
              </div>
              <div className="trace-step">
                <div className="trace-dot-col"><div className="trace-dot" /></div>
                <div className="trace-body">
                  <div className="trace-title">
                    5. Evaluation / Learning{" "}
                    {selected.quality_source && (
                      <span className={`badge ${selected.quality_source === "llm_judge" ? "badge-online" : "badge-suboptimal"}`}>
                        {selected.quality_source === "llm_judge" ? "🧑‍⚖️ LLM Judge" : "📏 Proxy longueur"}
                      </span>
                    )}
                  </div>
                  <div className="trace-content">
                    quality_estimate: {selected.quality_estimate?.toFixed(3)} — verdict:{" "}
                    <span className={`badge ${selected.verdict === "optimal" ? "badge-optimal" : "badge-suboptimal"}`}>
                      {selected.verdict === "optimal" ? "✅ optimal" : "⚠️ sous-optimal"}
                    </span>
                    {selected.global_utility_score !== null && selected.global_utility_score !== undefined && (
                      <span className="text-dim"> · Global Utility Score : {selected.global_utility_score}</span>
                    )}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}