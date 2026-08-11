import React, { useState, useRef, useEffect } from "react";
import { postArena, postArenaVote } from "../api.js";
import ScrollNudge from "../components/ScrollNudge.jsx";

const HISTORY_KEY = "arena_battle_history_v1";
const HISTORY_MAX = 20;

function loadHistory() {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function saveHistory(entries) {
  try {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(entries.slice(0, HISTORY_MAX)));
  } catch {
    // stockage indisponible (navigation privée, quota) : on ignore, l'appli
    // reste fonctionnelle, seul l'historique local n'est pas persistant.
  }
}

function truncate(text, max = 90) {
  if (!text) return "";
  return text.length > max ? text.slice(0, max).trim() + "…" : text;
}

export default function Arena() {
  const [prompt, setPrompt] = useState("");
  const [submittedPrompt, setSubmittedPrompt] = useState("");
  const [loading, setLoading] = useState(false);
  const [battle, setBattle] = useState(null);
  const [voted, setVoted] = useState(false);
  const [voteChoice, setVoteChoice] = useState(null);
  const [voteResult, setVoteResult] = useState(null);
  const [voting, setVoting] = useState(false);
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const inputRef = useRef(null);
  const responseARef = useRef(null);
  const responseBRef = useRef(null);
  const historyRef = useRef(null);

  useEffect(() => {
    inputRef.current?.focus();
    setHistory(loadHistory());
  }, []);

  async function handleFight(e) {
    e.preventDefault();
    if (!prompt.trim() || loading) return;

    setLoading(true);
    setError(null);
    setBattle(null);
    setVoted(false);
    setVoteChoice(null);
    setVoteResult(null);
    setSubmittedPrompt(prompt);

    try {
      const res = await postArena(prompt);
      setBattle(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function handleVote(winner) {
    if (voted || voting || !battle) return;
    setVoteChoice(winner);
    setVoting(true);

    try {
      // Ton backend attend exactement ces paramètres d'après ton api.js
      const res = await postArenaVote(
        submittedPrompt,
        battle.model_a?.name,
        battle.model_b?.name,
        winner,
        battle.task_type
      );
      setVoteResult(res);
      setVoted(true);

      // Historique local : conservé même à l'état vide, pour que la page
      // ne redevienne jamais un simple formulaire sans rien en dessous.
      const entry = {
        id: `${Date.now()}`,
        timestamp: new Date().toISOString(),
        prompt: submittedPrompt,
        winner,
        model_a: res?.model_a?.name ?? battle.model_a?.name,
        model_b: res?.model_b?.name ?? battle.model_b?.name,
        score_a: res?.model_a ? { before: res.model_a.score_before, after: res.model_a.score_after } : null,
        score_b: res?.model_b ? { before: res.model_b.score_before, after: res.model_b.score_after } : null,
      };
      setHistory((prev) => {
        const next = [entry, ...prev].slice(0, HISTORY_MAX);
        saveHistory(next);
        return next;
      });
    } catch (err) {
      setError("Erreur lors de l'enregistrement du vote : " + err.message);
      setVoteChoice(null);
    } finally {
      setVoting(false);
    }
  }

  function handleKeyDown(e) {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !loading) {
      handleFight(e);
    }
  }

  function clearHistory() {
    setHistory([]);
    saveHistory([]);
  }

  // Petite carte de récap du score H avant -> après, affichée une fois le
  // vote enregistré. Rend visible et concret l'argument de la bannière
  // ("ton vote impacte directement le score historique").
  function ScoreDelta({ label, name, data, highlight }) {
    if (!data) return null;
    const before = data.score_before;
    const after = data.score_after;
    const delta = Math.round((after - before) * 1000) / 1000;
    const sign = delta > 0 ? "+" : "";
    const deltaColor = delta > 0 ? "var(--success)" : delta < 0 ? "var(--danger, #ff5c7a)" : "var(--text-dim)";
    return (
      <div
        style={{
          flex: "1 1 200px",
          padding: "10px 14px",
          borderRadius: 10,
          border: `1px solid ${highlight ? "var(--success)" : "var(--border)"}`,
          background: "var(--card-2)",
          textAlign: "left",
        }}
      >
        <div className="text-dim" style={{ fontSize: 11, marginBottom: 4 }}>
          {label} — {name}
        </div>
        <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
          <span style={{ fontSize: 15, fontWeight: 700 }}>
            {before?.toFixed(3)} → {after?.toFixed(3)}
          </span>
          <span style={{ fontSize: 12.5, fontWeight: 700, color: deltaColor }}>
            ({sign}{delta.toFixed(3)})
          </span>
        </div>
      </div>
    );
  }

  // Squelette de carte affiché pendant la génération, à l'endroit exact où
  // les réponses des deux modèles vont apparaître : rend visible le fait
  // que les deux appels tournent en parallèle, au lieu d'un simple bouton
  // "en cours" sans rien en dessous.
  function SkeletonCard() {
    return (
      <div className="card">
        <div className="card-header" style={{ borderBottom: "1px solid var(--border)", paddingBottom: 14, marginBottom: 14 }}>
          <div className="skeleton-line" style={{ width: 90, height: 14 }} />
        </div>
        <div className="skeleton-line" style={{ width: "95%", marginBottom: 10 }} />
        <div className="skeleton-line" style={{ width: "88%", marginBottom: 10 }} />
        <div className="skeleton-line" style={{ width: "92%", marginBottom: 10 }} />
        <div className="skeleton-line" style={{ width: "60%" }} />
      </div>
    );
  }

  // Panneau d'historique local : affiché sous le terminal en permanence
  // (y compris à l'état vide, avant tout combat) pour que la page ne
  // ressemble jamais à un simple formulaire inachevé.
  function HistoryPanel() {
    return (
      <div className="card" style={{ marginTop: 24 }}>
        <div className="card-header" style={{ borderBottom: "1px solid var(--border)", paddingBottom: 14, marginBottom: 14 }}>
          <div>
            <p className="card-title" style={{ fontSize: 15 }}>Historique des combats</p>
            <p className="card-subtitle">Conservé localement dans ce navigateur</p>
          </div>
          {history.length > 0 && (
            <button className="btn btn-ghost" style={{ fontSize: 11.5, padding: "6px 10px" }} onClick={clearHistory}>
              Effacer
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <div className="empty-state">
            Aucun combat pour l'instant. Lance ta première requête ci-dessus : le résultat de chaque vote
            apparaîtra ici, avec le vainqueur et l'évolution du score historique (H).
          </div>
        ) : (
          <div className="scroll-region">
            <div className="scroll-region-viewport" ref={historyRef} style={{ maxHeight: 480, display: "flex", flexDirection: "column" }}>
              {history.map((h) => {
                const winnerLabel =
                  h.winner === "tie" ? "Égalité" : h.winner === "model_a" ? h.model_a : h.model_b;
                return (
                  <div
                    key={h.id}
                    style={{
                      padding: "12px 0",
                      borderBottom: "1px solid var(--border)",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 4 }}>
                      <span
                        className={`badge ${h.winner === "tie" ? "badge-warn" : "badge-online"}`}
                        style={{ fontSize: 11 }}
                      >
                        {h.winner === "tie" ? "🤝 Égalité" : `🏆 ${winnerLabel}`}
                      </span>
                      <span className="text-dim" style={{ fontSize: 11 }}>
                        {new Date(h.timestamp).toLocaleString()}
                      </span>
                    </div>
                    <p style={{ margin: "4px 0 6px", fontSize: 12.5, fontStyle: "italic", color: "var(--text)" }}>
                      &laquo; {truncate(h.prompt)} &raquo;
                    </p>
                    <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 11.5 }} className="text-dim">
                      {h.score_a && (
                        <span>
                          {h.model_a} : {h.score_a.before?.toFixed(3)} → {h.score_a.after?.toFixed(3)}
                        </span>
                      )}
                      {h.score_b && (
                        <span>
                          {h.model_b} : {h.score_b.before?.toFixed(3)} → {h.score_b.after?.toFixed(3)}
                        </span>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
            <ScrollNudge targetRef={historyRef} orientation="vertical" deps={[history.length]} />
          </div>
        )}
      </div>
    );
  }

  return (
    <div>
      <div className="terminal-panel glow-border" style={{ marginBottom: 24 }}>
        <div className="terminal-header">
          <span className="terminal-dot terminal-dot-red" />
          <span className="terminal-dot terminal-dot-amber" />
          <span className="terminal-dot terminal-dot-green" />
          <span className="terminal-title">router@arena — mode aveugle</span>
        </div>

        <div className="terminal-body">
          <span className="terminal-prompt-glyph">❯</span>
          <textarea
            ref={inputRef}
            className="terminal-input"
            rows={3}
            placeholder="Pose une question complexe, du code à corriger, un texte à résumer..."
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
          <button className="btn btn-glow" onClick={handleFight} disabled={loading || !prompt.trim()}>
            {loading ? (
              <><span className="btn-glow-spinner" /> Génération en cours…</>
            ) : (
              <>⚔️ Lancer le combat</>
            )}
          </button>
        </div>
      </div>

      {error && <div className="error-banner">{error}</div>}

      {/* Rappel du prompt envoyé, visible au-dessus des réponses : utile dès
          que le combat est long ou que l'utilisateur a fait défiler. */}
      {(loading || battle) && submittedPrompt && (
        <div className="text-dim" style={{ fontSize: 12.5, marginBottom: 12 }}>
          Prompt envoyé : <span style={{ color: "var(--text)" }}>&laquo; {submittedPrompt} &raquo;</span>
        </div>
      )}

      {loading && (
        <div className="arena-battleground">
          <div className="grid grid-2 arena-grid" style={{ gap: 24 }}>
            <SkeletonCard />
            <SkeletonCard />
          </div>
        </div>
      )}

      {battle && !loading && (
        <div className="arena-battleground" style={{ animation: "semanticTraceIn 0.3s ease" }}>
          <div className="grid grid-2 arena-grid" style={{ gap: 24 }}>
            
            {/* MODÈLE A */}
            <div className={`card ${voted && voteChoice === "model_a" ? "glow-border" : ""}`} style={{ borderColor: voted && voteChoice === "model_a" ? "var(--success)" : "var(--border)" }}>
              <div className="card-header" style={{ borderBottom: "1px solid var(--border)", paddingBottom: 14, marginBottom: 14 }}>
                <p className="card-title" style={{ fontSize: 16 }}>Modèle A</p>
                {voted && (
                  <span className="badge badge-online" style={{ fontSize: 13 }}>
                    {battle.model_a?.name}
                  </span>
                )}
              </div>
              <div className="scroll-region">
                <div className="scroll-region-viewport" ref={responseARef} style={{ maxHeight: 380 }}>
                  <pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontFamily: "var(--font-ui)", fontSize: 13.5, lineHeight: 1.6, margin: 0 }}>
                    {battle.model_a?.response}
                  </pre>
                </div>
                <ScrollNudge targetRef={responseARef} orientation="vertical" deps={[battle.model_a?.response]} />
              </div>
              <div className="text-dim" style={{ fontSize: 11.5, marginTop: 14, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
                Latence : {battle.model_a?.latency_ms?.toFixed(0)} ms
              </div>
            </div>

            {/* MODÈLE B */}
            <div className={`card ${voted && voteChoice === "model_b" ? "glow-border" : ""}`} style={{ borderColor: voted && voteChoice === "model_b" ? "var(--success)" : "var(--border)" }}>
              <div className="card-header" style={{ borderBottom: "1px solid var(--border)", paddingBottom: 14, marginBottom: 14 }}>
                <p className="card-title" style={{ fontSize: 16 }}>Modèle B</p>
                {voted && (
                  <span className="badge badge-online" style={{ fontSize: 13 }}>
                    {battle.model_b?.name}
                  </span>
                )}
              </div>
              <div className="scroll-region">
                <div className="scroll-region-viewport" ref={responseBRef} style={{ maxHeight: 380 }}>
                  <pre style={{ whiteSpace: "pre-wrap", wordBreak: "break-word", fontFamily: "var(--font-ui)", fontSize: 13.5, lineHeight: 1.6, margin: 0 }}>
                    {battle.model_b?.response}
                  </pre>
                </div>
                <ScrollNudge targetRef={responseBRef} orientation="vertical" deps={[battle.model_b?.response]} />
              </div>
              <div className="text-dim" style={{ fontSize: 11.5, marginTop: 14, paddingTop: 14, borderTop: "1px solid var(--border)" }}>
                Latence : {battle.model_b?.latency_ms?.toFixed(0)} ms
              </div>
            </div>
          </div>

          {/* ZONE DE VOTE */}
          <div className="card" style={{ marginTop: 24, textAlign: "center", background: "var(--card-2)" }}>
            {!voted ? (
              <>
                <p className="card-title" style={{ marginBottom: 16, fontSize: 15 }}>Quel modèle a fourni la meilleure réponse ?</p>
                <div style={{ display: "flex", justifyContent: "center", gap: 16, flexWrap: "wrap" }}>
                  <button className="btn btn-primary" onClick={() => handleVote("model_a")} disabled={voting}>
                    👈 Le Modèle A est meilleur
                  </button>
                  <button className="btn btn-ghost" onClick={() => handleVote("tie")} disabled={voting}>
                    🤝 Égalité / Tous les deux mauvais
                  </button>
                  <button className="btn btn-primary" onClick={() => handleVote("model_b")} disabled={voting}>
                    Le Modèle B est meilleur 👉
                  </button>
                </div>
                {voting && (
                  <p className="text-dim" style={{ marginTop: 12, fontSize: 12 }}>
                    Enregistrement du vote…
                  </p>
                )}
              </>
            ) : (
              <div style={{ padding: "10px 0" }}>
                <p style={{ color: "var(--success)", fontWeight: 700, fontSize: 16, margin: "0 0 8px" }}>
                  ✅ Vote enregistré avec succès !
                </p>
                <p className="text-dim" style={{ margin: "0 0 16px" }}>
                  L'historique des modèles a été mis à jour. Le système sera plus intelligent pour la prochaine requête.
                </p>

                {voteResult?.model_a && voteResult?.model_b && (
                  <div style={{ display: "flex", gap: 14, flexWrap: "wrap", justifyContent: "center" }}>
                    <ScoreDelta
                      label="Score H"
                      name={voteResult.model_a.name}
                      data={voteResult.model_a}
                      highlight={voteChoice === "model_a"}
                    />
                    <ScoreDelta
                      label="Score H"
                      name={voteResult.model_b.name}
                      data={voteResult.model_b}
                      highlight={voteChoice === "model_b"}
                    />
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}

      <HistoryPanel />
    </div>
  );
}