import React, { useState, useRef, useEffect } from "react";
import { postParseObjective } from "../api.js";

const WEIGHT_LABELS = { wQ: "Qualité", wL: "Vitesse", wC: "Coût", wG: "Charge GPU", wH: "Historique" };
const WEIGHT_COLORS = { wQ: "#2DE2FF", wL: "#3DDC84", wC: "#FFB020", wG: "#A742FF", wH: "#5C8DFF" };

const EXAMPLES = [
  "Réduis les coûts de 90% pour l'équipe support",
  "Priorise la qualité, le prix n'est pas un problème",
  "Réponds en moins d'1 seconde pour le chatbot bancaire",
];

/**
 * Omnibar — "Pilotage par objectifs métier en langage naturel".
 *
 * Élément signature du Command Center : un champ flottant, central, à la
 * bordure luminescente, qui appelle POST /parse-objective (Objective Parser
 * Agent) et prévisualise en direct la pondération {wQ,wL,wC,wG,wH} qui en
 * résulte avant que l'utilisateur ne l'applique réellement au routage.
 */
export default function Omnibar({ onApply, open: controlledOpen, onOpenChange }) {
  // Contrôlable depuis l'extérieur (ex. la loupe de la Topbar) tout en
  // gardant son fonctionnement autonome (raccourci ⌘K, bouton "trigger")
  // quand personne ne pilote son état depuis le parent.
  const isControlled = controlledOpen !== undefined;
  const [internalOpen, setInternalOpen] = useState(false);
  const open = isControlled ? controlledOpen : internalOpen;
  const setOpen = (v) => (isControlled ? onOpenChange?.(v) : setInternalOpen(v));

  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  useEffect(() => {
    function onKey(e) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen(true);
      }
      if (e.key === "Escape") setOpen(false);
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  async function handleParse(e) {
    e.preventDefault();
    if (!text.trim()) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      const parsed = await postParseObjective(text);
      setResult(parsed);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function handleApply() {
    if (!result) return;
    onApply?.({
      businessGoal: result.business_goal,
      customWeights: result.weights || null,
      contentType: result.content_type || null,
      sourceText: text,
    });
    setOpen(false);
    setResult(null);
    setText("");
  }

  return (
    <>
      <button className="omnibar-trigger" onClick={() => setOpen(true)}>
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M12 3v18M3 12h18" opacity="0" />
          <circle cx="11" cy="11" r="7" />
          <path d="M21 21l-4.3-4.3" />
        </svg>
        <span>Piloter un objectif métier…</span>
        <kbd>⌘K</kbd>
      </button>

      {open && (
        <div className="omnibar-backdrop" onClick={() => setOpen(false)}>
          <div className="omnibar-panel glow-border" onClick={(e) => e.stopPropagation()}>
            <form onSubmit={handleParse} className="omnibar-form">
              <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="var(--cyan)" strokeWidth="2">
                <path d="M12 2l2.4 6.6L21 11l-6.6 2.4L12 20l-2.4-6.6L3 11l6.6-2.4z" />
              </svg>
              <input
                ref={inputRef}
                type="text"
                placeholder='ex. "Réduis les coûts de 90% pour l’équipe support"'
                value={text}
                onChange={(e) => setText(e.target.value)}
              />
              <button className="btn btn-cyan" type="submit" disabled={loading || !text.trim()}>
                {loading ? "Analyse…" : "Interpréter"}
              </button>
            </form>

            {!result && !loading && (
              <div className="omnibar-examples">
                {EXAMPLES.map((ex) => (
                  <button key={ex} className="omnibar-chip" onClick={() => setText(ex)}>
                    {ex}
                  </button>
                ))}
              </div>
            )}

            {error && <div className="error-banner" style={{ marginTop: 12 }}>{error}</div>}

            {result && (
              <div className="omnibar-result">
                <div className="omnibar-result-head">
                  <span>
                    Objectif métier détecté : <strong>{result.business_goal}</strong>
                  </span>
                  <span className={`badge ${result.source === "llm" ? "badge-online" : "badge-suboptimal"}`}>
                    {result.source === "llm" ? "🧠 LLM" : "⚙️ mots-clés (repli)"}
                  </span>
                </div>
                {result.content_type && (
                  <p className="text-dim" style={{ fontSize: 12.5, margin: "4px 0 0" }}>
                    Contenu détecté : <strong>{result.content_type}</strong> — distinct de
                    l'objectif métier, restreindra le routage aux modèles spécialisés pour ce
                    type de tâche quand ils existent.
                  </p>
                )}
                <p className="omnibar-reasoning">« {result.reasoning} »</p>

                <div className="omnibar-weights">
                  {Object.entries(result.weights || {}).map(([k, v]) => (
                    <div key={k} className="weight-bar-row">
                      <span className="weight-bar-label">{WEIGHT_LABELS[k] || k}</span>
                      <div className="bar-track">
                        <div
                          className="bar-fill weight-bar-anim"
                          style={{ width: `${Math.round(v * 100)}%`, background: WEIGHT_COLORS[k] }}
                        />
                      </div>
                      <span className="weight-bar-pct">{Math.round(v * 100)}%</span>
                    </div>
                  ))}
                  {!result.weights && (
                    <p className="text-dim" style={{ fontSize: 12.5 }}>
                      Pas de niveau précis détecté dans la phrase — utilisera le preset "
                      {result.business_goal}" standard (voir page Politiques).
                    </p>
                  )}
                </div>

                <div className="omnibar-actions">
                  <button className="btn btn-ghost" onClick={() => setResult(null)}>
                    Reformuler
                  </button>
                  <button className="btn btn-primary" onClick={handleApply}>
                    Appliquer au routage
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </>
  );
}