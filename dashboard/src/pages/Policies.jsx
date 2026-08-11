import React, { useEffect, useState } from "react";
import { getModels, postParseObjective, postRoute, postSimulatePolicy } from "../api.js";

const GOAL_LABELS = {
  cost: "Coût minimal",
  quality: "Qualité maximale",
  latency: "Vitesse maximale",
  balanced: "Équilibré",
};

const WEIGHT_LABELS = { wQ: "Qualité", wL: "Vitesse", wC: "Coût", wG: "Charge GPU", wH: "Historique" };
const WEIGHT_COLORS = { wQ: "#2DE2FF", wL: "#12B886", wC: "#F76707", wG: "#845EF7", wH: "#4C6EF5" };

export default function Policies({ businessGoal, setBusinessGoal, contentTypeHint, setContentTypeHint }) {
  const [weightsByGoal, setWeightsByGoal] = useState(null);
  const [nlText, setNlText] = useState("Je veux réduire les coûts pour l'équipe support ce mois-ci");
  const [simulating, setSimulating] = useState(false);
  const [simResult, setSimResult] = useState(null);
  const [parseInfo, setParseInfo] = useState(null);
  const [error, setError] = useState(null);

  // --- Simulateur "what-if" (idée B) : gratuit, rejoue les décisions
  // récentes avec une pondération hypothétique sans jamais appeler vLLM.
  const [whatIfGoal, setWhatIfGoal] = useState("balanced");
  const [whatIfLoading, setWhatIfLoading] = useState(false);
  const [whatIfResult, setWhatIfResult] = useState(null);
  const [whatIfError, setWhatIfError] = useState(null);

  async function handleWhatIf() {
    setWhatIfLoading(true);
    setWhatIfError(null);
    setWhatIfResult(null);
    try {
      const res = await postSimulatePolicy(whatIfGoal, null, 20);
      setWhatIfResult(res);
    } catch (err) {
      setWhatIfError(err.message);
    } finally {
      setWhatIfLoading(false);
    }
  }

  useEffect(() => {
    getModels()
      .then((d) => setWeightsByGoal(d.weights_by_goal || null))
      .catch((err) => setError(err.message));
  }, []);

  async function handleSimulate() {
    setSimulating(true);
    setSimResult(null);
    setParseInfo(null);
    setError(null);
    try {
      // 1) Objective Parser Agent : un LLM interprète le texte libre et choisit
      //    l'objectif métier réel le plus proche (avec repli mots-clés si le LLM échoue).
      const parsed = await postParseObjective(nlText);
      setParseInfo(parsed);
      setBusinessGoal(parsed.business_goal);
      setContentTypeHint?.(parsed.content_type || null);

      // 2) On route réellement la requête avec cet objectif métier ET le
      //    contenu déjà détecté, pour que /route ne recontredise pas
      //    l'Objective Parser Agent sur le même texte.
      const res = await postRoute(nlText, parsed.business_goal, undefined, parsed.content_type);
      setSimResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setSimulating(false);
    }
  }

  return (
    <div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <div>
            <p className="card-title">Pilotage par langage naturel</p>
            <p className="card-subtitle">Objective Parser Agent → objectif métier réel → /route</p>
          </div>
        </div>
        <textarea rows={2} value={nlText} onChange={(e) => setNlText(e.target.value)} />
        <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 10 }}>
          <button className="btn btn-cyan" onClick={handleSimulate} disabled={simulating}>
            {simulating ? "Analyse en cours..." : "Simuler la nouvelle politique"}
          </button>
        </div>

        {error && <div className="error-banner" style={{ marginTop: 12 }}>{error}</div>}

        {parseInfo && (
          <div style={{ marginTop: 14, padding: 14, background: "var(--bg)", borderRadius: 8, fontSize: 13 }}>
            <p style={{ margin: "0 0 4px" }}>
              Objectif détecté : <strong>{GOAL_LABELS[parseInfo.business_goal]}</strong>{" "}
              <span className={`badge ${parseInfo.source === "llm" ? "badge-online" : "badge-suboptimal"}`}>
                {parseInfo.source === "llm" ? "🧠 LLM" : "⚙️ mots-clés (repli)"}
              </span>
            </p>
            {parseInfo.content_type && (
              <p style={{ margin: "0 0 4px" }}>
                Contenu détecté : <strong>{parseInfo.content_type}</strong>{" "}
                <span className="text-dim" style={{ fontSize: 11.5 }}>
                  (type de tâche, distinct de l'objectif métier ci-dessus)
                </span>
              </p>
            )}
            <p style={{ margin: "0 0 8px", fontStyle: "italic" }}>« {parseInfo.reasoning} »</p>
            {simResult && (
              <>
                <p style={{ margin: "0 0 4px" }}>
                  Modèle choisi : <strong>{simResult.chosen_model}</strong> — score{" "}
                  {simResult.scores.find((s) => s.model_name === simResult.chosen_model)?.score}
                </p>
                <p className="text-dim" style={{ margin: "0 0 4px", fontSize: 12 }}>
                  Type de tâche utilisé pour le routage : <strong>{simResult.task_type}</strong>
                  {(() => {
                    if (simResult.capability_gap) {
                      return (
                        <>
                          {" — "}
                          <span className="badge badge-suboptimal">aucun modèle capable de "{simResult.required_capability || simResult.task_type}"</span>
                          {" "}(détecté via {simResult.capability_detection_source || "?"}).
                          Provisioning déclenché{simResult.provisioning_job_id ? ` (job #${simResult.provisioning_job_id})` : ""},
                          repli temporaire sur le meilleur généraliste texte — pas un choix spécialisé.
                        </>
                      );
                    }
                    const chosenScore = simResult.scores.find((s) => s.model_name === simResult.chosen_model);
                    const affinity = chosenScore?.task_affinity_bonus || 0;
                    return affinity > 0 ? (
                      <> — affinité tâche du modèle choisi : <strong>{affinity.toFixed(2)}</strong></>
                    ) : (
                      <> — affinité tâche neutre pour "{simResult.task_type}"</>
                    );
                  })()}
                </p>
                {simResult.reasoning && (
                  <p style={{ margin: "0 0 4px", fontStyle: "italic" }}>« {simResult.reasoning} »</p>
                )}
                <p className="text-dim" style={{ margin: 0 }}>
                  Latence {simResult.latency_ms.toFixed(0)} ms · Coût ${simResult.estimated_cost}
                </p>
              </>
            )}
          </div>
        )}
      </div>

      <div className="card glow-border" style={{ marginBottom: 18 }}>
        <div className="card-header">
          <div>
            <p className="card-title">Simulateur "what-if" — gratuit, sans appeler vLLM</p>
            <p className="card-subtitle">
              Rejoue les 20 dernières décisions avec une pondération hypothétique et estime l'effet
              (économie, changements de modèle) — voir <code>POST /simulate-policy</code>.
            </p>
          </div>
        </div>
        <div style={{ display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <select value={whatIfGoal} onChange={(e) => setWhatIfGoal(e.target.value)} style={{ maxWidth: 220 }}>
            <option value="balanced">Équilibré</option>
            <option value="cost">Coût minimal</option>
            <option value="quality">Qualité max</option>
            <option value="latency">Vitesse max</option>
          </select>
          <button className="btn btn-cyan" onClick={handleWhatIf} disabled={whatIfLoading}>
            {whatIfLoading ? "Simulation en cours…" : "Simuler sur les 20 dernières décisions"}
          </button>
        </div>

        {whatIfError && <div className="error-banner" style={{ marginTop: 12 }}>{whatIfError}</div>}

        {whatIfResult && (
          <div style={{ marginTop: 14, padding: 14, background: "var(--bg)", borderRadius: 8, fontSize: 13 }}>
            {whatIfResult.evaluated === 0 ? (
              <p className="text-dim" style={{ margin: 0 }}>Aucune décision dans l'historique pour simuler.</p>
            ) : (
              <>
                <p style={{ margin: "0 0 6px" }}>
                  Sur les <strong>{whatIfResult.evaluated}</strong> dernières décisions, avec la politique{" "}
                  <strong>{GOAL_LABELS[whatIfGoal]}</strong> :{" "}
                  <strong>{whatIfResult.would_change}</strong> aurai(en)t choisi un modèle différent.
                </p>
                <p style={{ margin: "0 0 10px" }}>
                  Coût réel payé : <strong>${whatIfResult.actual_cost}</strong> — coût simulé :{" "}
                  <strong>${whatIfResult.simulated_cost}</strong> —{" "}
                  <span className={whatIfResult.savings >= 0 ? "badge badge-online" : "badge badge-suboptimal"}>
                    {whatIfResult.savings >= 0 ? "économie" : "surcoût"} estimé(e) : $
                    {Math.abs(whatIfResult.savings)} ({whatIfResult.savings_pct}%)
                  </span>
                </p>
                {whatIfResult.changes.length > 0 && (
                  <table style={{ fontSize: 12 }}>
                    <thead>
                      <tr>
                        <th>Décision</th>
                        <th>Type</th>
                        <th>Modèle réel</th>
                        <th>Modèle simulé</th>
                        <th>Δ coût</th>
                      </tr>
                    </thead>
                    <tbody>
                      {whatIfResult.changes.map((c) => (
                        <tr key={c.decision_id}>
                          <td className="mono text-dim">#{c.decision_id}</td>
                          <td>{c.task_type}</td>
                          <td>{c.actual_model}</td>
                          <td style={{ fontWeight: 600 }}>{c.simulated_model}</td>
                          <td className="mono">${(c.actual_cost - c.simulated_cost).toFixed(5)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                )}
                <p className="text-dim" style={{ margin: "10px 0 0", fontSize: 11.5 }}>
                  Estimation directionnelle basée sur les profils ACTUELS des modèles et l'EMA actuelle —
                  pas un audit rétroactif exact (les conditions historiques réelles ne sont pas rejouées).
                </p>
              </>
            )}
          </div>
        )}
      </div>

      <p className="section-title">Objectifs métier disponibles (poids réels)</p>
      <div className="grid grid-3">
        {["balanced", "cost", "quality", "latency"].map((goal) => {
          const w = weightsByGoal?.[goal];
          return (
            <div
              className="card"
              key={goal}
              style={{
                cursor: "pointer",
                border: businessGoal === goal ? "2px solid var(--cyan)" : "1px solid var(--border)",
              }}
              onClick={() => setBusinessGoal(goal)}
            >
              <div className="card-header">
                <p className="card-title">{GOAL_LABELS[goal]}</p>
                {businessGoal === goal && <span className="badge badge-optimal">actif</span>}
              </div>
              {!w && <p className="text-dim" style={{ fontSize: 12 }}>Chargement…</p>}
              {w &&
                Object.entries(w).map(([k, v]) => (
                  <div key={k} className="slider-row" style={{ marginBottom: 10 }}>
                    <div className="slider-row-head" style={{ fontSize: 12 }}>
                      <span>{WEIGHT_LABELS[k]}</span>
                      <span className="val">{Math.round(v * 100)}%</span>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill" style={{ width: `${v * 100}%`, background: WEIGHT_COLORS[k] }} />
                    </div>
                  </div>
                ))}
            </div>
          );
        })}
      </div>
    </div>
  );
}