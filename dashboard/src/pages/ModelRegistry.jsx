import React, { useEffect, useRef, useState } from "react";
import { getModels, postRegisterModel, postDiscoverModels, postHealthCheck, getDecisions } from "../api.js";
import ScrollNudge from "../components/ScrollNudge.jsx";

function formatCheckedAgo(isoString) {
  if (!isoString) return null;
  const seconds = Math.max(0, Math.floor((Date.now() - new Date(isoString).getTime()) / 1000));
  if (seconds < 5) return "à l'instant";
  if (seconds < 60) return `il y a ${seconds}s`;
  const minutes = Math.floor(seconds / 60);
  if (minutes < 60) return `il y a ${minutes} min`;
  const hours = Math.floor(minutes / 60);
  return `il y a ${hours} h`;
}

const EMPTY_FORM = {
  name: "",
  api_name: "",
  domain: "general",
  size: "7B",
  quality: 0.6,
  latency: 0.6,
  cost: 0.3,
  gpu_load_baseline: 0.2,
  cost_per_1k_usd: 0.001,
  avg_latency_s: 1.5,
};

export default function ModelRegistry() {
  const [models, setModels] = useState([]);
  const [openrouterKeyConfigured, setOpenrouterKeyConfigured] = useState(true);
  const [error, setError] = useState(null);
  const [selected, setSelected] = useState(null);
  const [showAddForm, setShowAddForm] = useState(false);
  const [form, setForm] = useState(EMPTY_FORM);
  const [registering, setRegistering] = useState(false);
  const [registerError, setRegisterError] = useState(null);
  const [discovering, setDiscovering] = useState(false);
  const [discoverResult, setDiscoverResult] = useState(null);
  const [checkingHealth, setCheckingHealth] = useState(false);
  const [viewMode, setViewMode] = useState("cards"); // "cards" | "table"
  const [lastChosen, setLastChosen] = useState(null);
  const [infoOpen, setInfoOpen] = useState(false);
  const listRef = useRef(null);

  function load() {
    getModels()
      .then((d) => {
        setModels(d.models || []);
        setOpenrouterKeyConfigured(d.openrouter_key_configured !== false);
      })
      .catch((err) => setError(err.message));
  }

  // Un modèle "openrouter" listé sans clé configurée ne pourra jamais
  // répondre à une vraie requête (401) — c'est un état différent d'un
  // vrai "hors ligne" (provider en panne, endpoint injoignable) : le
  // signaler distinctement évite de faire chercher un bug réseau pour
  // un simple champ vide dans .env.
  function keyMissing(m) {
    return m.source === "openrouter" && m.status !== "online" && !openrouterKeyConfigured;
  }

  const modelsAwaitingKey = models.filter(keyMissing).length;

  function loadLastChosen() {
    getDecisions(1)
      .then((d) => setLastChosen(d.decisions?.[0]?.chosen_model || null))
      .catch(() => {});
  }

  useEffect(() => {
    load();
    loadLastChosen();
    // Repolle pour que la carte du modèle choisi "pulse" en direct quand une
    // requête est routée depuis une autre page (Dashboard, Policies) —
    // c'est le signal visuel demandé : "l'Adaptive Decision Engine a choisi
    // ce modèle".
    const t = setInterval(() => {
      load();
      loadLastChosen();
    }, 6000);
    return () => clearInterval(t);
  }, []);

  async function handleRegister(e) {
    e.preventDefault();
    setRegistering(true);
    setRegisterError(null);
    try {
      await postRegisterModel({
        ...form,
        api_name: form.api_name || form.name,
        quality: Number(form.quality),
        latency: Number(form.latency),
        cost: Number(form.cost),
        gpu_load_baseline: Number(form.gpu_load_baseline),
        cost_per_1k_usd: Number(form.cost_per_1k_usd),
        avg_latency_s: Number(form.avg_latency_s),
      });
      setShowAddForm(false);
      setForm(EMPTY_FORM);
      load();
    } catch (err) {
      setRegisterError(err.message);
    } finally {
      setRegistering(false);
    }
  }

  async function handleDiscover() {
    setDiscovering(true);
    setDiscoverResult(null);
    try {
      const res = await postDiscoverModels(true);
      setDiscoverResult(res);
      load();
    } catch (err) {
      setDiscoverResult({ error: err.message });
    } finally {
      setDiscovering(false);
    }
  }

  async function handleHealthCheck() {
    setCheckingHealth(true);
    try {
      await postHealthCheck();
      load();
    } catch (err) {
      setError(err.message);
    } finally {
      setCheckingHealth(false);
    }
  }

  return (
    <div>

      {error && <div className="error-banner">Erreur de chargement : {error}</div>}

      {modelsAwaitingKey > 0 && (
        <div className="warn-banner">
          <strong>{modelsAwaitingKey} modèle(s) OpenRouter</strong> visible(s) dans le registre
          mais pas encore appelable(s) : la clé <code>OPENROUTER_API_KEY</code> n'est pas
          renseignée dans <code>.env</code>. Récupère une clé sur{" "}
          <a href="https://openrouter.ai/keys" target="_blank" rel="noreferrer">openrouter.ai/keys</a>,
          ajoute-la, puis redémarre le backend — ces modèles passeront en ligne automatiquement.
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <p className="card-title">Modèles enregistrés</p>
            <p className="card-subtitle">{models.length} modèle(s) dans le registre</p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn btn-ghost" onClick={() => setViewMode((v) => (v === "cards" ? "table" : "cards"))}>
              {viewMode === "cards" ? "☰ Vue tableau" : "▦ Vue cartes"}
            </button>
            <button className="btn btn-ghost" onClick={handleHealthCheck} disabled={checkingHealth}>
              {checkingHealth ? "Vérification..." : "Vérifier la disponibilité"}
            </button>
            <button className="btn btn-ghost" onClick={handleDiscover} disabled={discovering}>
              {discovering ? "Découverte en cours..." : "🔎 Découvrir automatiquement"}
            </button>
            <button className="btn btn-ghost" onClick={() => setShowAddForm((v) => !v)}>
              {showAddForm ? "Annuler" : "+ Ajouter un modèle"}
            </button>
          </div>
        </div>

        {discoverResult && (
          <div className={discoverResult.error ? "error-banner" : "banner"} style={{ marginBottom: 14 }}>
            {discoverResult.error
              ? `Erreur : ${discoverResult.error}`
              : `${discoverResult.total_found} modèle(s) trouvé(s) (OpenRouter + fournisseur configuré) — ` +
                `${discoverResult.registered.length} nouveau(x) enregistré(s), ` +
                `${discoverResult.skipped.length} déjà connu(s) inchangé(s)` +
                (Object.keys(discoverResult.errors || {}).length
                  ? `. Sources en erreur : ${Object.keys(discoverResult.errors).join(", ")}`
                  : ".")}
          </div>
        )}

        {showAddForm && (
          <form onSubmit={handleRegister} style={{ padding: 14, background: "var(--card-2)", borderRadius: 8, marginBottom: 14 }}>
            <div className="grid grid-3" style={{ gap: 10 }}>
              <label className="field-label">
                Nom interne (unique)
                <input required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} placeholder="mistral-7b-instruct" />
              </label>
              <label className="field-label">
                Nom API réel (optionnel)
                <input value={form.api_name} onChange={(e) => setForm({ ...form, api_name: e.target.value })} placeholder="= nom interne si vide" />
              </label>
              <label className="field-label">
                Domaine
                <input value={form.domain} onChange={(e) => setForm({ ...form, domain: e.target.value })} placeholder="code, general, ..." />
              </label>
              <label className="field-label">
                Taille
                <input value={form.size} onChange={(e) => setForm({ ...form, size: e.target.value })} placeholder="7B" />
              </label>
              <label className="field-label">
                Qualité (0..1)
                <input type="number" step="0.05" min="0" max="1" value={form.quality} onChange={(e) => setForm({ ...form, quality: e.target.value })} />
              </label>
              <label className="field-label">
                Vitesse (0..1)
                <input type="number" step="0.05" min="0" max="1" value={form.latency} onChange={(e) => setForm({ ...form, latency: e.target.value })} />
              </label>
              <label className="field-label">
                Coût normalisé (0..1)
                <input type="number" step="0.05" min="0" max="1" value={form.cost} onChange={(e) => setForm({ ...form, cost: e.target.value })} />
              </label>
              <label className="field-label">
                Coût réel / 1K tokens ($)
                <input type="number" step="0.0001" min="0" value={form.cost_per_1k_usd} onChange={(e) => setForm({ ...form, cost_per_1k_usd: e.target.value })} />
              </label>
              <label className="field-label">
                Latence moyenne réelle (s)
                <input type="number" step="0.1" min="0" value={form.avg_latency_s} onChange={(e) => setForm({ ...form, avg_latency_s: e.target.value })} />
              </label>
            </div>
            {registerError && <div className="error-banner" style={{ marginTop: 10 }}>{registerError}</div>}
            <button className="btn btn-primary" style={{ marginTop: 10 }} disabled={registering}>
              {registering ? "Enregistrement..." : "Enregistrer dans le Model Registry"}
            </button>
          </form>
        )}

        <div className="scroll-region">
        <div className="scroll-region-viewport" ref={listRef}>
        {viewMode === "cards" ? (
          <div className="model-grid">
            {models.map((m) => {
              const isChosen = m.name === lastChosen;
              return (
                <div
                  key={m.name}
                  className={`model-card ${isChosen ? "model-card-chosen" : ""}`}
                  onClick={() => setSelected(m)}
                  style={{ cursor: "pointer" }}
                >
                  {isChosen && <span className="model-card-chosen-tag">Choisi</span>}

                  <div className="model-card-head">
                    <div>
                      <div className="model-card-name">{m.name}</div>
                      <div className="model-card-meta">
                        {m.source || "manual"} · {m.domain} · {m.size}
                      </div>
                    </div>
                    <span
                      className={`badge ${m.status === "online" ? "badge-online" : keyMissing(m) ? "badge-warn" : "badge-offline"}`}
                      title={keyMissing(m) ? "OPENROUTER_API_KEY absente de .env — modèle listé mais pas appelable" : undefined}
                    >
                      <span
                        style={{
                          width: 6,
                          height: 6,
                          borderRadius: "50%",
                          background: m.status === "online" ? "var(--success)" : keyMissing(m) ? "var(--warn)" : "var(--error)",
                        }}
                      />
                      {keyMissing(m) ? "clé manquante" : m.status}
                    </span>
                  </div>

                  {m.checked_at && (
                    <div className="model-card-health-meta">
                      Vérifié {formatCheckedAgo(m.checked_at)}
                      {m.last_latency_ms != null && ` · ${Math.round(m.last_latency_ms)} ms`}
                    </div>
                  )}

                  <div>
                    <div className="model-metric-row">
                      <span className="model-metric-label">Qualité</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${m.quality * 100}%`, background: "#2DE2FF" }} />
                      </div>
                      <span className="model-metric-value">{(m.quality * 100).toFixed(0)}%</span>
                    </div>
                    <div className="model-metric-row">
                      <span className="model-metric-label">Vitesse</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${m.latency * 100}%`, background: "#3DDC84" }} />
                      </div>
                      <span className="model-metric-value">{(m.latency * 100).toFixed(0)}%</span>
                    </div>
                    <div className="model-metric-row">
                      <span className="model-metric-label">Coût</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${m.cost * 100}%`, background: "#FFB020" }} />
                      </div>
                      <span className="model-metric-value">{(m.cost * 100).toFixed(0)}%</span>
                    </div>
                    <div className="model-metric-row">
                      <span className="model-metric-label">GPU (live)</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${m.gpu_load * 100}%`, background: "#A742FF" }} />
                      </div>
                      <span className="model-metric-value">{(m.gpu_load * 100).toFixed(0)}%</span>
                    </div>
                    <div className="model-metric-row">
                      <span className="model-metric-label">Historique</span>
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${m.history * 100}%`, background: "#5C8DFF" }} />
                      </div>
                      <span className="model-metric-value">{(m.history * 100).toFixed(0)}%</span>
                    </div>
                  </div>

                  <div className="model-card-footer">
                    <span>{m.requests_total} requêtes traitées</span>
                    <span>Score historique appris (H)</span>
                  </div>
                </div>
              );
            })}
            {models.length === 0 && !error && <div className="empty-state">Chargement…</div>}
          </div>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Nom</th>
                <th>Source</th>
                <th>Domaine</th>
                <th>Taille</th>
                <th>Statut</th>
                <th>Vérifié</th>
                <th>Qualité (Q)</th>
                <th>Vitesse (L)</th>
                <th>Coût (C)</th>
                <th>Charge GPU (G) — live</th>
                <th>Historique (H)</th>
                <th>Requêtes traitées</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {models.map((m) => (
                <tr key={m.name}>
                  <td className="mono" style={{ fontWeight: 600 }}>{m.name}</td>
                  <td className="mono text-dim" style={{ fontSize: 12 }}>{m.source || "manual"}</td>
                  <td>{m.domain}</td>
                  <td>{m.size}</td>
                  <td>
                    <span
                      className={`badge ${m.status === "online" ? "badge-online" : keyMissing(m) ? "badge-warn" : "badge-offline"}`}
                      title={keyMissing(m) ? "OPENROUTER_API_KEY absente de .env — modèle listé mais pas appelable" : undefined}
                    >
                      <span
                        style={{
                          width: 6,
                          height: 6,
                          borderRadius: "50%",
                          background: m.status === "online" ? "var(--success)" : keyMissing(m) ? "var(--warn)" : "var(--error)",
                        }}
                      />
                      {keyMissing(m) ? "clé manquante" : m.status}
                    </span>
                  </td>
                  <td className="text-dim mono" style={{ fontSize: 11.5 }}>
                    {m.checked_at ? formatCheckedAgo(m.checked_at) : "—"}
                    {m.last_latency_ms != null && ` (${Math.round(m.last_latency_ms)} ms)`}
                  </td>
                  <td>{(m.quality * 100).toFixed(0)}%</td>
                  <td>{(m.latency * 100).toFixed(0)}%</td>
                  <td>{(m.cost * 100).toFixed(0)}%</td>
                  <td style={{ minWidth: 120 }}>
                    <div className="bar-track" style={{ display: "inline-block", width: 70, verticalAlign: "middle", marginRight: 8 }}>
                      <div className="bar-fill" style={{ width: `${m.gpu_load * 100}%` }} />
                    </div>
                    {(m.gpu_load * 100).toFixed(0)}%
                  </td>
                  <td>{(m.history * 100).toFixed(0)}%</td>
                  <td className="mono">{m.requests_total}</td>
                  <td>
                    <button className="btn btn-ghost" style={{ padding: "5px 10px", fontSize: 12 }} onClick={() => setSelected(m)}>
                      Détails
                    </button>
                  </td>
                </tr>
              ))}
              {models.length === 0 && !error && (
                <tr>
                  <td colSpan={13} className="empty-state">
                    Chargement…
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        )}
        </div>
        <ScrollNudge targetRef={listRef} orientation="vertical" deps={[models.length, viewMode]} />
        </div>
      </div>

      {selected && (
        <div className="modal-backdrop" onClick={() => setSelected(null)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div>
                <p className="card-title" style={{ fontSize: 16 }}>{selected.name}</p>
                <p className="card-subtitle">Score par défaut ({selected.score_default_goal})</p>
              </div>
              <button className="modal-close" onClick={() => setSelected(null)}>✕</button>
            </div>
            <table>
              <tbody>
                <tr><td className="text-dim">Domaine</td><td className="mono">{selected.domain}</td></tr>
                <tr><td className="text-dim">Taille</td><td className="mono">{selected.size}</td></tr>
                <tr><td className="text-dim">Qualité (Q)</td><td className="mono">{selected.quality}</td></tr>
                <tr><td className="text-dim">Vitesse (L)</td><td className="mono">{selected.latency}</td></tr>
                <tr><td className="text-dim">Coût (C)</td><td className="mono">{selected.cost}</td></tr>
                <tr><td className="text-dim">Coût réel / 1K tokens</td><td className="mono">${selected.cost_per_1k_usd}</td></tr>
                <tr><td className="text-dim">Latence moyenne réelle</td><td className="mono">{selected.avg_latency_s}s</td></tr>
                <tr><td className="text-dim">Charge GPU (G) — live</td><td className="mono">{selected.gpu_load}</td></tr>
                <tr><td className="text-dim">Historique (H) — EMA</td><td className="mono">{selected.history}</td></tr>
                <tr><td className="text-dim">Requêtes totales</td><td className="mono">{selected.requests_total}</td></tr>
                <tr>
                  <td className="text-dim">Dernière vérification santé</td>
                  <td className="mono">
                    {selected.checked_at ? formatCheckedAgo(selected.checked_at) : "jamais vérifié"}
                    {selected.last_latency_ms != null && ` (${Math.round(selected.last_latency_ms)} ms)`}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}