import React, { useState } from "react";
import { API_BASE } from "../api.js";

export default function Settings({ health }) {
  const [infoOpen, setInfoOpen] = useState(false);
  const isOk = health?.status === "ok";
  const vllmModels = health?.vllm_models_available || [];

  return (
    <div>
      <div className="info-banner">
        <div className="info-banner-header" onClick={() => setInfoOpen((v) => !v)}>
          <span className="info-banner-icon">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <circle cx="12" cy="12" r="9" />
              <path d="M12 16v-5M12 8h.01" />
            </svg>
          </span>
          <span className="info-banner-title">Comment changer ces paramètres ?</span>
          <span className={`info-banner-chevron ${infoOpen ? "open" : ""}`}>
            <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
              <path d="M6 9l6 6 6-6" />
            </svg>
          </span>
        </div>
        {infoOpen && (
          <div className="info-banner-body">
            <p>
              L'URL de l'API est lue depuis <code>VITE_API_BASE</code>. Pour la changer, crée ou
              édite <code>dashboard/.env</code> (ex. <code>VITE_API_BASE=http://localhost:8000</code>)
              puis relance <code>npm run dev</code> — Vite ne recharge pas les variables d'env à chaud.
            </p>
            <p>
              Le statut <code>/health</code> et la liste des modèles vLLM détectés proviennent
              directement de la réponse du backend FastAPI, rafraîchie automatiquement.
            </p>
          </div>
        )}
      </div>

      <p className="section-title" style={{ marginTop: 0 }}>État de la connexion</p>
      <div className="status-card-grid">
        <div className="status-card glow-border">
          <span className="status-card-label">URL de l'API</span>
          <span className="status-card-value">{API_BASE}</span>
          <span className="text-dim" style={{ fontSize: 11 }}>VITE_API_BASE</span>
        </div>

        <div className="status-card glow-border">
          <span className="status-card-label">Statut /health</span>
          <div className="status-orb-row">
            <span className={`status-orb ${isOk ? "status-orb-ok" : "status-orb-error"}`} />
            <span className="status-orb-label">{health ? health.status : "inconnu"}</span>
          </div>
          <span className="text-dim" style={{ fontSize: 11 }}>
            {isOk ? "Backend joignable" : "Backend hors ligne ou injoignable"}
          </span>
        </div>

        <div className="status-card glow-border">
          <span className="status-card-label">Modèles vLLM détectés</span>
          <span className="status-card-value">{vllmModels.length}</span>
          <span className="text-dim" style={{ fontSize: 11 }}>via core/live_load.py</span>
        </div>
      </div>

      <p className="section-title">Modèles vLLM détectés</p>
      <div className="vllm-terminal">
        <div>
          <span className="vllm-terminal-prompt">❯</span> curl {API_BASE}/health
        </div>
        {vllmModels.length ? (
          vllmModels.map((m) => (
            <div className="vllm-terminal-model" key={m}>
              {m}
            </div>
          ))
        ) : (
          <div className="vllm-terminal-empty">aucun modèle vLLM détecté pour le moment</div>
        )}
      </div>
    </div>
  );
}
