import React from "react";
import platformLogo from "../assets/logo-platform.png";

const ICONS = {
  dashboard: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="3" y="3" width="7" height="9" rx="1.5" />
      <rect x="14" y="3" width="7" height="5" rx="1.5" />
      <rect x="14" y="12" width="7" height="9" rx="1.5" />
      <rect x="3" y="16" width="7" height="5" rx="1.5" />
    </svg>
  ),
  models: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <rect x="7" y="7" width="10" height="10" rx="1.5" />
      <path d="M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2 2M17.1 17.1l2 2M19.1 4.9l-2 2M6.9 17.1l-2 2" />
    </svg>
  ),
  policies: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="3" />
      <path d="M19.4 15a1.7 1.7 0 0 0 .34 1.87l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.7 1.7 0 0 0-1.87-.34 1.7 1.7 0 0 0-1 1.55V21a2 2 0 0 1-4 0v-.09A1.7 1.7 0 0 0 9 19.4a1.7 1.7 0 0 0-1.87.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-1.55-1H3a2 2 0 0 1 0-4h.09A1.7 1.7 0 0 0 4.6 9a1.7 1.7 0 0 0-.34-1.87l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-1.55V3a2 2 0 0 1 4 0v.09a1.7 1.7 0 0 0 1 1.55 1.7 1.7 0 0 0 1.87-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06A1.7 1.7 0 0 0 19.4 9a1.7 1.7 0 0 0 1.55 1H21a2 2 0 0 1 0 4h-.09a1.7 1.7 0 0 0-1.51 1z" />
    </svg>
  ),
  logs: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <ellipse cx="12" cy="5" rx="8" ry="3" />
      <path d="M4 5v14c0 1.66 3.58 3 8 3s8-1.34 8-3V5" />
      <path d="M4 12c0 1.66 3.58 3 8 3s8-1.34 8-3" />
    </svg>
  ),
  monitoring: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M22 12h-4l-3 9L9 3l-3 9H2" />
    </svg>
  ),
  arena: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <path d="M6.5 6.5L17.5 17.5M17.5 6.5L6.5 17.5" />
      <circle cx="6.5" cy="6.5" r="2" />
      <circle cx="17.5" cy="17.5" r="2" />
      <circle cx="17.5" cy="6.5" r="2" />
      <circle cx="6.5" cy="17.5" r="2" />
    </svg>
  ),
  settings: (
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
      <circle cx="12" cy="12" r="3" />
      <path d="M12 1v6m0 10v6M4.2 4.2l4.2 4.2m7.2 7.2l4.2 4.2M1 12h6m10 0h6M4.2 19.8l4.2-4.2m7.2-7.2l4.2-4.2" />
    </svg>
  ),
};

const NAV_ITEMS = [
  { key: "dashboard", label: "Tableau de bord", icon: "dashboard" },
  { key: "arena", label: "Arena — Battle Mode", icon: "arena" },
  { key: "models", label: "Registre des modèles", icon: "models" },
  { key: "policies", label: "Politiques de routage", icon: "policies" },
  { key: "logs", label: "Mémoire d'expérience", icon: "logs" },
  { key: "monitoring", label: "Monitoring système", icon: "monitoring" },
];

export default function Sidebar({ page, setPage, collapsed }) {
  return (
    <aside className={`sidebar ${collapsed ? "sidebar-collapsed" : ""}`}>
      <div className="sidebar-logo">
        <img src={platformLogo} alt="Adaptive LLM Router" className="sidebar-logo-mark" />
        {/*
          Le libellé est du vrai texte (pas un raster) : net à toute taille
          d'écran/zoom, et il suit la couleur du thème clair/sombre au lieu
          d'être figé dans un PNG.
        */}
        <div className="sidebar-logo-text">
          <span className="logo-title">Adaptive</span>
          <span className="logo-subtitle">LLM Router</span>
        </div>
      </div>

      <nav className="sidebar-nav">
        <div className="sidebar-section-label">Pilotage</div>
        {NAV_ITEMS.map((item) => (
          <button
            key={item.key}
            className={`nav-item ${page === item.key ? "active" : ""}`}
            onClick={() => setPage(item.key)}
            title={collapsed ? item.label : undefined}
          >
            {ICONS[item.icon]}
            <span className="nav-item-label">{item.label}</span>
          </button>
        ))}

        <div className="sidebar-section-label">Système</div>
        <button
          className={`nav-item ${page === "settings" ? "active" : ""}`}
          onClick={() => setPage("settings")}
          title={collapsed ? "Configuration" : undefined}
        >
          {ICONS.settings}
          <span className="nav-item-label">Configuration</span>
        </button>
      </nav>

      <div className="sidebar-footer">
        <div className="avatar">TA</div>
        <div className="sidebar-footer-text">
          <div className="sidebar-user-name">Talan Tunisie</div>
          <div className="sidebar-user-role">Ingénierie Plateforme</div>
        </div>
      </div>
    </aside>
  );
}

export { NAV_ITEMS };