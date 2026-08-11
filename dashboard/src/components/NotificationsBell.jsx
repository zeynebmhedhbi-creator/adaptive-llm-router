import React, { useEffect, useRef, useState } from "react";
import { getModels } from "../api.js";

/**
 * NotificationsBell — remplace l'ancien bouton qui se contentait de faire
 * disparaître le point rouge sans rien montrer. Ici la cloche ouvre un
 * vrai panneau avec les modèles actuellement hors ligne (source : GET
 * /models, même endpoint que le Dashboard et le Registre) ; cliquer sur
 * une alerte t'emmène directement sur le Registre des modèles.
 */
export default function NotificationsBell({ onNavigate }) {
  const [open, setOpen] = useState(false);
  const [models, setModels] = useState([]);
  const [readNames, setReadNames] = useState(() => new Set());
  const wrapRef = useRef(null);

  useEffect(() => {
    let alive = true;
    async function poll() {
      try {
        const d = await getModels();
        if (alive) setModels(d.models || []);
      } catch {
        /* silencieux : le statut API global est déjà visible via le status-pill de la Topbar */
      }
    }
    poll();
    const t = setInterval(poll, 15000);
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, []);

  useEffect(() => {
    function onDocClick(e) {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) setOpen(false);
    }
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const offline = models.filter((m) => m.status !== "online");
  const unread = offline.filter((m) => !readNames.has(m.name));

  function toggle() {
    setOpen((v) => {
      const next = !v;
      if (next) setReadNames(new Set(offline.map((m) => m.name)));
      return next;
    });
  }

  return (
    <div className="notif-wrap" ref={wrapRef}>
      <button
        className="icon-btn"
        title={unread.length ? `${unread.length} modèle(s) hors ligne` : "Aucune alerte"}
        onClick={toggle}
      >
        <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
          <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
          <path d="M13.7 21a2 2 0 0 1-3.4 0" />
        </svg>
        {unread.length > 0 && <span className="notif-dot" />}
      </button>

      {open && (
        <div className="notif-dropdown glow-border">
          <div className="notif-dropdown-header">
            Alertes système
            <span className="text-dim" style={{ fontWeight: 400, fontSize: 11 }}>
              {" "}
              — {offline.length} modèle(s) hors ligne
            </span>
          </div>

          {offline.length === 0 ? (
            <div className="notif-empty">✅ Tous les modèles enregistrés sont en ligne.</div>
          ) : (
            offline.map((m) => (
              <button
                key={m.name}
                className="notif-item"
                onClick={() => {
                  onNavigate?.("models");
                  setOpen(false);
                }}
              >
                <span className="notif-item-dot" />
                <span className="notif-item-text">
                  <span className="notif-item-title">{m.name}</span>
                  <span className="notif-item-sub text-dim">est hors ligne — voir dans le Registre</span>
                </span>
              </button>
            ))
          )}
        </div>
      )}
    </div>
  );
}