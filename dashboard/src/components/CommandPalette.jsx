import React, { useEffect, useMemo, useRef, useState } from "react";
import { getModels } from "../api.js";

const PAGES = [
  { id: "dashboard", label: "Vue d'ensemble", sub: "Dashboard — terminal de routage, KPIs" },
  { id: "models", label: "Registre des modèles", sub: "Model Registry — profils Q/L/C/G" },
  { id: "policies", label: "Politiques de routage", sub: "Objectifs métier (Qualité / Coût / Vitesse)" },
  { id: "logs", label: "Mémoire d'expérience", sub: "Historique et traçabilité des décisions" },
  { id: "monitoring", label: "Monitoring système", sub: "Grafana / Prometheus" },
  { id: "settings", label: "Configuration", sub: "Connexion API, statut /health" },
];

const GOALS = [
  { id: "balanced", label: "Équilibré", sub: "Objectif métier — pondération standard" },
  { id: "cost", label: "Coût minimal", sub: "Objectif métier — minimise le coût" },
  { id: "quality", label: "Qualité max", sub: "Objectif métier — maximise la qualité" },
  { id: "latency", label: "Vitesse max", sub: "Objectif métier — minimise la latence" },
];

function norm(s) {
  return (s || "")
    .toLowerCase()
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "");
}

/**
 * CommandPalette — la vraie "recherche" de la loupe : navigue entre les
 * pages, applique un objectif métier (ex. "Équilibré"), ou saute vers un
 * modèle du registre — contrairement à l'Omnibar (⌘K) qui, lui, sert à
 * piloter un objectif métier en langage naturel. Deux entrées, deux
 * usages distincts, pour ne plus les confondre.
 */
export default function CommandPalette({ open, onClose, onNavigate, onSetGoal }) {
  const [query, setQuery] = useState("");
  const [models, setModels] = useState([]);
  const inputRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    inputRef.current?.focus();
    getModels()
      .then((d) => setModels(d.models || []))
      .catch(() => setModels([]));
  }, [open]);

  useEffect(() => {
    function onKey(e) {
      if (e.key === "Escape") onClose();
    }
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const results = useMemo(() => {
    const q = norm(query.trim());

    const pageItems = PAGES.filter((p) => !q || norm(p.label).includes(q) || norm(p.sub).includes(q)).map((p) => ({
      key: `page-${p.id}`,
      type: "Page",
      label: p.label,
      sub: p.sub,
      action: () => onNavigate(p.id),
    }));

    const goalItems = GOALS.filter((g) => !q || norm(g.label).includes(q) || norm(g.sub).includes(q)).map((g) => ({
      key: `goal-${g.id}`,
      type: "Objectif",
      label: g.label,
      sub: g.sub,
      action: () => onSetGoal(g.id),
    }));

    const modelItems = q
      ? models
          .filter((m) => norm(m.name).includes(q))
          .slice(0, 6)
          .map((m) => ({
            key: `model-${m.name}`,
            type: "Modèle",
            label: m.name,
            sub: m.status === "online" ? "● en ligne — ouvrir dans le Registre" : "● hors ligne — ouvrir dans le Registre",
            action: () => onNavigate("models"),
          }))
      : [];

    return [...pageItems, ...goalItems, ...modelItems];
  }, [query, models, onNavigate, onSetGoal]);

  function run(item) {
    item.action();
    onClose();
  }

  if (!open) return null;

  return (
    <div className="cmdk-backdrop" onClick={onClose}>
      <div className="cmdk-panel glow-border" onClick={(e) => e.stopPropagation()}>
        <div className="cmdk-input-row">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="var(--cyan)" strokeWidth="2">
            <circle cx="11" cy="11" r="7" />
            <path d="M21 21l-4.3-4.3" />
          </svg>
          <input
            ref={inputRef}
            type="text"
            placeholder="Rechercher une page, un objectif métier, un modèle…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <kbd>Échap</kbd>
        </div>

        <div className="cmdk-results">
          {results.length === 0 && <div className="cmdk-empty">Aucun résultat pour « {query} ».</div>}
          {results.map((r) => (
            <button key={r.key} className="cmdk-result" onClick={() => run(r)}>
              <span className={`cmdk-tag cmdk-tag-${r.type}`}>{r.type}</span>
              <span className="cmdk-result-text">
                <span className="cmdk-result-label">{r.label}</span>
                <span className="cmdk-result-sub text-dim">{r.sub}</span>
              </span>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}