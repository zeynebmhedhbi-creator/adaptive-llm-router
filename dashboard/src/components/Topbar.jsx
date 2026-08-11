import React, { useState, useEffect } from "react";
import Omnibar from "./Omnibar.jsx";
import CommandPalette from "./CommandPalette.jsx";
import NotificationsBell from "./NotificationsBell.jsx";
import { getBackendMode, setBackendMode } from "../api.js";

const TITLES = {
  dashboard: ["Vue d'ensemble", "Etat du système d'orchestration en temps réel"],
  arena: ["Arena — Battle Mode", "Combat de modèles en direct, vote humain, mise à jour de l'historique"],
  models: ["Registre des modèles", "Modèles LLM déclarés et leur profil de scoring"],
  policies: ["Politiques de routage", "Pilotage des objectifs métier (Qualité / Coût / Vitesse)"],
  logs: ["Mémoire d'expérience", "Historique et explicabilité des décisions de routage"],
  monitoring: ["Monitoring système", "Métriques infrastructure vLLM / Prometheus"],
  settings: ["Configuration", "Paramètres de connexion à l'API"],
};

export default function Topbar({
  page,
  setPage,
  sidebarCollapsed,
  onToggleSidebar,
  businessGoal,
  setBusinessGoal,
  contentTypeHint,
  setContentTypeHint,
  contentTypeLocked,
  onClearContentType,
  health,
  vllmHealth,
  onApplyObjective,
  customWeights,
}) {
  const [title, subtitle] = TITLES[page] || TITLES.dashboard;
  const isOk = health?.status === "ok";

  // Badge "X/Y modèles en ligne" (GET /health/vllm) : vert si tous en ligne,
  // ambre si partiel, rouge si aucun — signal plus fin que le "API
  // connectée" ci-dessous, qui ne dit rien sur les modèles derrière l'API.
  const vllmTone =
    !vllmHealth || vllmHealth.total === 0
      ? "unknown"
      : vllmHealth.online === vllmHealth.total
      ? "ok"
      : vllmHealth.online === 0
      ? "error"
      : "warn";

  // Loupe -> CommandPalette : la vraie "recherche" (pages, objectifs métier,
  // modèles). Distinct de l'Omnibar (⌘K), qui reste dédié au pilotage par
  // objectif métier en langage naturel et gère son propre trigger/état.
  const [paletteOpen, setPaletteOpen] = useState(false);

  // Gestion du thème clair/sombre (Talan redesign)
  const [isDarkMode, setIsDarkMode] = useState(false);

  // Mode backend Groq <-> vLLM Azure (bouton, même esprit que le toggle
  // clair/sombre juste en dessous). "groq" par défaut tant qu'on n'a pas
  // reçu la réponse de GET /settings/backend-mode, pour ne jamais afficher
  // "vllm" par erreur pendant le chargement initial.
  const [backendMode, setBackendModeState] = useState("groq");
  const [switching, setSwitching] = useState(false);
  // Confirmation avant bascule vers vLLM : petit popover ancré sous le
  // bouton (même esprit que .notif-dropdown), plus un modal plein écran —
  // l'info est secondaire et déjà redondante avec le badge "X/Y modèles
  // en ligne" affiché juste à côté dans la topbar. null = fermé.
  const [confirmModal, setConfirmModal] = useState(null);
  // Modale d'erreur — reste un vrai modal bloquant, remplace window.alert().
  const [errorModal, setErrorModal] = useState(null);

  useEffect(() => {
    getBackendMode()
      .then((r) => setBackendModeState(r.mode))
      .catch(() => {
        /* backend pas encore up au premier rendu, on garde "groq" */
      });
  }, []);

  const applyBackendModeSwitch = async (next) => {
    setSwitching(true);
    try {
      const r = await setBackendMode(next);
      setBackendModeState(r.mode);
    } catch (e) {
      setErrorModal(`Échec du changement de mode : ${e.message}`);
    } finally {
      setSwitching(false);
    }
  };

  const toggleBackendMode = () => {
    const next = backendMode === "groq" ? "vllm" : "groq";
    if (next === "vllm") {
      setConfirmModal(next);
      return;
    }
    applyBackendModeSwitch(next);
  };

  useEffect(() => {
    // Applique ou retire la classe .theme-dark sur la racine du document
    if (isDarkMode) {
      document.documentElement.classList.add("theme-dark");
    } else {
      document.documentElement.classList.remove("theme-dark");
    }
  }, [isDarkMode]);

  return (
    <header className="topbar">
      <button
        className="sidebar-toggle-btn"
        onClick={onToggleSidebar}
        title={sidebarCollapsed ? "Déployer le menu" : "Replier le menu"}
        aria-label={sidebarCollapsed ? "Déployer le menu" : "Replier le menu"}
        aria-pressed={sidebarCollapsed}
      >
        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
          <path d="M4 6h16M4 12h16M4 18h16" />
        </svg>
      </button>

      <div className="topbar-title">
        <h1>{title}</h1>
        <p>{subtitle}</p>
      </div>

      <div className="topbar-right">
        <Omnibar onApply={onApplyObjective} />

        <div className="goal-select" title="Objectif métier global appliqué au routage">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="12" cy="12" r="8" />
            <circle cx="12" cy="12" r="3.2" fill="currentColor" stroke="none" />
            <path d="M12 2v3.2M12 18.8V22M22 12h-3.2M5.2 12H2" />
          </svg>
          <select value={businessGoal} onChange={(e) => setBusinessGoal(e.target.value)}>
            <option value="balanced">Équilibré</option>
            <option value="cost">Coût minimal</option>
            <option value="quality">Qualité max</option>
            <option value="latency">Vitesse max</option>
          </select>
          {customWeights && <span className="omnibar-active-dot" title="Poids continus personnalisés actifs" />}
        </div>

        <div className="goal-select" title="Forcer manuellement le type de contenu (content_type) envoyé à /route — indépendant de l'Objective Parser / Policies, utile pour tester un routage précis sans repasser par le pilotage en langage naturel">
          <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <path d="M4 4h16v4H4zM4 12h10v8H4zM17 12h3v8h-3z" />
          </svg>
          <select
            value={contentTypeHint || ""}
            onChange={(e) => setContentTypeHint?.(e.target.value || null)}
          >
            <option value="">Contenu : auto</option>
            <option value="code">code</option>
            <option value="math">math</option>
            <option value="text_processing">text_processing</option>
            <option value="general">general</option>
            <option value="image_generation">image_generation</option>
            <option value="audio_transcription">audio_transcription</option>
            <option value="tts">tts</option>
          </select>
        </div>

        {contentTypeHint && (
          <button
            className="badge badge-online"
            style={{ display: "flex", alignItems: "center", gap: 4, cursor: "pointer", border: "none" }}
            title={
              contentTypeLocked
                ? `Contenu FORCÉ manuellement : "${contentTypeHint}" — ne sera jamais écrasé par l'auto-détection tant que tu ne cliques pas ✕.`
                : `Contenu auto-détecté : "${contentTypeHint}" — restreint le routage aux modèles spécialisés pour ce type de tâche quand ils existent. Cliquer pour retirer.`
            }
            onClick={onClearContentType}
          >
            {contentTypeLocked ? "🔒" : "🧩"} {contentTypeHint} ✕
          </button>
        )}

        <div
          className={`status-pill status-pill-vllm status-${vllmTone}`}
          title={
            vllmHealth
              ? `${vllmHealth.online}/${vllmHealth.total} modèle(s) vLLM/fournisseur en ligne (GET /health/vllm)`
              : "État des modèles indisponible"
          }
        >
          <span className="status-dot" />
          {vllmHealth ? `${vllmHealth.online}/${vllmHealth.total} modèles en ligne` : "Modèles : —"}
        </div>

        <div className={`status-pill ${isOk ? "status-ok" : "status-error"}`}>
          <span className="status-dot" />
          {isOk ? "API connectée" : "API hors ligne"}
        </div>

        {/* Bouton de basculement Groq <-> vLLM (Azure), avec popover de
            confirmation ancré juste en dessous — remplace l'ancien modal
            plein écran, disproportionné pour un simple avertissement. */}
        <div className="backend-toggle-wrap">
          <button
            className={`theme-toggle-btn backend-toggle-btn backend-${backendMode}`}
            onClick={toggleBackendMode}
            disabled={switching}
            title={
              backendMode === "groq"
                ? "Mode Groq (API managée) — cliquer pour basculer sur le vrai vLLM (VM Azure)"
                : "Mode vLLM (VM Azure, 3 modèles réels) — cliquer pour revenir sur Groq"
            }
            aria-label="Basculer entre Groq et vLLM"
          >
            {switching ? "…" : backendMode === "groq" ? "⚡ Groq" : "🖥️ vLLM"}
          </button>

          {confirmModal && (
            <div className="backend-confirm-popover" role="dialog" aria-modal="true">
              <p className="backend-confirm-popover-text">
                Vérifie que le VM Azure est démarré (3 serveurs vLLM, ports
                8001-8003), sinon les prochaines requêtes échoueront.
              </p>
              <div className="backend-confirm-popover-actions">
                <button
                  className="modal-btn modal-btn-ghost"
                  onClick={() => setConfirmModal(null)}
                >
                  Annuler
                </button>
                <button
                  className="modal-btn modal-btn-primary"
                  onClick={() => {
                    const next = confirmModal;
                    setConfirmModal(null);
                    applyBackendModeSwitch(next);
                  }}
                >
                  Continuer
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Bouton de basculement du thème Clair / Sombre */}
        <button
          className="theme-toggle-btn"
          onClick={() => setIsDarkMode(!isDarkMode)}
          title={isDarkMode ? "Passer au thème clair" : "Passer au thème sombre"}
          aria-label="Basculer le thème"
        >
          {/* Icône Soleil (visible en mode clair) */}
          <svg className="sun-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <circle cx="12" cy="12" r="5" />
            <line x1="12" y1="1" x2="12" y2="3" />
            <line x1="12" y1="21" x2="12" y2="23" />
            <line x1="4.22" y1="4.22" x2="5.64" y2="5.64" />
            <line x1="18.36" y1="18.36" x2="19.78" y2="19.78" />
            <line x1="1" y1="12" x2="3" y2="12" />
            <line x1="21" y1="12" x2="23" y2="12" />
            <line x1="4.22" y1="19.78" x2="5.64" y2="18.36" />
            <line x1="18.36" y1="5.64" x2="19.78" y2="4.22" />
          </svg>
          {/* Icône Lune (visible en mode sombre) */}
          <svg className="moon-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
          </svg>
        </button>

        <button
          className="icon-btn"
          title="Rechercher (pages, objectifs, modèles)"
          aria-label="Rechercher"
          onClick={() => setPaletteOpen(true)}
        >
          <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
            <circle cx="11" cy="11" r="7" />
            <path d="M21 21l-4.3-4.3" />
          </svg>
        </button>

        <NotificationsBell onNavigate={setPage} />
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        onNavigate={setPage}
        onSetGoal={(g) => {
          setBusinessGoal(g);
        }}
      />

      {/* Modale d'erreur — remplace window.alert(). Reste un vrai modal
          bloquant, contrairement à la confirmation vLLM ci-dessus. */}
      {errorModal && (
        <div
          className="modal-backdrop"
          onClick={() => setErrorModal(null)}
          role="presentation"
        >
          <div
            className="modal-card"
            role="dialog"
            aria-modal="true"
            aria-labelledby="error-modal-title"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 id="error-modal-title" className="modal-title modal-title-error">
              Erreur
            </h3>
            <p className="modal-body">{errorModal}</p>
            <div className="modal-actions">
              <button
                className="modal-btn modal-btn-primary"
                onClick={() => setErrorModal(null)}
              >
                OK
              </button>
            </div>
          </div>
        </div>
      )}
    </header>
  );
}