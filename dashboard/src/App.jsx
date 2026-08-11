import React, { useEffect, useState } from "react";
import Sidebar from "./components/Sidebar.jsx";
import Topbar from "./components/Topbar.jsx";
import ChatPanel from "./components/ChatPanel.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import ModelRegistry from "./pages/ModelRegistry.jsx";
import Policies from "./pages/Policies.jsx";
import Logs from "./pages/Logs.jsx";
import Monitoring from "./pages/Monitoring.jsx";
import Settings from "./pages/Settings.jsx";
import { getHealth, getVllmHealth } from "./api.js";
import Arena from "./pages/Arena.jsx";

export default function App() {
  const [page, setPage] = useState("dashboard");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(true);
  const [businessGoal, setBusinessGoal] = useState("balanced");
  const [customWeights, setCustomWeights] = useState(null);
  const [contentTypeHint, setContentTypeHint] = useState(null);
  // True quand le content_type a été FORCÉ manuellement (sélecteur Topbar),
  // par opposition à auto-détecté par l'Objective Parser (Omnibar,
  // Policies, ou la redétection automatique du Dashboard à chaque test).
  // Tant qu'il est verrouillé, aucune redétection automatique ne doit
  // l'écraser silencieusement — sinon un choix manuel explicite disparaît
  // dès le test suivant, ce qui n'a pas de sens du point de vue de
  // l'utilisateur.
  const [contentTypeLocked, setContentTypeLocked] = useState(false);
  const [health, setHealth] = useState(null);
  const [vllmHealth, setVllmHealth] = useState(null);
  const [focusDecisionId, setFocusDecisionId] = useState(null);

  useEffect(() => {
    async function checkHealth() {
      try {
        setHealth(await getHealth());
      } catch {
        setHealth({ status: "error", vllm_models_available: [] });
      }
    }
    checkHealth();
    const t = setInterval(checkHealth, 15000);
    return () => clearInterval(t);
  }, []);

  // Amélioration : état de santé PAR MODÈLE (GET /health/vllm, lecture
  // seule et légère), affiché en direct dans la Topbar ("2/3 modèles en
  // ligne") — distinct de `health` ci-dessus qui ne dit que si l'API
  // elle-même répond, pas si les modèles derrière elle sont joignables.
  useEffect(() => {
    async function checkVllmHealth() {
      try {
        setVllmHealth(await getVllmHealth());
      } catch {
        setVllmHealth(null);
      }
    }
    checkVllmHealth();
    const t = setInterval(checkVllmHealth, 15000);
    return () => clearInterval(t);
  }, []);

  // Appelé par l'Omnibar après /parse-objective : applique à la fois le
  // preset (business_goal), les poids continus précis s'ils sont détectés
  // (piste bonus "optimiser le coût à 90%"), ET le contenu détecté ("code",
  // etc.) — ce dernier sert à l'Agent Analyse pour restreindre les
  // candidats aux modèles spécialisés (voir filter_specialized_candidates).
  function applyObjective({ businessGoal: goal, customWeights: weights, contentType }) {
    setBusinessGoal(goal);
    setCustomWeights(weights);
    setContentTypeHint(contentType || null);
    setContentTypeLocked(false);
  }

  // Appelé par une puce source du ChatPanel (ex. "#12") : bascule sur la
  // page Logs et ouvre directement la trace de cette décision.
  function navigateToDecision(id) {
    setPage("logs");
    setFocusDecisionId(id);
  }

  return (
    <div className={`app-shell ${sidebarCollapsed ? "sidebar-is-collapsed" : ""}`}>
      <Sidebar page={page} setPage={setPage} collapsed={sidebarCollapsed} />
      <div className="main-area">
        <Topbar
          page={page}
          setPage={setPage}
          sidebarCollapsed={sidebarCollapsed}
          onToggleSidebar={() => setSidebarCollapsed((v) => !v)}
          businessGoal={businessGoal}
          setBusinessGoal={(g) => {
            setBusinessGoal(g);
            setCustomWeights(null);
          }}
          contentTypeHint={contentTypeHint}
          setContentTypeHint={(v) => {
            setContentTypeHint(v);
            setContentTypeLocked(v != null);
          }}
          contentTypeLocked={contentTypeLocked}
          onClearContentType={() => {
            setContentTypeHint(null);
            setContentTypeLocked(false);
          }}
          health={health}
          vllmHealth={vllmHealth}
          onApplyObjective={applyObjective}
          customWeights={customWeights}
        />
        <div className="content">
          {page === "dashboard" && (
            <Dashboard
              businessGoal={businessGoal}
              setBusinessGoal={(g) => {
                setBusinessGoal(g);
                setCustomWeights(null);
              }}
              customWeights={customWeights}
              contentTypeHint={contentTypeHint}
              setContentTypeHint={setContentTypeHint}
              contentTypeLocked={contentTypeLocked}
              setPage={setPage}
            />
          )}
          {page === "models" && <ModelRegistry />}
          {page === "policies" && (
            <Policies
              businessGoal={businessGoal}
              setBusinessGoal={setBusinessGoal}
              contentTypeHint={contentTypeHint}
              setContentTypeHint={setContentTypeHint}
            />
          )}
          
          {/* LIGNE AJOUTÉE POUR AFFICHER L'ARENA */}
          {page === "arena" && <Arena />}
          
          {page === "logs" && (
            <Logs
              focusDecisionId={focusDecisionId}
              onFocusHandled={() => setFocusDecisionId(null)}
            />
          )}
          {page === "monitoring" && <Monitoring />}
          {page === "settings" && <Settings health={health} />}
        </div>
      </div>
      <ChatPanel onNavigateToDecision={navigateToDecision} />
    </div>
  );
}