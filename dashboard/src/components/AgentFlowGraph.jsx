import React, { useMemo, useState } from "react";
import ReactFlow, { Background, MarkerType, Position } from "reactflow";
import "reactflow/dist/style.css";

/**
 * AgentFlowGraph — visualise en direct le graphe LangGraph des 6 agents
 * (agents/graph.py) : Analyse -> Décision -> Exécution -> Monitoring ->
 * Evaluation -> Adaptation.
 *
 * `decision` (optionnel) : soit une ligne de GET /decisions (historique,
 * pas de trace RAG persistée), soit — cas le plus riche — la réponse brute
 * de POST /route (result du Dashboard), qui contient en plus
 * `semantic_history_used` ({model_name: score}) et `semantic_neighbors`
 * (liste de SemanticNeighborOut : prompt_excerpt, model_name, performance,
 * similarity, task_type, business_goal). Quand ces deux champs sont
 * présents et non vides, le nœud "2 · Décision" devient cliquable et ouvre
 * le panneau d'explicabilité RAG sémantique en dessous du graphe.
 */
const AGENT_DEFS = [
  { id: "analyse", label: "1 · Analyse", desc: "Détecte le type de tâche" },
  { id: "decision", label: "2 · Décision", desc: "Calcule le score, choisit le LLM" },
  { id: "execution", label: "3 · Exécution", desc: "Appelle le modèle via vLLM" },
  { id: "monitoring", label: "4 · Monitoring", desc: "Mesure latence / coût / qualité" },
  { id: "evaluation", label: "5 · Évaluation", desc: "Global Utility Score, verdict" },
  { id: "adaptation", label: "6 · Adaptation", desc: "Met à jour l'EMA + la RAG sémantique" },
];

const SOURCE_COLOR = {
  llm: "#2DE2FF",
  formula_fallback: "#FFB020",
  exploration: "#A742FF",
};

function AgentNode({ def, decision, hasSemanticTrace }) {
  let extra = null;
  let qualityBadge = null;
  if (decision) {
    if (def.id === "analyse") extra = decision.task_type;
    if (def.id === "decision") extra = decision.chosen_model;
    if (def.id === "execution") extra = `${decision.latency_ms?.toFixed(0)} ms`;
    if (def.id === "monitoring") {
      extra = `$${(decision.cost ?? decision.estimated_cost)?.toFixed?.(4)}`;
      if (decision.quality_source) {
        qualityBadge = decision.quality_source === "llm_judge" ? "🧑‍⚖️ LLM Judge" : "📏 Proxy longueur";
      }
    }
    if (def.id === "evaluation") extra = decision.verdict;
    if (def.id === "adaptation") extra = "EMA + RAG mises à jour";
  }
  const clickable = def.id === "decision" && hasSemanticTrace;
  return (
    <div className={`agent-node${clickable ? " agent-node-clickable" : ""}`}>
      <div className="agent-node-title">
        {def.label}
        {clickable && <span className="agent-node-rag-badge">🔍 RAG</span>}
      </div>
      <div className="agent-node-desc">{def.desc}</div>
      {extra && <div className="agent-node-extra">{extra}</div>}
      {qualityBadge && (
        <div className="agent-node-extra" style={{ fontSize: 10.5, opacity: 0.85 }}>
          {qualityBadge}
        </div>
      )}
      {clickable && <div className="agent-node-hint">Cliquer pour voir les voisins</div>}
    </div>
  );
}

function SimilarityBar({ value }) {
  return (
    <div className="bar-track" style={{ height: 5 }}>
      <div className="bar-fill" style={{ width: `${Math.round(value * 100)}%`, background: "var(--cyan)" }} />
    </div>
  );
}

function SemanticTracePanel({ decision, onClose }) {
  const neighbors = decision.semantic_neighbors || [];
  const scores = decision.semantic_history_used || {};

  return (
    <div className="semantic-trace-panel">
      <div className="semantic-trace-header">
        <div>
          <p className="card-title" style={{ fontSize: 14 }}>
            Explicabilité RAG sémantique — H affiné pour cette requête
          </p>
          <p className="card-subtitle">
            {neighbors.length} voisin(s) le(s) plus proche(s) trouvé(s) dans EXPERIENCE_MEMORY
            (ChromaDB), tous task_type confondus.
          </p>
        </div>
        {onClose && (
          <button className="modal-close" onClick={onClose}>
            ✕
          </button>
        )}
      </div>

      {Object.keys(scores).length > 0 && (
        <div className="semantic-trace-scores">
          {Object.entries(scores).map(([model, score]) => (
            <div key={model} className="weight-bar-row">
              <span className="weight-bar-label">{model}</span>
              <SimilarityBar value={score} />
              <span className="weight-bar-pct">{Math.round(score * 100)}%</span>
            </div>
          ))}
          <p className="text-dim" style={{ fontSize: 11.5, marginTop: 4 }}>
            H_sémantique par modèle — mélangé à 60% avec l'EMA classique pour produire le H
            final utilisé dans le score.
          </p>
        </div>
      )}

      {neighbors.length === 0 && (
        <div className="empty-state">
          Aucun voisin sémantique pertinent pour cette requête (mémoire encore vide ou trop
          différente de l'historique) — le système est retombé sur l'EMA classique par
          (modèle, task_type).
        </div>
      )}

      {neighbors.map((nb, i) => (
        <div key={i} className="semantic-neighbor-row">
          <div className="semantic-neighbor-head">
            <span style={{ fontWeight: 600 }}>{nb.model_name}</span>
            <span className="badge badge-online">{Math.round(nb.similarity * 100)}% similaire</span>
            <span className="text-dim" style={{ fontSize: 11.5 }}>
              perf. mesurée : {nb.performance?.toFixed?.(2) ?? nb.performance}
            </span>
          </div>
          <p className="semantic-neighbor-prompt">« {nb.prompt_excerpt} »</p>
          <p className="text-dim" style={{ fontSize: 11, margin: 0 }}>
            task_type: {nb.task_type} · objectif à l'époque : {nb.business_goal}
          </p>
        </div>
      ))}
    </div>
  );
}

export default function AgentFlowGraph({ decision, height = 190 }) {
  const [showTrace, setShowTrace] = useState(false);

  const hasSemanticTrace = Boolean(
    decision && (decision.semantic_neighbors?.length || Object.keys(decision.semantic_history_used || {}).length)
  );

  const { nodes, edges } = useMemo(() => {
    const spacingX = 190;
    const nodes = AGENT_DEFS.map((def, i) => ({
      id: def.id,
      position: { x: i * spacingX, y: 0 },
      data: { label: <AgentNode def={def} decision={decision} hasSemanticTrace={hasSemanticTrace} /> },
      sourcePosition: Position.Right,
      targetPosition: Position.Left,
      style: {
        background: "transparent",
        border: "none",
        padding: 0,
        width: 168,
      },
    }));

    const edgeColor = decision ? SOURCE_COLOR[decision.decision_source] || "#2DE2FF" : "rgba(255,255,255,0.18)";

    const edges = [];
    for (let i = 0; i < AGENT_DEFS.length - 1; i++) {
      const highlightThis = decision && AGENT_DEFS[i].id === "decision";
      edges.push({
        id: `${AGENT_DEFS[i].id}-${AGENT_DEFS[i + 1].id}`,
        source: AGENT_DEFS[i].id,
        target: AGENT_DEFS[i + 1].id,
        animated: Boolean(decision),
        style: { stroke: highlightThis ? edgeColor : decision ? "rgba(45, 226, 255,0.35)" : "rgba(255,255,255,0.18)", strokeWidth: highlightThis ? 2.5 : 1.5 },
        markerEnd: { type: MarkerType.ArrowClosed, color: highlightThis ? edgeColor : "rgba(255,255,255,0.3)" },
      });
    }
    return { nodes, edges };
  }, [decision, hasSemanticTrace]);

  function handleNodeClick(_evt, node) {
    if (node.id === "decision" && hasSemanticTrace) {
      setShowTrace((v) => !v);
    }
  }

  return (
    <div>
      <div className={`agent-flow-wrap${hasSemanticTrace ? " agent-flow-wrap-interactive" : ""}`} style={{ height }}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          fitView
          fitViewOptions={{ padding: 0.25 }}
          nodesDraggable={false}
          nodesConnectable={false}
          elementsSelectable={false}
          zoomOnScroll={false}
          panOnDrag={false}
          onNodeClick={handleNodeClick}
          proOptions={{ hideAttribution: true }}
        >
          <Background color="rgba(255,255,255,0.06)" gap={18} />
        </ReactFlow>
      </div>

      {showTrace && hasSemanticTrace && (
        <SemanticTracePanel decision={decision} onClose={() => setShowTrace(false)} />
      )}
    </div>
  );
}