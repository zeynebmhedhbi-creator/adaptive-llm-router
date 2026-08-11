import React from "react";
import {
  Bar,
  BarChart,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// Sous-métriques (Q/L/C/G/H) affichées dans le tooltip au survol d'une
// barre, pour garder l'explicabilité qu'apportait l'ancien radar — sans le
// problème de lisibilité quand il y a beaucoup de modèles candidats.
const SUBSCORES = [
  { key: "quality", label: "Qualité" },
  { key: "latency", label: "Latence" },
  { key: "cost", label: "Coût" },
  { key: "gpu_load", label: "Charge GPU" },
  { key: "history", label: "Historique" },
];

// Palette Talan (Wasabi #8F9424, cf. charte graphique) déclinée en pastel
// pour rester discret sur le dashboard.
const CHOSEN_COLOR = "#B7BC6E"; // Wasabi éclairci, modèle choisi
const OTHER_COLOR = "#E9EAD8"; // Wasabi très pâle, autres candidats

function CustomTooltip({ active, payload }) {
  if (!active || !payload || !payload.length) return null;
  const row = payload[0].payload;
  return (
    <div className="radar-tooltip">
      <p className="radar-tooltip-title">
        {row.model_name}
        {row.isChosen && <span className="text-dim" style={{ fontSize: 11 }}> — modèle choisi</span>}
      </p>
      <p className="radar-tooltip-row" style={{ color: CHOSEN_COLOR, fontWeight: 600 }}>
        Score final : <span className="mono">{row.score?.toFixed(4)}</span>
      </p>
      {SUBSCORES.map(({ key, label }) => (
        <p key={key} className="radar-tooltip-row">
          {label} :{" "}
          <span className="mono">
            {key === "latency"
              ? `${Math.round(row.latency ?? 0)} ms`
              : `${Math.round((row[key] ?? 0) * 100)}%`}
          </span>
        </p>
      ))}
    </div>
  );
}

export default function MetricsCharts({ lastResult }) {
  if (!lastResult || !lastResult.scores || lastResult.scores.length === 0) {
    return null;
  }

  // Top 6 candidats triés par score final décroissant — au-delà, ça n'aide
  // plus le client à comprendre la décision, ça noie juste le signal.
  const data = [...lastResult.scores]
    .sort((a, b) => (b.score ?? 0) - (a.score ?? 0))
    .slice(0, 6)
    .map((s) => ({ ...s, isChosen: s.model_name === lastResult.chosen_model }));

  const height = Math.max(220, data.length * 52);

  return (
    <div className="card glow-border" style={{ marginTop: 18 }}>
      <div className="card-header">
        <div>
          <p className="card-title">Classement des modèles candidats</p>
          <p className="card-subtitle">
            Score final pour la dernière requête (top {data.length}) — survolez une barre pour
            le détail Qualité / Latence / Coût / Charge GPU / Historique
          </p>
        </div>
      </div>
      <ResponsiveContainer width="100%" height={height}>
        <BarChart data={data} layout="vertical" margin={{ top: 4, right: 24, left: 4, bottom: 4 }}>
          <XAxis
            type="number"
            domain={[(min) => Math.min(0, min), (max) => Math.max(0, max)]}
            tick={{ fill: "var(--text-dim)", fontSize: 11 }}
          />
          <YAxis
            type="category"
            dataKey="model_name"
            width={170}
            tick={{ fill: "var(--text-dim)", fontSize: 12 }}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: "rgba(0,0,0,0.04)" }} />
          <ReferenceLine x={0} stroke="rgba(0,0,0,0.25)" />
          <Bar dataKey="score" radius={4} barSize={22}>
            {data.map((entry) => (
              <Cell
                key={entry.model_name}
                fill={entry.isChosen ? CHOSEN_COLOR : OTHER_COLOR}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}