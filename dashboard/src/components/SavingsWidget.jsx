import React, { useEffect, useState } from "react";
import { getSavings } from "../api.js";

export default function SavingsWidget() {
  const [savings, setSavings] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    // Appelle la vraie route /savings de ton backend (idée F)
    getSavings()
      .then(setSavings)
      .catch(console.error)
      .finally(() => setLoading(false));
  }, []);

  if (loading || !savings) return null;

  return (
    <div 
      className="card glow-border" 
      style={{ 
        background: "rgba(61, 220, 132, 0.05)", 
        borderColor: "rgba(61, 220, 132, 0.4)" 
      }}
    >
      <div className="card-header" style={{ marginBottom: 8 }}>
        <div>
          <p className="card-title" style={{ color: "var(--success)" }}>
            💰 Économies générées
          </p>
          <p className="card-subtitle">
            vs. 100% routé sur le modèle premium ({savings.premium_model || "le plus cher"})
          </p>
        </div>
      </div>
      
      <div style={{ display: "flex", alignItems: "baseline", gap: 12, marginTop: 12 }}>
        <span style={{ fontFamily: "var(--font-mono)", fontSize: 32, fontWeight: 700, color: "var(--text)" }}>
          ${savings.amount_saved?.toFixed(2) || "0.00"}
        </span>
        <span className="badge badge-online" style={{ fontSize: 13 }}>
          - {savings.percentage_saved || 0}% de coûts
        </span>
      </div>
    </div>
  );
}