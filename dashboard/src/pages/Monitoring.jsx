import React, { useEffect, useState } from "react";
import { API_BASE } from "../api.js";

// URL du dashboard Grafana pré-provisionné (monitoring/grafana/dashboards/routing_dashboard.json,
// uid: "routing"). Surchargeable via VITE_GRAFANA_BASE si Grafana tourne ailleurs qu'en local.
const GRAFANA_BASE = import.meta.env.VITE_GRAFANA_BASE || "http://localhost:3001";
const GRAFANA_DASHBOARD_URL = `${GRAFANA_BASE}/d/routing/routage-adaptatif-vllm?orgId=1&kiosk&refresh=5s`;

// Pinge Grafana pour distinguer "pas encore lancé" de "en cours de chargement",
// et afficher un message utile plutôt qu'un iframe cassé silencieux.
function useGrafanaStatus() {
  const [status, setStatus] = useState("checking"); // checking | up | down

  useEffect(() => {
    let cancelled = false;
    fetch(`${GRAFANA_BASE}/api/health`, { mode: "no-cors" })
      .then(() => !cancelled && setStatus("up"))
      .catch(() => !cancelled && setStatus("down"));
    return () => {
      cancelled = true;
    };
  }, []);

  return status;
}

export default function Monitoring() {
  const status = useGrafanaStatus();

  return (
    <div>
      <div className="card" style={{ padding: 0, overflow: "hidden", marginBottom: 18 }}>
        {status === "down" ? (
          <div style={{ padding: 24 }}>
            <p className="card-title" style={{ marginBottom: 6 }}>Grafana n'est pas accessible</p>
            <p className="text-dim" style={{ fontSize: 12.5, marginBottom: 12 }}>
              Lance la stack de monitoring, puis recharge cette page :
            </p>
            <code className="setup-wizard-code">docker compose -f monitoring/docker-compose.yml up -d</code>
            <p className="text-dim" style={{ fontSize: 12, marginTop: 14, marginBottom: 0 }}>
              En attendant, les métriques brutes Prometheus de l'API restent consultables sur{" "}
              <a href={`${API_BASE}/metrics`} target="_blank" rel="noreferrer">
                {API_BASE}/metrics
              </a>
              .
            </p>
          </div>
        ) : (
          <iframe
            title="Grafana — Routage adaptatif vLLM"
            src={GRAFANA_DASHBOARD_URL}
            style={{ width: "100%", height: "calc(100vh - 220px)", minHeight: 640, border: "none" }}
          />
        )}
      </div>
    </div>
  );
}