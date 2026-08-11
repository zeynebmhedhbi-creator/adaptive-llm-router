"""
core/chat_context.py — Construction du contexte RAG pour le Chatbot MLOps
(POST /chat, main.py).

Choix de conception (filtrage structuré plutôt que vectorisation) :
le RAG sémantique de l'Agent Décision (core.semantic_memory) vectorise le
TEXTE des requêtes utilisateur dans ChromaDB, parce que ce texte est libre
et qu'on cherche une similarité floue. Les questions de l'administrateur au
Chatbot MLOps portent au contraire sur des FAITS déjà parfaitement
structurés en colonnes PostgreSQL (coûts, latences, verdicts, décision par
ID, fenêtre temporelle) : les vectoriser n'apporterait rien et introduirait
un risque d'imprécision (similarité approximative) là où un simple
GROUP BY / WHERE est exact et beaucoup moins cher. On filtre/agrège donc en
SQL, et on ne retombe sur le RAG sémantique persistant (Decision.
semantic_neighbors — voir core.database._ensure_decision_columns) QUE si
l'admin cite une décision précise, pour expliquer exactement quels voisins
ont influencé son routage.

Toute la logique ici est volontairement PURE / testable indépendamment de
FastAPI : `build_chat_context(db, question)` renvoie un texte prêt à être
injecté dans le prompt LLM, plus la liste des ids de décisions utilisés
(pour que /chat puisse les renvoyer comme "sources" au frontend).
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from sqlalchemy.orm import Session

from core.database import Decision

# Motifs pour repérer qu'une question cible UNE décision précise plutôt que
# des tendances agrégées (ex. "Pourquoi Llama a été choisi pour R12 ?",
# "explique la décision #12", "requête n°12").
_ID_PATTERNS = [
    re.compile(r"#\s*(\d+)"),
    re.compile(r"\bR-?\s*(\d+)\b", re.IGNORECASE),
    re.compile(r"d[ée]cision\s+(?:n[°o]\s*)?(\d+)", re.IGNORECASE),
    re.compile(r"requ[êe]te\s+(?:n[°o]\s*)?(\d+)", re.IGNORECASE),
]

DEFAULT_WINDOW_LIMIT = 60  # nb de décisions max chargées quand aucun ID/date précis n'est ciblé


def _extract_decision_id(question: str) -> int | None:
    for pattern in _ID_PATTERNS:
        match = pattern.search(question)
        if match:
            return int(match.group(1))
    return None


def _extract_date_window(question: str) -> tuple[datetime, datetime] | None:
    """Détecte "hier" / "aujourd'hui" dans la question pour restreindre la
    fenêtre temporelle (l'exemple donné : "pourquoi la facture a explosé
    hier ?"). Renvoie None si aucun mot-clé de date n'est détecté — dans ce
    cas l'appelant utilise une fenêtre par défaut (les N dernières
    décisions, toutes dates confondues)."""
    q = question.lower()
    now = datetime.now(timezone.utc)
    today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)

    if "hier" in q or "yesterday" in q:
        start = today_start - timedelta(days=1)
        return start, today_start
    if "aujourd'hui" in q or "aujourd\u2019hui" in q or "today" in q:
        return today_start, now
    return None


def _fmt_float(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "?"


def _format_row(d: Decision) -> str:
    ts = d.timestamp.strftime("%Y-%m-%d %H:%M") if d.timestamp else "?"
    return (
        f"#{d.id} [{ts}] task={d.task_type} goal={d.business_goal} "
        f"-> {d.chosen_model} (source={d.decision_source or '?'}, "
        f"score={_fmt_float(d.score, 3)}, coût=${_fmt_float(d.cost)}, "
        f"latence={_fmt_float(d.latency_ms, 0)}ms, "
        f"verdict={d.verdict or '?'})"
    )


def _format_decision_detail(d: Decision) -> str:
    lines = [
        f"Décision #{d.id} — {d.timestamp.isoformat() if d.timestamp else '?'}",
        f"  task_type      : {d.task_type}",
        f"  business_goal  : {d.business_goal}",
        f"  modèle choisi  : {d.chosen_model}",
        f"  decision_source: {d.decision_source or '?'} "
        f"(llm = raisonnement LLM, formula_fallback = repli formule, exploration = tirage epsilon-greedy)",
        f"  score formule  : {_fmt_float(d.score, 4)}",
        f"  coût           : ${_fmt_float(d.cost)}",
        f"  latence        : {_fmt_float(d.latency_ms, 0)} ms",
        f"  qualité estimée: {_fmt_float(d.quality_estimate, 3)}",
        f"  global utility score : {_fmt_float(d.global_utility_score, 3)}",
        f"  verdict        : {d.verdict or '?'}",
    ]
    if d.reasoning:
        lines.append(f"  justification donnée par l'Agent Décision : « {d.reasoning} »")

    neighbors = d.semantic_neighbors or []
    if neighbors:
        lines.append(f"  voisins sémantiques utilisés pour affiner H ({len(neighbors)}) :")
        for nb in neighbors:
            lines.append(
                f"    - {nb.get('model_name')} · similarité={_fmt_float(nb.get('similarity'), 2)} "
                f"· perf. mesurée={_fmt_float(nb.get('performance'), 2)} "
                f"· \"{str(nb.get('prompt_excerpt', ''))[:100]}\""
            )
    else:
        lines.append("  voisins sémantiques : aucun (mémoire vide à l'époque, ou pas de champ persisté).")
    return "\n".join(lines)


def _aggregate_summary(rows: list[Decision]) -> str:
    if not rows:
        return "Aucune décision trouvée sur cette période."

    n = len(rows)
    total_cost = sum(r.cost or 0.0 for r in rows)
    avg_latency = sum(r.latency_ms or 0.0 for r in rows) / n

    by_model: dict[str, dict[str, float]] = {}
    for r in rows:
        b = by_model.setdefault(r.chosen_model, {"count": 0, "cost": 0.0})
        b["count"] += 1
        b["cost"] += r.cost or 0.0

    by_goal: dict[str, int] = {}
    for r in rows:
        by_goal[r.business_goal] = by_goal.get(r.business_goal, 0) + 1

    verdict_optimal = sum(1 for r in rows if r.verdict == "optimal")

    lines = [
        f"Résumé sur {n} décision(s) "
        f"(du {rows[-1].timestamp.strftime('%Y-%m-%d %H:%M') if rows[-1].timestamp else '?'} "
        f"au {rows[0].timestamp.strftime('%Y-%m-%d %H:%M') if rows[0].timestamp else '?'}) :",
        f"  - coût total     : ${total_cost:.4f}",
        f"  - latence moyenne: {avg_latency:.0f} ms",
        f"  - verdict optimal: {verdict_optimal}/{n} ({100 * verdict_optimal / n:.0f}%)",
        "  - répartition par objectif métier : "
        + ", ".join(f"{goal}={count}" for goal, count in sorted(by_goal.items(), key=lambda kv: -kv[1])),
        "  - répartition par modèle choisi :",
    ]
    for model, stats in sorted(by_model.items(), key=lambda kv: -kv[1]["cost"]):
        lines.append(
            f"      {model} : {int(stats['count'])} requête(s), "
            f"coût cumulé ${stats['cost']:.4f}, "
            f"coût moyen ${stats['cost'] / stats['count']:.4f}"
        )
    return "\n".join(lines)


def build_chat_context(db: Session, question: str) -> tuple[str, list[int]]:
    """Construit le bloc de contexte textuel injecté dans le prompt du
    Chatbot MLOps, à partir de la table `decisions` (Experience Memory).

    Renvoie (context_text, decision_ids_utilisés) — les ids sont renvoyés
    au frontend comme "sources" pour que l'admin puisse cliquer et vérifier
    (traçabilité, pas de réponse "boîte noire" même côté chatbot).
    """
    decision_id = _extract_decision_id(question)
    if decision_id is not None:
        row = db.query(Decision).filter(Decision.id == decision_id).first()
        if row is None:
            return (
                f"Aucune décision #{decision_id} trouvée dans la table `decisions`. "
                "Dis à l'utilisateur que cet identifiant n'existe pas et propose-lui "
                "de vérifier le numéro dans la page Logs.",
                [],
            )
        return _format_decision_detail(row), [row.id]

    window = _extract_date_window(question)
    query = db.query(Decision).order_by(Decision.timestamp.desc())
    if window is not None:
        start, end = window
        query = query.filter(Decision.timestamp >= start, Decision.timestamp < end)
        rows = query.all()
    else:
        rows = query.limit(DEFAULT_WINDOW_LIMIT).all()

    if not rows:
        return (
            "Aucune décision trouvée pour la période demandée dans la table `decisions`.",
            [],
        )

    summary = _aggregate_summary(rows)
    # On ne détaille QUE les décisions les plus significatives (coût le plus
    # élevé) en plus du résumé agrégé, pour ne pas noyer le LLM (et le
    # budget de tokens) avec des dizaines de lignes brutes redondantes.
    top_detail_rows = sorted(rows, key=lambda r: r.cost or 0.0, reverse=True)[:8]
    detail_lines = "\n".join(_format_row(r) for r in top_detail_rows)

    context = (
        f"{summary}\n\n"
        f"Décisions les plus coûteuses de la période (max 8, pour référence précise) :\n"
        f"{detail_lines}"
    )
    return context, [r.id for r in rows]
