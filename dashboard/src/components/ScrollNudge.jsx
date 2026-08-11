import React, { useCallback, useEffect, useState } from "react";

/**
 * ScrollNudge — petite pastille flottante avec deux flèches (⇧/⇩ ou ⇦/⇩)
 * posée sur un conteneur scrollable, pour signaler "il y a plus de contenu"
 * et permettre de défiler d'un clic (carrousel de modèles, tableaux de
 * décisions, grille du Model Registry, etc.).
 *
 * - orientation="horizontal" -> flèches gauche/droite, pastille en bas au
 *   centre du conteneur (pour un carrousel comme .dash-carousel).
 * - orientation="vertical" (défaut) -> flèches haut/bas, pastille collée au
 *   bord droit du conteneur (pour une liste/tableau qui déborde en hauteur).
 *
 * Se cache automatiquement si le contenu ne déborde pas, et désactive
 * (visuellement + au clic) la flèche qui ne mène nulle part.
 */
export default function ScrollNudge({ targetRef, orientation = "vertical", step, deps = [] }) {
  const [state, setState] = useState({ visible: false, canPrev: false, canNext: false });

  const measure = useCallback(() => {
    const el = targetRef.current;
    if (!el) return;
    if (orientation === "horizontal") {
      const overflow = el.scrollWidth - el.clientWidth;
      setState({
        visible: overflow > 4,
        canPrev: el.scrollLeft > 4,
        canNext: el.scrollLeft < overflow - 4,
      });
    } else {
      const overflow = el.scrollHeight - el.clientHeight;
      setState({
        visible: overflow > 4,
        canPrev: el.scrollTop > 4,
        canNext: el.scrollTop < overflow - 4,
      });
    }
  }, [targetRef, orientation]);

  useEffect(() => {
    const el = targetRef.current;
    if (!el) return;
    measure();
    el.addEventListener("scroll", measure, { passive: true });
    window.addEventListener("resize", measure);
    // Le contenu (ex. la liste de modèles) arrive souvent après le mount
    // (fetch async) : on remesure une fois les données prêtes.
    const raf = requestAnimationFrame(measure);
    return () => {
      el.removeEventListener("scroll", measure);
      window.removeEventListener("resize", measure);
      cancelAnimationFrame(raf);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [measure, ...deps]);

  function go(dir) {
    const el = targetRef.current;
    if (!el) return;
    const amount = step || (orientation === "horizontal" ? el.clientWidth * 0.7 : el.clientHeight * 0.6);
    el.scrollBy(
      orientation === "horizontal" ? { left: dir * amount, behavior: "smooth" } : { top: dir * amount, behavior: "smooth" }
    );
  }

  if (!state.visible) return null;

  const Icon = ({ dir }) => {
    // dir -1 = haut/gauche, +1 = bas/droite
    const rotations = {
      "vertical--1": "M6 15l6-6 6 6",
      "vertical-1": "M6 9l6 6 6-6",
      "horizontal--1": "M15 6l-6 6 6 6",
      "horizontal-1": "M9 6l6 6-6 6",
    };
    return (
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" strokeLinejoin="round">
        <path d={rotations[`${orientation}-${dir}`]} />
      </svg>
    );
  };

  return (
    <div className={`scroll-nudge scroll-nudge-${orientation}`}>
      <button
        type="button"
        className="scroll-nudge-btn"
        disabled={!state.canPrev}
        onClick={() => go(-1)}
        title={orientation === "horizontal" ? "Défiler vers la gauche" : "Défiler vers le haut"}
      >
        <Icon dir={-1} />
      </button>
      <button
        type="button"
        className="scroll-nudge-btn"
        disabled={!state.canNext}
        onClick={() => go(1)}
        title={orientation === "horizontal" ? "Défiler vers la droite" : "Défiler vers le bas"}
      >
        <Icon dir={1} />
      </button>
    </div>
  );
}