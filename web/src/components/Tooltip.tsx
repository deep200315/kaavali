import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";

interface Tip {
  x: number; // viewport coordinates of the anchor point
  y: number;
  content: ReactNode;
}

/**
 * One tooltip per chart, shown on pointer move or keyboard focus of a mark.
 * Fixed-positioned so scroll containers never clip it; kept inside the viewport.
 */
export function useTooltip() {
  const [tip, setTip] = useState<Tip | null>(null);

  const showAt = useCallback((x: number, y: number, content: ReactNode) => setTip({ x, y, content }), []);
  const showFor = useCallback((el: Element, content: ReactNode) => {
    const r = el.getBoundingClientRect();
    setTip({ x: r.left + r.width / 2, y: r.top, content });
  }, []);
  const hide = useCallback(() => setTip(null), []);

  useEffect(() => {
    if (!tip) return;
    window.addEventListener("scroll", hide, { capture: true, passive: true });
    return () => window.removeEventListener("scroll", hide, { capture: true });
  }, [tip, hide]);

  const node = tip ? <TooltipBox tip={tip} /> : null;
  return { showAt, showFor, hide, node };
}

function TooltipBox({ tip }: { tip: Tip }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const { width, height } = el.getBoundingClientRect();
    const gap = 10;
    const left = Math.min(Math.max(8, tip.x - width / 2), window.innerWidth - width - 8);
    const above = tip.y - height - gap;
    el.style.left = `${left}px`;
    el.style.top = `${above >= 8 ? above : tip.y + 24}px`;
    el.style.visibility = "visible";
  }, [tip]);
  return (
    <div ref={ref} className="tooltip" role="presentation" style={{ visibility: "hidden" }}>
      {tip.content}
    </div>
  );
}
