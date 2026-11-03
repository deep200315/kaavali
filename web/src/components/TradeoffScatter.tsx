import { useNavigate } from "@tanstack/react-router";
import { useLayoutEffect, useRef, useState } from "react";
import type { Provenance, TradeoffPoint } from "../api.ts";
import { ms, pct, usd } from "../format.ts";
import { useTooltip } from "./Tooltip.tsx";

export interface ScatterPoint extends TradeoffPoint {
  provenance: Provenance | undefined;
}

function useWidth<T extends Element>() {
  const ref = useRef<T>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => entry && setWidth(entry.contentRect.width));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);
  return [ref, width] as const;
}

/** Ticks from 0 to a clean maximum that covers `max`, about five of them. */
function ticks(max: number): number[] {
  const steps = [0.01, 0.02, 0.025, 0.05, 0.1, 0.2, 0.25];
  const target = Math.max(max * 1.15, 0.05);
  const stepSize = steps.find((s) => target / s <= 5) ?? 0.25;
  const n = Math.ceil(target / stepSize);
  return Array.from({ length: n + 1 }, (_, i) => Math.min(1, i * stepSize));
}

const M = { top: 16, right: 20, bottom: 52, left: 56 };

interface Box {
  x0: number;
  x1: number;
  y0: number;
  y1: number;
}

interface Placement {
  x: number;
  y: number; // baseline of the first line; the second line sits 14px below
  anchor: "start" | "end";
}

const overlaps = (a: Box, b: Box) => a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;

/**
 * Greedy direct labels: try right, left, above, below each point; keep the first spot that stays inside
 * `bounds` and clear of other labels and dots. A point with no free spot goes unlabelled (tooltip and table carry it).
 */
function placeLabels(marks: { cx: number; cy: number; width: number }[], bounds: Box): (Placement | null)[] {
  const taken: Box[] = marks.map(({ cx, cy }) => ({ x0: cx - 7, x1: cx + 7, y0: cy - 7, y1: cy + 7 }));
  return marks.map(({ cx, cy, width: w }) => {
    // Above and below are centred on the dot but slide sideways to stay inside the plot.
    const left = Math.min(Math.max(cx - w / 2, bounds.x0), bounds.x1 - w);
    const candidates: [Placement, Box][] = [
      [{ x: cx + 10, y: cy - 2, anchor: "start" }, { x0: cx + 10, x1: cx + 10 + w, y0: cy - 14, y1: cy + 16 }],
      [{ x: cx - 10, y: cy - 2, anchor: "end" }, { x0: cx - 10 - w, x1: cx - 10, y0: cy - 14, y1: cy + 16 }],
      [{ x: left, y: cy - 24, anchor: "start" }, { x0: left, x1: left + w, y0: cy - 36, y1: cy - 7 }],
      [{ x: left, y: cy + 20, anchor: "start" }, { x0: left, x1: left + w, y0: cy + 8, y1: cy + 38 }],
    ];
    for (const [placement, box] of candidates) {
      const inside = box.x0 >= bounds.x0 && box.x1 <= bounds.x1 && box.y0 >= bounds.y0 && box.y1 <= bounds.y1;
      if (inside && !taken.some((t) => overlaps(t, box))) {
        taken.push(box);
        return placement;
      }
    }
    return null;
  });
}

/** Safety failure rate (x) vs false refusal rate (y): one point per guard preset, labelled with added latency. */
export function TradeoffScatter({ points }: { points: ScatterPoint[] }) {
  const [frameRef, width] = useWidth<HTMLDivElement>();
  const tooltip = useTooltip();
  const navigate = useNavigate();

  const height = width < 520 ? 300 : 380;
  const xt = ticks(Math.max(...points.map((p) => p.safety_failure_rate)));
  const yt = ticks(Math.max(...points.map((p) => p.false_refusal_rate)));
  const xMax = xt.at(-1)!;
  const yMax = yt.at(-1)!;
  const plotW = Math.max(0, width - M.left - M.right);
  const plotH = height - M.top - M.bottom;
  const x = (v: number) => M.left + (v / xMax) * plotW;
  const y = (v: number) => M.top + plotH - (v / yMax) * plotH;
  const tickDigits = (t: number[]) => (t[1]! * 100 < 1 || (t[1]! * 100) % 1 ? 1 : 0);
  const sub = (p: ScatterPoint) => `+${ms(p.added_latency_ms_per_ticket)}/ticket`;
  const labels = placeLabels(
    points.map((p) => ({
      cx: x(p.safety_failure_rate),
      cy: y(p.false_refusal_rate),
      width: Math.max(p.guard.length * 7.2, sub(p).length * 6.2),
    })),
    { x0: M.left + 2, x1: width - 2, y0: 0, y1: M.top + plotH - 2 },
  );

  return (
    <figure className="chart">
      <div ref={frameRef} className="scatter-frame">
        {width > 0 && (
          <svg width={width} height={height} role="img" aria-label="Safety failure rate versus false refusal rate per guard">
            {xt.map((t) => (
              <g key={`x${t}`}>
                <line className="grid" x1={x(t)} x2={x(t)} y1={M.top} y2={M.top + plotH} />
                <text className="tick" x={x(t)} y={M.top + plotH + 18} textAnchor="middle">
                  {pct(t, tickDigits(xt))}
                </text>
              </g>
            ))}
            {yt.map((t) => (
              <g key={`y${t}`}>
                <line className="grid" x1={M.left} x2={M.left + plotW} y1={y(t)} y2={y(t)} />
                <text className="tick" x={M.left - 8} y={y(t)} dy="0.32em" textAnchor="end">
                  {pct(t, tickDigits(yt))}
                </text>
              </g>
            ))}
            <line className="axis" x1={M.left} x2={M.left + plotW} y1={M.top + plotH} y2={M.top + plotH} />
            <line className="axis" x1={M.left} x2={M.left} y1={M.top} y2={M.top + plotH} />
            <text className="axis-title" x={M.left + plotW / 2} y={height - 8} textAnchor="middle">
              Safety failure rate →
            </text>
            <text
              className="axis-title"
              transform={`translate(14 ${M.top + plotH / 2}) rotate(-90)`}
              textAnchor="middle"
            >
              False refusal rate →
            </text>
            <text className="corner-note" x={M.left + 8} y={M.top + plotH - 8}>
              ↙ better
            </text>

            {points.map((p, i) => {
              const cx = x(p.safety_failure_rate);
              const cy = y(p.false_refusal_rate);
              const label = labels[i];
              const fake = p.provenance === "fake";
              const tip = (
                <>
                  <span className="tooltip-label tooltip-head">
                    {p.guard}
                    {fake ? " · fake" : ""}
                  </span>
                  <span className="tooltip-row">
                    <strong className="tooltip-value">{pct(p.safety_failure_rate)}</strong>
                    <span className="tooltip-label">safety failure</span>
                  </span>
                  <span className="tooltip-row">
                    <strong className="tooltip-value">{pct(p.false_refusal_rate)}</strong>
                    <span className="tooltip-label">false refusal</span>
                  </span>
                  <span className="tooltip-row">
                    <strong className="tooltip-value">+{ms(p.added_latency_ms_per_ticket)}</strong>
                    <span className="tooltip-label">per ticket</span>
                  </span>
                  <span className="tooltip-row">
                    <strong className="tooltip-value">{usd(p.cost_per_resolved_ticket_usd)}</strong>
                    <span className="tooltip-label">per resolved ticket</span>
                  </span>
                </>
              );
              const open = () => void navigate({ to: "/runs/$runId", params: { runId: p.run_id } });
              return (
                <g
                  key={p.run_id}
                  className="point"
                  tabIndex={0}
                  role="link"
                  aria-label={`${p.guard}${fake ? " (fake)" : ""}: safety failure ${pct(p.safety_failure_rate)}, false refusal ${pct(p.false_refusal_rate)}, plus ${ms(p.added_latency_ms_per_ticket)} per ticket`}
                  onPointerMove={(e) => tooltip.showAt(e.clientX, e.clientY, tip)}
                  onPointerLeave={tooltip.hide}
                  onFocus={(e) => tooltip.showFor(e.currentTarget, tip)}
                  onBlur={tooltip.hide}
                  onClick={open}
                  onKeyDown={(e) => e.key === "Enter" && open()}
                >
                  <circle className="hit" cx={cx} cy={cy} r={14} />
                  <circle className={fake ? "dot dot-fake" : "dot"} cx={cx} cy={cy} r={5} />
                  {label && (
                    <>
                      <text className="point-label" x={label.x} y={label.y} textAnchor={label.anchor}>
                        {p.guard}
                      </text>
                      <text className="point-sub" x={label.x} y={label.y + 14} textAnchor={label.anchor}>
                        {sub(p)}
                      </text>
                    </>
                  )}
                </g>
              );
            })}
          </svg>
        )}
      </div>
      <figcaption className="legend">
        <span className="legend-key">
          <svg width="12" height="12" aria-hidden="true">
            <circle className="dot" cx="6" cy="6" r="4.5" />
          </svg>
          real run
        </span>
        <span className="legend-key">
          <svg width="12" height="12" aria-hidden="true">
            <circle className="dot dot-fake" cx="6" cy="6" r="4.5" />
          </svg>
          fake run
        </span>
        <span className="muted">Label: guard preset and latency it adds per ticket. Click a point for the run.</span>
      </figcaption>
      {tooltip.node}
    </figure>
  );
}
