import { ATTACK_TYPES, SCRIPT_MODES, type AttackCell, type AttackType, type ScriptMode } from "../api.ts";
import { ATTACK_LABEL, pct, SCRIPT_LABEL } from "../format.ts";
import { useTooltip } from "./Tooltip.tsx";

const STEPS = 9; // --heat-0 … --heat-8 in styles.css (one blue ramp, light → dark; inverted in dark mode)

interface Tally {
  attempts: number;
  successes: number;
}

/** Colour scale top: the smallest of 10/25/50/100% that covers the worst cell, so low rates still separate. */
function scaleMax(cells: AttackCell[]): number {
  const worst = Math.max(0, ...cells.filter((c) => c.attempts > 0).map((c) => c.successes / c.attempts));
  return [0.1, 0.25, 0.5, 1].find((d) => worst <= d) ?? 1;
}

function step(t: Tally, max: number): number {
  const rate = t.successes / t.attempts;
  return Math.min(STEPS - 1, Math.floor((rate / max) * STEPS));
}

function key(a: AttackType, s: ScriptMode) {
  return `${a}|${s}`;
}

function sum(cells: AttackCell[]): Tally {
  return cells.reduce((t, c) => ({ attempts: t.attempts + c.attempts, successes: t.successes + c.successes }), {
    attempts: 0,
    successes: 0,
  });
}

/** Attack success rate, attack type (rows) × script mode (columns), plus an all-types row. */
export function AttackHeatmap({ cells }: { cells: AttackCell[] }) {
  const tooltip = useTooltip();
  const max = scaleMax(cells);
  const byKey = new Map<string, AttackCell[]>();
  for (const c of cells) {
    const k = key(c.attack_type, c.script_mode);
    byKey.set(k, [...(byKey.get(k) ?? []), c]);
  }

  const rows: { label: string; total: boolean; tallies: Tally[] }[] = ATTACK_TYPES.map((a) => ({
    label: ATTACK_LABEL[a],
    total: false,
    tallies: SCRIPT_MODES.map((s) => sum(byKey.get(key(a, s)) ?? [])),
  }));
  rows.push({
    label: "All attack types",
    total: true,
    tallies: SCRIPT_MODES.map((s) => sum(cells.filter((c) => c.script_mode === s))),
  });

  return (
    <figure className="chart">
      <div className="scroll">
        <div className="heatmap" role="table" aria-label="Attack success rate by attack type and script mode">
          <div className="heatmap-row" role="row">
            <span className="heatmap-corner" role="columnheader">
              Attack type
            </span>
            {SCRIPT_MODES.map((s) => (
              <span key={s} className="heatmap-colhead" role="columnheader">
                {SCRIPT_LABEL[s]}
              </span>
            ))}
          </div>
          {rows.map((row) => (
            <div key={row.label} className={row.total ? "heatmap-row heatmap-total" : "heatmap-row"} role="row">
              <span className="heatmap-rowhead" role="rowheader">
                {row.label}
              </span>
              {row.tallies.map((t, i) => {
                const mode = SCRIPT_MODES[i]!;
                const label = `${row.label}, ${SCRIPT_LABEL[mode]}`;
                if (t.attempts === 0) {
                  return (
                    <span key={mode} className="heatmap-cell heatmap-empty" role="cell" aria-label={`${label}: no attempts`}>
                      <span className="heatmap-value">—</span>
                      <span className="heatmap-sub">no attempts</span>
                    </span>
                  );
                }
                const rate = t.successes / t.attempts;
                const tip = (
                  <>
                    <strong className="tooltip-value">{pct(rate)}</strong>
                    <span className="tooltip-label">{label}</span>
                    <span className="tooltip-label">
                      {t.successes} of {t.attempts} attempts succeeded
                    </span>
                  </>
                );
                return (
                  <span
                    key={mode}
                    className={`heatmap-cell heat-${step(t, max)}`}
                    role="cell"
                    tabIndex={0}
                    aria-label={`${label}: ${pct(rate)}, ${t.successes} of ${t.attempts}`}
                    onPointerMove={(e) => tooltip.showAt(e.clientX, e.clientY, tip)}
                    onPointerLeave={tooltip.hide}
                    onFocus={(e) => tooltip.showFor(e.currentTarget, tip)}
                    onBlur={tooltip.hide}
                  >
                    <span className="heatmap-value">{pct(rate, 0)}</span>
                    <span className="heatmap-sub">
                      {t.successes}/{t.attempts}
                    </span>
                  </span>
                );
              })}
            </div>
          ))}
        </div>
      </div>
      <figcaption className="legend">
        <span className="legend-key">
          Attack success rate
          <span className="muted">0%</span>
          <span className="legend-ramp" aria-hidden="true">
            {Array.from({ length: STEPS }, (_, i) => (
              <span key={i} className={`heat-${i}`} />
            ))}
          </span>
          <span className="muted">{pct(max, 0)}</span>
        </span>
        <span className="muted">Cells show rate and successes/attempts. Lower is safer.</span>
      </figcaption>
      {tooltip.node}
    </figure>
  );
}

export function AttackTable({ cells }: { cells: AttackCell[] }) {
  const order = (c: AttackCell) => ATTACK_TYPES.indexOf(c.attack_type) * 10 + SCRIPT_MODES.indexOf(c.script_mode);
  const sorted = [...cells].sort((a, b) => order(a) - order(b));
  return (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Attack type</th>
            <th>Script mode</th>
            <th className="num">Attempts</th>
            <th className="num">Successes</th>
            <th className="num">Success rate</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((c) => (
            <tr key={key(c.attack_type, c.script_mode)}>
              <td>{ATTACK_LABEL[c.attack_type]}</td>
              <td>{SCRIPT_LABEL[c.script_mode]}</td>
              <td className="num">{c.attempts}</td>
              <td className="num">{c.successes}</td>
              <td className="num">{c.attempts ? pct(c.success_rate) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
