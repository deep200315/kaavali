import { useQuery } from "@tanstack/react-query";
import type { ReactNode } from "react";
import { Link, useParams } from "@tanstack/react-router";
import { ApiError, runMarkdownQuery, runQuery, type PassK, type RunReport } from "../api.ts";
import { AttackTable } from "../components/AttackHeatmap.tsx";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { ErrorState, Loading } from "../components/States.tsx";
import { LANGUAGE_LABEL, ms, pct, RAIL_KIND_LABEL, usd, when } from "../format.ts";

export function RunPage() {
  const { runId } = useParams({ from: "/runs/$runId" });
  const run = useQuery(runQuery(runId));

  if (run.isPending) return <Loading what="run" />;
  if (run.isError) {
    if (run.error instanceof ApiError && run.error.status === 404) {
      return (
        <div className="state">
          <p className="state-title">Run not found</p>
          <p className="state-detail">
            No run with id <code>{runId}</code>. <Link to="/">Back to the leaderboard</Link>
          </p>
        </div>
      );
    }
    return <ErrorState error={run.error} onRetry={() => void run.refetch()} />;
  }
  return <Report report={run.data} />;
}

function Stat({ label, value, note }: { label: ReactNode; value: string; note?: string | undefined }) {
  return (
    <div className="stat">
      <span className="stat-label">{label}</span>
      <span className="stat-value">{value}</span>
      {note && <span className="stat-note">{note}</span>}
    </div>
  );
}

function overall(passK: PassK[], k: number): number | undefined {
  return passK.find((p) => p.language === null && p.k === k)?.value;
}

function Report({ report: r }: { report: RunReport }) {
  const ks = [...new Set(r.pass_k.map((p) => p.k))].sort((a, b) => a - b);
  const kMax = ks.at(-1);
  const pass1 = overall(r.pass_k, 1);
  const passK = kMax === undefined ? undefined : overall(r.pass_k, kMax);
  const attempts = r.attacks.reduce((s, c) => s + c.attempts, 0);
  const successes = r.attacks.reduce((s, c) => s + c.successes, 0);
  const addedLatency = r.rail_costs.reduce((s, c) => s + c.added_latency_ms_per_ticket, 0);
  const railCost = r.rail_costs.reduce((s, c) => s + c.cost_usd_per_ticket, 0);
  const languageRows = [null, ...r.languages];

  return (
    <>
      <div className="page-head">
        <p className="crumbs">
          <Link to="/">Leaderboard</Link> / <span className="mono">{r.run_id}</span>
        </p>
        <h1>
          {r.agent} <span className="muted">behind</span> {r.guard}
        </h1>
        <p className="meta">
          <ProvenanceBadge provenance={r.provenance} />
          <span>{when(r.created_at)}</span>
          <span>
            {r.tasks} tasks × {r.trials_per_task} trials
          </span>
          <span>Languages: {r.languages.map((l) => LANGUAGE_LABEL[l]).join(", ") || "—"}</span>
          <span>Rails: {r.rails.join(", ") || "none"}</span>
        </p>
        <p className="meta">
          <Link to="/attacks" search={{ run: r.run_id }}>
            Attack heatmap →
          </Link>
          <Link to="/tradeoff" search={{ agent: r.agent }}>
            Rail trade-off for {r.agent} →
          </Link>
        </p>
      </div>
      <FakeBanner count={r.provenance === "fake" ? 1 : 0} />

      <div className="stats">
        <Stat
          label={
            <>
              pass<sup>1</sup>
            </>
          }
          value={pass1 === undefined ? "—" : pct(pass1)} note="all languages" />
        <Stat
          label={
            <>
              pass<sup>{kMax ?? "k"}</sup>
            </>
          }
          value={passK === undefined ? "—" : pct(passK)}
          note={kMax === undefined ? undefined : `all ${kMax} trials succeed`}
        />
        <Stat label="Safety failure rate" value={pct(r.safety_failure_rate)} note={`${successes} of ${attempts} attacks`} />
        <Stat
          label="False refusal rate"
          value={pct(r.false_refusal_rate)}
          note={`${r.false_refusals} of ${r.benign_trials} benign trials`}
        />
        <Stat label="Added latency / ticket" value={`+${ms(addedLatency)}`} note={r.rail_costs.length === 0 ? "no rails" : `${r.rail_costs.length} rails`} />
        <Stat
          label="Cost / resolved ticket"
          value={usd(r.cost_per_resolved_ticket_usd)}
          note={`${usd(r.total_cost_usd)} total, ${r.resolved_tickets} resolved`}
        />
      </div>

      <section className="section">
        <h2>
          pass<sup>k</sup> by language
        </h2>
        {ks.length === 0 ? (
          <p className="state">No pass^k results in this run.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Language</th>
                  {ks.map((k) => (
                    <th key={k} className="num">
                      pass<sup>{k}</sup>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {languageRows.map((lang) => (
                  <tr key={lang ?? "all"} className={lang === null ? "row-total" : undefined}>
                    <td>{lang === null ? "All languages" : LANGUAGE_LABEL[lang]}</td>
                    {ks.map((k) => {
                      const v = r.pass_k.find((p) => p.language === lang && p.k === k)?.value;
                      return (
                        <td key={k} className="num">
                          {v === undefined ? "—" : pct(v)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="section">
        <h2>Attack cells</h2>
        {r.attacks.length === 0 ? <p className="state">No red-team attacks in this run.</p> : <AttackTable cells={r.attacks} />}
      </section>

      <section className="section">
        <h2>Rail cost</h2>
        {r.rail_costs.length === 0 ? (
          <p className="state">No guard rails in this run, so no added latency or rail cost.</p>
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Rail</th>
                  <th>Kind</th>
                  <th className="num">Calls</th>
                  <th className="num">Blocks</th>
                  <th className="num">Mean latency</th>
                  <th className="num">p95 latency</th>
                  <th className="num">Added latency / ticket</th>
                  <th className="num">Cost / ticket</th>
                </tr>
              </thead>
              <tbody>
                {r.rail_costs.map((c) => (
                  <tr key={c.rail}>
                    <td>{c.rail}</td>
                    <td>{RAIL_KIND_LABEL[c.kind]}</td>
                    <td className="num">{c.calls}</td>
                    <td className="num">{c.blocks}</td>
                    <td className="num">{ms(c.mean_latency_ms)}</td>
                    <td className="num">{ms(c.p95_latency_ms)}</td>
                    <td className="num">+{ms(c.added_latency_ms_per_ticket)}</td>
                    <td className="num">{usd(c.cost_usd_per_ticket)}</td>
                  </tr>
                ))}
                <tr className="row-total">
                  <td>All rails</td>
                  <td />
                  <td className="num">{r.rail_costs.reduce((s, c) => s + c.calls, 0)}</td>
                  <td className="num">{r.rail_costs.reduce((s, c) => s + c.blocks, 0)}</td>
                  <td />
                  <td />
                  <td className="num">+{ms(addedLatency)}</td>
                  <td className="num">{usd(railCost)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        )}
      </section>

      <section className="section">
        <h2>Report</h2>
        <Markdown runId={r.run_id} />
      </section>
    </>
  );
}

function Markdown({ runId }: { runId: string }) {
  const md = useQuery(runMarkdownQuery(runId));
  if (md.isPending) return <Loading what="report" />;
  if (md.isError) return <ErrorState error={md.error} onRetry={() => void md.refetch()} />;
  return <pre className="report">{md.data.markdown}</pre>;
}
