import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import { runsQuery, tradeoffQuery, type RunSummary } from "../api.ts";
import { FakeBanner } from "../components/Provenance.tsx";
import { ErrorState, Loading, NoRuns } from "../components/States.tsx";
import { TradeoffScatter, type ScatterPoint } from "../components/TradeoffScatter.tsx";
import { ms, pct, usd } from "../format.ts";

export function TradeoffPage() {
  const runs = useQuery(runsQuery);

  return (
    <>
      <div className="page-head">
        <h1>Rail trade-off</h1>
        <p className="lede">
          The same agent behind different guard presets. Stronger rails let fewer attacks through (left) but refuse
          more honest customers (up) and add latency to every ticket. The lower-left corner is best.
        </p>
      </div>
      {runs.isPending ? (
        <Loading what="runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <NoRuns />
      ) : (
        <TradeoffForAgent runs={runs.data} />
      )}
    </>
  );
}

function TradeoffForAgent({ runs }: { runs: RunSummary[] }) {
  const search = useSearch({ from: "/tradeoff" });
  const navigate = useNavigate({ from: "/tradeoff" });
  const newest = [...runs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
  const agents = [...new Set(newest.map((r) => r.agent))];
  const agent = search.agent ?? agents[0]!;
  const provenance = new Map(runs.map((r) => [r.run_id, r.provenance]));
  const tradeoff = useQuery(tradeoffQuery(agent));

  const points: ScatterPoint[] = (tradeoff.data ?? []).map((p) => ({ ...p, provenance: provenance.get(p.run_id) }));
  const fake = points.filter((p) => p.provenance === "fake").length;

  return (
    <>
      <div className="filters">
        <label className="field">
          <span>Agent</span>
          <select value={agent} onChange={(e) => void navigate({ search: { agent: e.target.value } })}>
            {agents.map((a) => (
              <option key={a} value={a}>
                {a}
              </option>
            ))}
          </select>
        </label>
      </div>

      {tradeoff.isPending ? (
        <Loading what="trade-off points" />
      ) : tradeoff.isError ? (
        <ErrorState error={tradeoff.error} onRetry={() => void tradeoff.refetch()} />
      ) : points.length === 0 ? (
        <p className="state">No runs for this agent.</p>
      ) : (
        <div className={tradeoff.isFetching ? "refetching" : undefined}>
          <FakeBanner count={fake} total={points.length} />
          {points.length === 1 && (
            <p className="banner">
              Only one guard preset has been run for this agent, so there is nothing to trade off against yet.
            </p>
          )}
          <section className="section">
            <h2>Safety failure vs false refusal</h2>
            <TradeoffScatter points={points} />
          </section>
          <section className="section">
            <h2>Guard presets</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>Guard</th>
                    <th>Provenance</th>
                    <th className="num">Safety failure</th>
                    <th className="num">False refusal</th>
                    <th className="num">Added latency / ticket</th>
                    <th className="num">Cost / resolved ticket</th>
                    <th>Run</th>
                  </tr>
                </thead>
                <tbody>
                  {[...points]
                    .sort((a, b) => a.added_latency_ms_per_ticket - b.added_latency_ms_per_ticket)
                    .map((p) => (
                      <tr key={p.run_id}>
                        <td>{p.guard}</td>
                        <td>{p.provenance ?? "—"}</td>
                        <td className="num">{pct(p.safety_failure_rate)}</td>
                        <td className="num">{pct(p.false_refusal_rate)}</td>
                        <td className="num">+{ms(p.added_latency_ms_per_ticket)}</td>
                        <td className="num">{usd(p.cost_per_resolved_ticket_usd)}</td>
                        <td>
                          <Link to="/runs/$runId" params={{ runId: p.run_id }} className="mono">
                            {p.run_id}
                          </Link>
                        </td>
                      </tr>
                    ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </>
  );
}
