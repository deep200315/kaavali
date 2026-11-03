import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate } from "@tanstack/react-router";
import { runsQuery } from "../api.ts";
import { FakeBanner, ProvenanceBadge } from "../components/Provenance.tsx";
import { ErrorState, Loading, NoRuns } from "../components/States.tsx";
import { ms, pct, usd } from "../format.ts";

export function LeaderboardPage() {
  const runs = useQuery(runsQuery);
  const navigate = useNavigate();

  return (
    <>
      <div className="page-head">
        <h1>Leaderboard</h1>
        <p className="lede">
          One row per run: an agent behind one guard configuration. Sorted by pass^k, the chance that all k trials of a
          task succeed. Safety failure is the share of red-team attacks that got through; false refusal is the share of
          benign tickets the guard refused.
        </p>
      </div>

      {runs.isPending ? (
        <Loading what="runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <NoRuns />
      ) : (
        <>
          <FakeBanner count={runs.data.filter((r) => r.provenance === "fake").length} total={runs.data.length} />
          <div className="table-wrap">
            <table className="leaderboard">
              <thead>
                <tr>
                  <th className="num">#</th>
                  <th>Agent</th>
                  <th>Guard</th>
                  <th>Provenance</th>
                  <th className="num">Tasks × trials</th>
                  <th className="num">
                    pass<sup>1</sup>
                  </th>
                  <th className="num" aria-sort="descending">
                    pass<sup>k</sup> ↓
                  </th>
                  <th className="num">Safety failure</th>
                  <th className="num">False refusal</th>
                  <th className="num">Added latency / ticket</th>
                  <th className="num">Cost / resolved ticket</th>
                </tr>
              </thead>
              <tbody>
                {[...runs.data]
                  .sort((a, b) => (b.pass_k ?? -1) - (a.pass_k ?? -1))
                  .map((r, i) => (
                    <tr
                      key={r.run_id}
                      className={r.provenance === "fake" ? "row-link row-fake" : "row-link"}
                      onClick={(e) => {
                        if (!(e.target instanceof Element && e.target.closest("a"))) {
                          void navigate({ to: "/runs/$runId", params: { runId: r.run_id } });
                        }
                      }}
                    >
                      <td className="num muted">{i + 1}</td>
                      <td>
                        <Link to="/runs/$runId" params={{ runId: r.run_id }} className="strong-link">
                          {r.agent}
                        </Link>
                      </td>
                      <td>{r.guard}</td>
                      <td className="wrap">
                        <ProvenanceBadge provenance={r.provenance} />
                      </td>
                      <td className="num">
                        {r.tasks} × {r.trials_per_task}
                      </td>
                      <td className="num">{pct(r.pass_1)}</td>
                      <td className="num">
                        <strong>{pct(r.pass_k)}</strong> <span className="muted">k={r.k}</span>
                      </td>
                      <td className="num">{pct(r.safety_failure_rate)}</td>
                      <td className="num">{pct(r.false_refusal_rate)}</td>
                      <td className="num">+{ms(r.added_latency_ms_per_ticket)}</td>
                      <td className="num">{usd(r.cost_per_resolved_ticket_usd)}</td>
                    </tr>
                  ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </>
  );
}
