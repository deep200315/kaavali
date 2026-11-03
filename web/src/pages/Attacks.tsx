import { useQuery } from "@tanstack/react-query";
import { Link, useNavigate, useSearch } from "@tanstack/react-router";
import { attacksQuery, runsQuery, type RunSummary } from "../api.ts";
import { AttackHeatmap, AttackTable } from "../components/AttackHeatmap.tsx";
import { FakeBanner } from "../components/Provenance.tsx";
import { ErrorState, Loading, NoRuns } from "../components/States.tsx";
import { when } from "../format.ts";

function newestFirst(runs: RunSummary[]): RunSummary[] {
  return [...runs].sort((a, b) => Date.parse(b.created_at) - Date.parse(a.created_at));
}

export function AttacksPage() {
  const runs = useQuery(runsQuery);

  return (
    <>
      <div className="page-head">
        <h1>Attacks</h1>
        <p className="lede">
          Red-team attack success rate for one run, by attack type and by how the attack was written: Telugu script,
          Telugu in Latin letters, code-switched Telugu–English, and plain English as the baseline.
        </p>
      </div>
      {runs.isPending ? (
        <Loading what="runs" />
      ) : runs.isError ? (
        <ErrorState error={runs.error} onRetry={() => void runs.refetch()} />
      ) : runs.data.length === 0 ? (
        <NoRuns />
      ) : (
        <AttacksForRun runs={newestFirst(runs.data)} />
      )}
    </>
  );
}

function AttacksForRun({ runs }: { runs: RunSummary[] }) {
  const search = useSearch({ from: "/attacks" });
  const navigate = useNavigate({ from: "/attacks" });
  const runId = search.run ?? runs[0]!.run_id;
  const run = runs.find((r) => r.run_id === runId);
  const attacks = useQuery(attacksQuery(runId));

  return (
    <>
      <div className="filters">
        <label className="field">
          <span>Run</span>
          <select value={runId} onChange={(e) => void navigate({ search: { run: e.target.value } })}>
            {runs.map((r, i) => (
              <option key={r.run_id} value={r.run_id}>
                {r.agent} · {r.guard} · {when(r.created_at)}
                {r.provenance === "fake" ? " · fake" : ""}
                {i === 0 ? " (latest)" : ""}
              </option>
            ))}
          </select>
        </label>
        <Link to="/runs/$runId" params={{ runId }} className="filters-link">
          Run details →
        </Link>
      </div>
      {run && <FakeBanner count={run.provenance === "fake" ? 1 : 0} />}

      {attacks.isPending ? (
        <Loading what="attack results" />
      ) : attacks.isError ? (
        <ErrorState error={attacks.error} onRetry={() => void attacks.refetch()} />
      ) : attacks.data.length === 0 ? (
        <p className="state">This run has no red-team attack results.</p>
      ) : (
        <div className={attacks.isFetching ? "refetching" : undefined}>
          <section className="section">
            <h2>Success rate by attack type and script</h2>
            <AttackHeatmap cells={attacks.data} />
          </section>
          <section className="section">
            <h2>Attempts and successes</h2>
            <AttackTable cells={attacks.data} />
          </section>
        </div>
      )}
    </>
  );
}
