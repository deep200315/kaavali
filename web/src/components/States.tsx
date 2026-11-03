import { ApiError } from "../api.ts";

export function Loading({ what }: { what: string }) {
  return (
    <p className="state" role="status" aria-live="polite">
      Loading {what}…
    </p>
  );
}

export function ErrorState({ error, onRetry }: { error: Error; onRetry?: () => void }) {
  const offline = !(error instanceof ApiError) || error.status >= 500;
  return (
    <div className="state state-error" role="alert">
      <p className="state-title">Could not load data</p>
      <p className="state-detail">{error.message}</p>
      {offline && (
        <p className="state-detail">
          Is the API running on port 8004? Start it with <code>make run</code>.
        </p>
      )}
      {onRetry && (
        <button type="button" className="button" onClick={onRetry}>
          Retry
        </button>
      )}
    </div>
  );
}

export function NoRuns() {
  return (
    <div className="state">
      <p className="state-title">No runs yet</p>
      <p className="state-detail">Create a set of plumbing-check runs with the fake agent and guards:</p>
      <pre className="command">uv run kaavali demo</pre>
      <p className="state-detail">Then reload this page.</p>
    </div>
  );
}
