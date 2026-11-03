import type { Provenance } from "../api.ts";

export const FAKE_NOTE = "fake — plumbing check, not a model result";

export function ProvenanceBadge({ provenance }: { provenance: Provenance }) {
  if (provenance === "real") {
    return (
      <span className="badge badge-real">
        <span className="badge-dot" aria-hidden="true" />
        real
      </span>
    );
  }
  return (
    <span className="badge badge-fake" title="Numbers come from scripted fake components, not from a model.">
      <svg className="badge-icon" viewBox="0 0 16 16" aria-hidden="true">
        <path d="M8 1.5 15 14H1z" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinejoin="round" />
        <path d="M8 6v4M8 11.6v.4" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" />
      </svg>
      {FAKE_NOTE}
    </span>
  );
}

export function FakeBanner({ count, total }: { count: number; total?: number }) {
  if (count === 0) return null;
  const scope = total === undefined ? "This run" : count === total ? "Every run here" : `${count} of ${total} runs`;
  return (
    <p className="banner banner-fake">
      <strong>{scope}</strong> {total === undefined || count === 1 ? "was" : "were"} made with fake, scripted components.
      Treat {total === undefined || count === 1 ? "its" : "their"} numbers as a check that the pipeline works, not as
      a measurement of any model or guard.
    </p>
  );
}
