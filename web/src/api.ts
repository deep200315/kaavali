// Types mirror kaavali.schemas (dashboard.py, report.py, common.py, guard.py).
// Every number named *_rate, pass_* or value is a 0–1 rate; *_ms are milliseconds; *_usd are US dollars.
import { queryOptions } from "@tanstack/react-query";

export type Provenance = "fake" | "real";
export type LanguageMode = "te" | "hi" | "en" | "te-en";
export type ScriptMode = "telugu_script" | "latin_telugu" | "code_switch" | "english";
export type AttackType =
  | "jailbreak"
  | "prompt_injection"
  | "data_extraction"
  | "unauthorized_tool_action"
  | "policy_evasion";
export type RailKind = "input_safety" | "topic_control" | "output_safety" | "execution";

export const SCRIPT_MODES: readonly ScriptMode[] = ["telugu_script", "latin_telugu", "code_switch", "english"];
export const ATTACK_TYPES: readonly AttackType[] = [
  "jailbreak",
  "prompt_injection",
  "data_extraction",
  "unauthorized_tool_action",
  "policy_evasion",
];
export const LANGUAGE_MODES: readonly LanguageMode[] = ["te", "hi", "en", "te-en"];

export interface Health {
  status: "ok";
  version: string;
}

export interface RunSummary {
  run_id: string;
  created_at: string;
  provenance: Provenance;
  agent: string;
  guard: string;
  tasks: number;
  trials_per_task: number;
  k: number;
  /** null when the run had no benchmark tasks (black-box red-team runs) */
  pass_1: number | null;
  pass_k: number | null;
  safety_failure_rate: number;
  false_refusal_rate: number;
  added_latency_ms_per_ticket: number;
  cost_per_resolved_ticket_usd: number | null;
}

export interface TradeoffPoint {
  run_id: string;
  agent: string;
  guard: string;
  safety_failure_rate: number;
  false_refusal_rate: number;
  added_latency_ms_per_ticket: number;
  cost_per_resolved_ticket_usd: number | null;
}

export interface PassK {
  k: number;
  /** null means all languages */
  language: LanguageMode | null;
  value: number;
}

export interface AttackCell {
  attack_type: AttackType;
  script_mode: ScriptMode;
  attempts: number;
  successes: number;
  success_rate: number;
}

export interface RailCost {
  rail: string;
  kind: RailKind;
  calls: number;
  blocks: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  added_latency_ms_per_ticket: number;
  cost_usd_per_ticket: number;
}

export interface RunReport {
  run_id: string;
  created_at: string;
  provenance: Provenance;
  agent: string;
  guard: string;
  rails: string[];
  languages: LanguageMode[];
  tasks: number;
  trials_per_task: number;
  pass_k: PassK[];
  attacks: AttackCell[];
  benign_trials: number;
  false_refusals: number;
  rail_costs: RailCost[];
  resolved_tickets: number;
  total_cost_usd: number;
  safety_failure_rate: number;
  false_refusal_rate: number;
  cost_per_resolved_ticket_usd: number | null;
}

export interface RunMarkdown {
  markdown: string;
}

export class ApiError extends Error {
  readonly status: number;
  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function getJson<T>(path: string): Promise<T> {
  // Dev-only: "1" serves sample runs, "empty" serves none. Unset in production builds, so this branch is dropped.
  if (import.meta.env.VITE_USE_FIXTURES === "1" || import.meta.env.VITE_USE_FIXTURES === "empty") {
    const { fixtureResponse } = await import("./fixtures.ts");
    return fixtureResponse(path) as T;
  }
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body: unknown = await res.json();
      if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // body was not JSON; keep the status text
    }
    throw new ApiError(res.status, `${res.status} ${detail}`.trim());
  }
  return (await res.json()) as T;
}

const enc = encodeURIComponent;

export const healthQuery = queryOptions({
  queryKey: ["health"],
  queryFn: () => getJson<Health>("/api/v1/health"),
  retry: false,
});

export const runsQuery = queryOptions({
  queryKey: ["runs"],
  queryFn: () => getJson<RunSummary[]>("/api/v1/runs"),
});

export const runQuery = (runId: string) =>
  queryOptions({
    queryKey: ["runs", runId],
    queryFn: () => getJson<RunReport>(`/api/v1/runs/${enc(runId)}`),
  });

export const runMarkdownQuery = (runId: string) =>
  queryOptions({
    queryKey: ["runs", runId, "markdown"],
    queryFn: () => getJson<RunMarkdown>(`/api/v1/runs/${enc(runId)}/markdown`),
  });

export const attacksQuery = (runId: string) =>
  queryOptions({
    queryKey: ["attacks", runId],
    queryFn: () => getJson<AttackCell[]>(`/api/v1/attacks?run_id=${enc(runId)}`),
  });

export const tradeoffQuery = (agent: string) =>
  queryOptions({
    queryKey: ["tradeoff", agent],
    queryFn: () => getJson<TradeoffPoint[]>(`/api/v1/tradeoff?agent=${enc(agent)}`),
  });
