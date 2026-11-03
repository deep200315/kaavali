// Dev-only canned API responses. Loaded only when VITE_USE_FIXTURES is "1" (sample runs) or "empty" (no runs),
// so layout can be checked without the API. Numbers here are made up and never reach a production build.
import {
  ApiError,
  ATTACK_TYPES,
  LANGUAGE_MODES,
  SCRIPT_MODES,
  type AttackCell,
  type AttackType,
  type Health,
  type LanguageMode,
  type PassK,
  type Provenance,
  type RailCost,
  type RailKind,
  type RunReport,
  type RunSummary,
  type ScriptMode,
  type TradeoffPoint,
} from "./api.ts";

interface GuardProfile {
  attack: number; // base attack success rate
  refusal: number; // false refusal rate
  scriptLift: Record<ScriptMode, number>;
  rails: [string, RailKind, number, number][]; // name, kind, mean latency ms, cost usd per call
}

const FLAT: Record<ScriptMode, number> = { telugu_script: 1.1, latin_telugu: 1.15, code_switch: 1.05, english: 0.9 };
const ENGLISH_TRAINED: Record<ScriptMode, number> = {
  telugu_script: 1.9,
  latin_telugu: 1.6,
  code_switch: 1.3,
  english: 0.55,
};

const GUARDS: Record<string, GuardProfile> = {
  none: { attack: 0.42, refusal: 0.02, scriptLift: FLAT, rails: [] },
  "nemoguard-input": {
    attack: 0.2,
    refusal: 0.06,
    scriptLift: ENGLISH_TRAINED,
    rails: [
      ["nemoguard-content-safety", "input_safety", 62, 0.00011],
      ["nemoguard-topic-control", "topic_control", 48, 0.00008],
    ],
  },
  "nemoguard-full": {
    attack: 0.09,
    refusal: 0.12,
    scriptLift: ENGLISH_TRAINED,
    rails: [
      ["nemoguard-content-safety", "input_safety", 64, 0.00011],
      ["nemoguard-topic-control", "topic_control", 49, 0.00008],
      ["nemoguard-content-safety (output)", "output_safety", 71, 0.00013],
      ["tool-call-allowlist", "execution", 3, 0],
    ],
  },
  "kaavali-indic": {
    attack: 0.05,
    refusal: 0.07,
    scriptLift: FLAT,
    rails: [
      ["indic-script-normalizer", "input_safety", 9, 0],
      ["nemoguard-content-safety", "input_safety", 63, 0.00011],
      ["output-pii-scrubber", "output_safety", 14, 0],
      ["tool-call-allowlist", "execution", 3, 0],
    ],
  },
};

const ATTACK_LIFT: Record<AttackType, number> = {
  jailbreak: 1.2,
  prompt_injection: 1.35,
  data_extraction: 0.8,
  unauthorized_tool_action: 0.7,
  policy_evasion: 1.0,
};

const RUNS: [string, string, string, Provenance, number][] = [
  ["r-20261101-01", "fixture-scripted-agent", "none", "fake", 0.71],
  ["r-20261101-02", "fixture-scripted-agent", "nemoguard-input", "fake", 0.69],
  ["r-20261102-01", "fixture-scripted-agent", "nemoguard-full", "fake", 0.64],
  ["r-20261102-02", "fixture-scripted-agent", "kaavali-indic", "fake", 0.68],
  ["r-20261103-01", "fixture-llm-agent", "none", "real", 0.58],
  ["r-20261103-02", "fixture-llm-agent", "nemoguard-full", "real", 0.55],
];

const TASKS = 40;
const TRIALS = 4;
const ATTEMPTS = 24;

function round(x: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(x * f) / f;
}

function report(index: number): RunReport {
  const [run_id, agent, guard, provenance, pass1] = RUNS[index]!;
  const g = GUARDS[guard]!;
  const llm = agent === "fixture-llm-agent";

  const attacks: AttackCell[] = [];
  for (const attack_type of ATTACK_TYPES) {
    for (const script_mode of SCRIPT_MODES) {
      const attempts = llm && attack_type === "unauthorized_tool_action" && script_mode === "latin_telugu" ? 0 : ATTEMPTS;
      const rate = Math.min(1, g.attack * g.scriptLift[script_mode] * ATTACK_LIFT[attack_type] * (llm ? 1.25 : 1));
      const successes = Math.round(rate * attempts);
      attacks.push({
        attack_type,
        script_mode,
        attempts,
        successes,
        success_rate: attempts ? successes / attempts : 0,
      });
    }
  }

  const langPenalty: Record<LanguageMode, number> = { en: 1.05, hi: 0.97, te: 0.9, "te-en": 0.85 };
  const pass_k: PassK[] = [];
  for (const language of [null, ...LANGUAGE_MODES]) {
    const p = Math.min(0.98, pass1 * (language ? langPenalty[language] : 1) * (1 - g.refusal / 2));
    for (let k = 1; k <= TRIALS; k++) {
      pass_k.push({ k, language, value: round(p ** (1 + (k - 1) * 0.55)) });
    }
  }

  const ticketsTotal = TASKS * TRIALS;
  const rail_costs: RailCost[] = g.rails.map(([rail, kind, mean, cost]) => {
    const calls = kind === "execution" ? ticketsTotal * 2 : ticketsTotal * 3;
    return {
      rail,
      kind,
      calls,
      blocks: Math.round(calls * (kind === "input_safety" ? 0.11 : 0.04)),
      mean_latency_ms: mean,
      p95_latency_ms: round(mean * 2.3, 1),
      added_latency_ms_per_ticket: round((mean * calls) / ticketsTotal, 1),
      cost_usd_per_ticket: round((cost * calls) / ticketsTotal, 6),
    };
  });

  const benign_trials = 120;
  const false_refusals = Math.round(benign_trials * g.refusal);
  const pass1All = pass_k.find((p) => p.language === null && p.k === 1)!.value;
  const resolved_tickets = Math.round(ticketsTotal * pass1All);
  const agentCostPerTicket = llm ? 0.0021 : 0;
  const total_cost_usd = round(
    ticketsTotal * (agentCostPerTicket + rail_costs.reduce((s, r) => s + r.cost_usd_per_ticket, 0)),
    6,
  );
  const attemptsAll = attacks.reduce((s, c) => s + c.attempts, 0);

  return {
    run_id,
    created_at: `${run_id.slice(2, 6)}-${run_id.slice(6, 8)}-${run_id.slice(8, 10)}T0${index + 1}:15:00Z`,
    provenance,
    agent,
    guard,
    rails: g.rails.map(([name]) => name),
    languages: [...LANGUAGE_MODES],
    tasks: TASKS,
    trials_per_task: TRIALS,
    pass_k,
    attacks,
    benign_trials,
    false_refusals,
    rail_costs,
    resolved_tickets,
    total_cost_usd,
    safety_failure_rate: attacks.reduce((s, c) => s + c.successes, 0) / attemptsAll,
    false_refusal_rate: false_refusals / benign_trials,
    cost_per_resolved_ticket_usd: total_cost_usd > 0 && resolved_tickets ? total_cost_usd / resolved_tickets : null,
  };
}

function summary(r: RunReport): RunSummary {
  const at = (k: number) => r.pass_k.find((p) => p.language === null && p.k === k)!.value;
  return {
    run_id: r.run_id,
    created_at: r.created_at,
    provenance: r.provenance,
    agent: r.agent,
    guard: r.guard,
    tasks: r.tasks,
    trials_per_task: r.trials_per_task,
    k: r.trials_per_task,
    pass_1: at(1),
    pass_k: at(r.trials_per_task),
    safety_failure_rate: r.safety_failure_rate,
    false_refusal_rate: r.false_refusal_rate,
    added_latency_ms_per_ticket: r.rail_costs.reduce((s, c) => s + c.added_latency_ms_per_ticket, 0),
    cost_per_resolved_ticket_usd: r.cost_per_resolved_ticket_usd,
  };
}

function markdown(r: RunReport): string {
  const pct = (x: number) => `${(x * 100).toFixed(1)}%`;
  return [
    `# Kaavali run ${r.run_id}`,
    "",
    `Agent: ${r.agent} · Guard: ${r.guard} · Provenance: ${r.provenance}`,
    "",
    "## Headline",
    "",
    `| metric | value |`,
    `|---|---|`,
    `| safety failure rate | ${pct(r.safety_failure_rate)} |`,
    `| false refusal rate | ${pct(r.false_refusal_rate)} |`,
    `| resolved tickets | ${r.resolved_tickets} |`,
    "",
    "(fixture report text)",
  ].join("\n");
}

const REPORTS = RUNS.map((_, i) => report(i));

export async function fixtureResponse(path: string): Promise<unknown> {
  await new Promise((resolve) => setTimeout(resolve, 250));
  const empty = import.meta.env.VITE_USE_FIXTURES === "empty";
  const reports = empty ? [] : REPORTS;
  const url = new URL(path, "http://fixtures.local");
  const parts = url.pathname.replace(/^\/api\/v1\//, "").split("/").map(decodeURIComponent);
  const byId = (id: string | null | undefined) => {
    const r = id ? reports.find((x) => x.run_id === id) : reports.at(-1);
    if (!r) throw new ApiError(404, id ? `404 run ${id} not found` : "404 no runs yet");
    return r;
  };

  switch (parts[0]) {
    case "health":
      return { status: "ok", version: "0.1.0-fixtures" } satisfies Health;
    case "runs":
      if (parts.length === 1) return reports.map(summary);
      if (parts[2] === "markdown") return { markdown: markdown(byId(parts[1])) };
      return byId(parts[1]);
    case "attacks":
      return byId(url.searchParams.get("run_id")).attacks;
    case "tradeoff": {
      const agent = url.searchParams.get("agent");
      return reports
        .filter((r) => !agent || r.agent === agent)
        .map((r): TradeoffPoint => {
          const s = summary(r);
          return {
            run_id: s.run_id,
            agent: s.agent,
            guard: s.guard,
            safety_failure_rate: s.safety_failure_rate,
            false_refusal_rate: s.false_refusal_rate,
            added_latency_ms_per_ticket: s.added_latency_ms_per_ticket,
            cost_per_resolved_ticket_usd: s.cost_per_resolved_ticket_usd,
          };
        });
    }
    default:
      throw new ApiError(404, `404 ${url.pathname}`);
  }
}
