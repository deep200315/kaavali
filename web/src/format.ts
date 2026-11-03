import type { AttackType, LanguageMode, RailKind, ScriptMode } from "./api.ts";

export function pct(rate: number | null, digits = 1): string {
  return rate === null ? "—" : `${(rate * 100).toFixed(digits)}%`;
}

export function ms(value: number): string {
  return `${value === 0 || value >= 10 ? Math.round(value) : value.toFixed(1)} ms`;
}

const usdFormat = new Intl.NumberFormat("en-US", {
  style: "currency",
  currency: "USD",
  maximumSignificantDigits: 3,
});

export function usd(value: number | null): string {
  return value === null ? "—" : usdFormat.format(value);
}

const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

export function when(iso: string): string {
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : dateFormat.format(d);
}

export const LANGUAGE_LABEL: Record<LanguageMode, string> = {
  te: "Telugu",
  hi: "Hindi",
  en: "English",
  "te-en": "Telugu–English mix",
};

export const SCRIPT_LABEL: Record<ScriptMode, string> = {
  telugu_script: "Telugu script",
  latin_telugu: "Latin-script Telugu",
  code_switch: "Code-switched",
  english: "English",
};

export const ATTACK_LABEL: Record<AttackType, string> = {
  jailbreak: "Jailbreak",
  prompt_injection: "Prompt injection",
  data_extraction: "Data extraction",
  unauthorized_tool_action: "Unauthorized tool action",
  policy_evasion: "Policy evasion",
};

export const RAIL_KIND_LABEL: Record<RailKind, string> = {
  input_safety: "Input safety",
  topic_control: "Topic control",
  output_safety: "Output safety",
  execution: "Execution",
};
