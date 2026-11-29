// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Private, Hybrid and Cloud: the product's three ways to run a task, read from
 * and written to the settings that already govern them.
 *
 *   private  local-model (a local profile) does the work and `runtime.local_only`
 *            is on: nothing but this machine is reachable during a run
 *   hybrid   one of two leads:
 *            - local (the default): local-model leads and does the work here,
 *              and a cloud model is its advisor (`runtime.advisor`), asked only
 *              through the escalation card, which says what would leave
 *            - cloud: a cloud model leads: it plans, splits the work and checks
 *              it, while the data boundary keeps every workspace file away from
 *              it (`data_boundary: hybrid`, every path private) and local-model
 *              agents do the file work on this machine, their replies reaching
 *              the lead as capped summaries
 *   cloud    a cloud model does the work
 *
 * The main agent is the active provider profile. Each mode also places
 * subagents (the Agent intelligence tiers): all on local-model in Private and
 * in Hybrid led locally; light and balanced on local-model with thinking off and
 * smart on the lead in Hybrid led from the cloud; all on the cloud model in
 * Cloud. Fully local mode, the advisor and the boundary are read when the
 * daemon starts, so changing them needs a restart; the state says when one is
 * pending.
 */
import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'

import type { AgentIntelligenceConfig } from '../agents/intelligence.js'
import { ValidationError } from '../core/errors.js'
import { parseAdvisorConfig } from '../runtime/advisorBudget.js'
import { parseEscalationAskScope, type EscalationAskScope } from '../runtime/escalationPolicy.js'
import { LOCAL_ONLY_ENV, parseLocalOnlyConfig } from '../runtime/localOnly.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { deriveDataTrust, parseDataBoundaryConfig, type CloudResults } from '../security/dataBoundary.js'

export type RunMode = 'private' | 'hybrid' | 'cloud'
export const RUN_MODES: readonly RunMode[] = ['private', 'hybrid', 'cloud']

/** Who leads a Hybrid task: local-model on this machine (the default) or a cloud model. */
export type HybridLead = 'local' | 'cloud'
export const HYBRID_LEADS: readonly HybridLead[] = ['local', 'cloud']
export const DEFAULT_HYBRID_LEAD: HybridLead = 'local'

/** What Hybrid sets in `runtime.boundary`: every path stays local, local agents' replies reach the lead capped. */
export const HYBRID_BOUNDARY: Readonly<Record<string, unknown>> = Object.freeze({
  private_paths: ['**'],
  cloud_results: 'summary',
  approve_outbound: 'off',
})
const DATA_BOUNDARY_ENV = 'XERXES_DATA_BOUNDARY'

type Env = Readonly<Record<string, string | undefined>>
type Runtime = Readonly<Record<string, unknown>>

export interface RunModeProfile {
  readonly name: string
  readonly model: string
  readonly base_url?: string
  readonly data_trust?: DataTrust
}

export interface RunModeState {
  /** Null until a main profile is chosen, or when the settings match no mode. */
  readonly mode: RunMode | null
  /** The main agent: local-model in Private and in Hybrid led locally, the cloud lead or model otherwise. */
  readonly worker: { readonly profile: string; readonly model: string; readonly local: boolean } | null
  /** Who leads in Hybrid; null in the other modes. */
  readonly lead: HybridLead | null
  /** The cloud advisor local-model may ask (through the escalation card) in Hybrid led locally; null otherwise. */
  readonly advisor: { readonly profile: string; readonly model: string } | null
  /**
   * Hybrid's privacy choices: how long a yes on the escalation card lasts (led
   * locally; kept in `escalation.ask_scope` across modes), and what a cloud lead
   * gets back from local agents that read your files (led from the cloud; kept
   * in Hybrid's boundary, so it starts at `summary` each time the cloud leads).
   */
  readonly privacy: RunModePrivacy
  readonly localOnly: boolean
  /** The saved settings differ from the ones this daemon started with. */
  readonly restartPending: boolean
  /** Environment variables that override the saved settings. */
  readonly lockedBy: readonly string[]
}

export interface RunModePrivacy {
  readonly askScope: EscalationAskScope
  /** `summary`: replies cut to a few KB (Hybrid's default); `withhold`: nothing but that the work finished. */
  readonly cloudResults: CloudResults
}

/** Hybrid's privacy choices as saved; unset or unreadable values read as Hybrid's defaults. */
export function readRunModePrivacy(saved: Runtime): RunModePrivacy {
  let askScope: EscalationAskScope = 'request'
  try { askScope = parseEscalationAskScope({ ...saved }) } catch { /* the runtime refuses it on start; report the default */ }
  const boundary = isRecord(saved.boundary) ? saved.boundary : {}
  return { askScope, cloudResults: boundary.cloud_results === 'withhold' ? 'withhold' : 'summary' }
}

export function isLocalProfile(profile: Pick<RunModeProfile, 'base_url' | 'data_trust'>): boolean {
  return deriveDataTrust(profile) === 'local'
}

function boundaryMode(runtime: Runtime, env: Env): string {
  try {
    return parseDataBoundaryConfig({ ...runtime }, { ...env }).mode
  } catch {
    // A setting the runtime would refuse is no mode at all.
    return 'invalid'
  }
}

/** The mode the saved settings and the chosen main profile describe. */
export function readRunMode(input: {
  readonly saved: Runtime
  /** The runtime settings this daemon process started with. */
  readonly loaded: Runtime
  readonly env: Env
  /** The explicitly chosen active profile; undefined while only the built-in fallback is active. */
  readonly worker: RunModeProfile | undefined
  /** Looks up the profile `runtime.advisor.profile` names. */
  readonly profile?: (name: string) => RunModeProfile | undefined
}): RunModeState {
  const localOnly = parseLocalOnlyConfig(input.saved, input.env)
  const hybridBoundary = boundaryMode(input.saved, input.env) === 'hybrid'
  const worker = input.worker === undefined ? null : { profile: input.worker.name, model: input.worker.model, local: isLocalProfile(input.worker) }
  // A cloud advisor beside a local main agent is Hybrid led locally. A local
  // main agent with no advisor and without fully local mode, or with an
  // advisor that is itself local, is none of the modes: it shows as unset so
  // the person picks again.
  const advisor = cloudAdvisor(input.saved, input.env, input.profile)
  const mode: RunMode | null = worker === null ? null
    : worker.local ? (localOnly ? 'private' : advisor ? 'hybrid' : null)
    : hybridBoundary ? 'hybrid' : 'cloud'
  const lead: HybridLead | null = mode === 'hybrid' ? (worker?.local ? 'local' : 'cloud') : null
  const boundaryKey = (runtime: Runtime) => JSON.stringify([boundaryMode(runtime, input.env), runtime.boundary ?? null])
  const privacy = readRunModePrivacy(input.saved)
  const restartPending = localOnly !== parseLocalOnlyConfig(input.loaded, input.env)
    || boundaryKey(input.saved) !== boundaryKey(input.loaded)
    || parseAdvisorConfig({ ...input.saved }, { ...input.env }).profile !== parseAdvisorConfig({ ...input.loaded }, { ...input.env }).profile
    // The advisor's gate reads the ask scope when the runtime starts.
    || privacy.askScope !== readRunModePrivacy(input.loaded).askScope
  const lockedBy = [LOCAL_ONLY_ENV, DATA_BOUNDARY_ENV].filter(name => (input.env[name]?.trim() ?? '') !== '')
  return { mode, worker, lead, advisor: lead === 'local' ? advisor : null, privacy, localOnly, restartPending, lockedBy }
}

/** The advisor `runtime.advisor` names, when it is a cloud profile that exists; null otherwise. */
function cloudAdvisor(saved: Runtime, env: Env, lookup: ((name: string) => RunModeProfile | undefined) | undefined): RunModeState['advisor'] {
  let config: ReturnType<typeof parseAdvisorConfig>
  try { config = parseAdvisorConfig({ ...saved }, { ...env }) } catch { return null }
  if (!config.profile) return null
  const profile = lookup?.(config.profile)
  if (!profile || isLocalProfile(profile)) return null
  return { profile: profile.name, model: config.model ?? profile.model }
}

/**
 * The runtime settings after a change of mode. Private turns fully local mode
 * on. Hybrid led locally names the cloud advisor; Hybrid led from the cloud
 * turns the data boundary on in its own shape. Any other mode clears the
 * advisor's profile (fully local mode refuses it, and a cloud lead has no use
 * for it) and takes the Hybrid boundary off again. Everything else in
 * `runtime`, including the advisor's budget, is kept.
 */
export function applyRunMode(
  saved: Runtime,
  mode: RunMode,
  hybrid: { readonly lead: HybridLead; readonly advisor?: { readonly profile: string; readonly model: string } } = { lead: 'cloud' },
  privacy: Partial<RunModePrivacy> = {},
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...saved }
  if (privacy.askScope !== undefined) {
    next.escalation = { ...(isRecord(saved.escalation) ? saved.escalation : {}), ask_scope: privacy.askScope }
  }
  // Re-applying Hybrid led from the cloud keeps a stricter choice already saved.
  const cloudResults = privacy.cloudResults ?? readRunModePrivacy(saved).cloudResults
  delete next.local_only
  if (next.data_boundary === 'hybrid') {
    delete next.data_boundary
    delete next.boundary
  }
  if (isRecord(next.advisor)) {
    const advisor = { ...next.advisor }
    delete advisor.profile
    delete advisor.model
    if (Object.keys(advisor).length === 0) delete next.advisor
    else next.advisor = advisor
  }
  if (mode === 'private') next.local_only = true
  if (mode === 'hybrid' && hybrid.lead === 'local') {
    if (!hybrid.advisor) throw new ValidationError('advisor', 'Hybrid led locally needs a cloud advisor')
    next.advisor = { ...(isRecord(next.advisor) ? next.advisor : {}), profile: hybrid.advisor.profile, model: hybrid.advisor.model }
  } else if (mode === 'hybrid') {
    next.data_boundary = 'hybrid'
    next.boundary = { ...(isRecord(saved.boundary) ? saved.boundary : {}), ...HYBRID_BOUNDARY, cloud_results: cloudResults }
  }
  // The same checks the runtime applies on start, so a bad value is refused here.
  parseLocalOnlyConfig(next, {})
  parseAdvisorConfig(next, {})
  parseDataBoundaryConfig(next, {})
  return next
}

/**
 * Where subagents run in a mode (the Agent intelligence tiers). local-model answers
 * directly (thinking off) for light and balanced work, where a brief says
 * exactly what to do; smart keeps thinking, on the lead in Hybrid (local-model
 * itself when it leads). Cloud leaves every tier on the main model.
 */
export function runModeTiers(mode: RunMode, local: RunModeProfile | undefined, main: RunModeProfile | undefined): AgentIntelligenceConfig {
  if (mode === 'cloud') return {}
  if (!local) throw new ValidationError('mode', `${mode} needs local-model set up on this machine`)
  const fast = { model: local.model, provider_profile: local.name, reasoning_effort: 'off' }
  const smart = mode === 'hybrid' && main ? { model: main.model, provider_profile: main.name } : { model: local.model, provider_profile: local.name }
  return { default: 'balanced', light: fast, balanced: fast, smart }
}

export function parseRunMode(value: unknown): RunMode {
  if (typeof value === 'string' && (RUN_MODES as readonly string[]).includes(value)) return value as RunMode
  throw new ValidationError('mode', `must be one of ${RUN_MODES.join(', ')}`, value)
}

export function parseHybridLead(value: unknown): HybridLead {
  if (typeof value === 'string' && (HYBRID_LEADS as readonly string[]).includes(value)) return value as HybridLead
  throw new ValidationError('lead', `must be one of ${HYBRID_LEADS.join(', ')}`, value)
}

/** Read and write the `runtime` section of the daemon's config.json. */
export interface RuntimeSettingsFile {
  read(): Record<string, unknown>
  write(runtime: Readonly<Record<string, unknown>>): void
}

/**
 * The daemon config file. Only the `runtime` section is replaced; other
 * sections and unknown keys are kept. Written to a temporary file and renamed,
 * owner-only, since the file can hold API keys.
 */
export function runtimeSettingsFile(path: string): RuntimeSettingsFile {
  const document = (): Record<string, unknown> => {
    let raw: string
    try {
      raw = readFileSync(path, 'utf8')
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code === 'ENOENT') return {}
      throw error
    }
    if (raw.trim() === '') return {}
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed)) throw new ValidationError('config.json', 'must be a JSON object', path)
    return parsed
  }
  return {
    read() {
      const runtime = document().runtime
      return isRecord(runtime) ? { ...runtime } : {}
    },
    write(runtime) {
      const next = { ...document(), runtime }
      mkdirSync(dirname(path), { recursive: true })
      const temporary = `${path}.${process.pid}.tmp`
      writeFileSync(temporary, JSON.stringify(next, null, 2) + '\n', { mode: 0o600 })
      renameSync(temporary, path)
    },
  }
}

export function runModePayload(state: RunModeState): Record<string, unknown> {
  return {
    mode: state.mode,
    worker: state.worker,
    lead: state.lead,
    advisor: state.advisor,
    privacy: { ask_scope: state.privacy.askScope, cloud_results: state.privacy.cloudResults },
    local_only: state.localOnly,
    restart_pending: state.restartPending,
    locked_by: [...state.lockedBy],
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}
