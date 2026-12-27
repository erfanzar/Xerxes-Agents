// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/**
 * Run modes, as one setting each:
 *
 *   private  local-model does the work and `runtime.local_only` is on: nothing
 *            but this machine is reachable during a run
 *   hybrid   one of two leads:
 *            - cloud (the default): a cloud model does the work, files
 *              included, except in the folders the person keeps private
 *              (`runtime.private_folders`), which local-model agents handle
 *              here, their replies reaching it as capped summaries. The
 *              person can keep every file private instead
 *            - local: local-model leads and does the work here, and a cloud
 *              model is its advisor (`runtime.advisor`), asked only through
 *              the escalation card, which says what would leave
 *   cloud    a cloud model does the work; private folders stay closed to it
 */

import { mkdirSync, readFileSync, realpathSync, renameSync, statSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, sep } from 'node:path'
import type { AgentIntelligenceConfig } from '../agents/intelligence.js'
import { ValidationError } from '../core/errors.js'
import { parseAdvisorConfig } from '../runtime/advisorBudget.js'
import { parseEscalationAskScope, type EscalationAskScope } from '../runtime/escalationPolicy.js'
import { LOCAL_ONLY_ENV, parseLocalOnlyConfig } from '../runtime/localOnly.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { ALL_FILES_BOUNDARY, deriveDataTrust, HYBRID_BOUNDARY, HYBRID_BOUNDARY_DEFAULTS, parseDataBoundaryConfig, parsePrivateFolders, type CloudResults } from '../security/dataBoundary.js'

export type RunMode = 'private' | 'hybrid' | 'cloud'
export const RUN_MODES: readonly RunMode[] = ['private', 'hybrid', 'cloud']
/** Who leads a Hybrid task: a cloud model (the default) or local-model on this machine. */
export type HybridLead = 'local' | 'cloud'
export const HYBRID_LEADS: readonly HybridLead[] = ['local', 'cloud']
export const DEFAULT_HYBRID_LEAD: HybridLead = 'cloud'
export { ALL_FILES_BOUNDARY, HYBRID_BOUNDARY, HYBRID_BOUNDARY_DEFAULTS } from '../security/dataBoundary.js'
const DATA_BOUNDARY_ENV = 'XERXES_DATA_BOUNDARY'

type Env = Readonly<Record<string, string | undefined>>
type Runtime = Readonly<Record<string, unknown>>

export interface RunModeProfile { readonly name: string; readonly model: string; readonly base_url?: string; readonly data_trust?: DataTrust }
export interface RunModeState {
  readonly mode: RunMode | null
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
  /** Folders no cloud model opens, whatever the mode, by their full path. */
  readonly privateFolders: readonly string[]
  readonly localOnly: boolean; readonly restartPending: boolean; readonly lockedBy: readonly string[]
  /** The mode the running service still works by: another one than `mode` while a change waits for a restart. */
  readonly runningMode: RunMode | null
}
export interface RunModePrivacy {
  readonly askScope: EscalationAskScope
  /** `summary`: replies cut to a few KB (Hybrid's default); `withhold`: nothing but that the work finished. */
  readonly cloudResults: CloudResults
  /** Hybrid keeps every file from the cloud lead, not only the private folders. Kept across modes. */
  readonly allFiles: boolean
  /** The cloud lead asks before it opens a file that looks sensitive (`runtime.sensitive_files`). Kept across modes. */
  readonly askSensitive: boolean
}
export interface RuntimeSettingsFile { read(): Record<string, unknown>; write(runtime: Readonly<Record<string, unknown>>): void }

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
export const isLocalProfile = (profile: Pick<RunModeProfile, 'base_url' | 'data_trust'>): boolean => deriveDataTrust(profile) === 'local'
const boundaryMode = (runtime: Runtime, env: Env): string => { try { return parseDataBoundaryConfig({ ...runtime }, { ...env }).mode } catch { return 'invalid' } }

/** Hybrid's privacy choices as saved; unset or unreadable values read as Hybrid's defaults. */
export function readRunModePrivacy(saved: Runtime): RunModePrivacy {
  let askScope: EscalationAskScope = 'request'
  try { askScope = parseEscalationAskScope({ ...saved }) } catch { /* the runtime refuses it on start; report the default */ }
  const boundary = isRecord(saved.boundary) ? saved.boundary : {}
  // Hybrid from before private folders kept every file from the lead; those settings still say so.
  const allFiles = saved.private_all_files === true || (saved.data_boundary === 'hybrid' && Array.isArray(boundary.private_paths) && boundary.private_paths.includes('**'))
  return { askScope, cloudResults: boundary.cloud_results === 'withhold' ? 'withhold' : 'summary', allFiles, askSensitive: saved.sensitive_files !== 'allow' }
}
const readPrivateFolders = (saved: Runtime): readonly string[] => { try { return parsePrivateFolders(saved.private_folders) } catch { return [] } }

/** The advisor `runtime.advisor` names, when it is a cloud profile that exists; null otherwise. */
function cloudAdvisor(saved: Runtime, env: Env, lookup: ((name: string) => RunModeProfile | undefined) | undefined): RunModeState['advisor'] {
  let config: ReturnType<typeof parseAdvisorConfig>
  try { config = parseAdvisorConfig({ ...saved }, { ...env }) } catch { return null }
  if (!config.profile) return null
  const profile = lookup?.(config.profile)
  if (!profile || isLocalProfile(profile)) return null
  return { profile: profile.name, model: config.model ?? profile.model }
}

export function readRunMode(input: {
  readonly saved: Runtime; readonly loaded: Runtime; readonly env: Env; readonly worker: RunModeProfile | undefined
  /** Looks up the profile `runtime.advisor.profile` names. */
  readonly profile?: (name: string) => RunModeProfile | undefined
}): RunModeState {
  const localOnly = parseLocalOnlyConfig(input.saved, input.env)
  const worker = input.worker === undefined ? null : { profile: input.worker.name, model: input.worker.model, local: isLocalProfile(input.worker) }
  // A cloud advisor beside a local main agent is Hybrid led locally. A local
  // main agent with no cloud advisor and without fully local mode is none of
  // the modes: it shows as unset so the person picks again.
  const advisor = cloudAdvisor(input.saved, input.env, input.profile)
  const modeUnder = (runtime: Runtime): RunMode | null => worker === null ? null
    : parseLocalOnlyConfig(runtime, input.env) ? 'private'
    : boundaryMode(runtime, input.env) === 'hybrid' || cloudAdvisor(runtime, input.env, input.profile) ? 'hybrid' : 'cloud'
  const mode: RunMode | null = worker === null ? null
    : worker.local ? (localOnly ? 'private' : advisor ? 'hybrid' : null)
    : boundaryMode(input.saved, input.env) === 'hybrid' ? 'hybrid' : 'cloud'
  const lead: HybridLead | null = mode === 'hybrid' ? (worker?.local ? 'local' : 'cloud') : null
  const privacy = readRunModePrivacy(input.saved)
  const bKey = (rt: Runtime) => JSON.stringify([boundaryMode(rt, input.env), rt.boundary ?? null])
  const restartPending = localOnly !== parseLocalOnlyConfig(input.loaded, input.env)
    || bKey(input.saved) !== bKey(input.loaded)
    || parseAdvisorConfig({ ...input.saved }, { ...input.env }).profile !== parseAdvisorConfig({ ...input.loaded }, { ...input.env }).profile
    // The advisor's gate reads the ask scope when the runtime starts.
    || privacy.askScope !== readRunModePrivacy(input.loaded).askScope
  return { mode, worker, lead, advisor: lead === 'local' ? advisor : null, privacy, privateFolders: readPrivateFolders(input.saved), localOnly, restartPending, runningMode: restartPending ? modeUnder(input.loaded) : mode, lockedBy: [LOCAL_ONLY_ENV, DATA_BOUNDARY_ENV].filter(name => (input.env[name]?.trim() ?? '') !== '') }
}

/**
 * The runtime settings after a change of mode. Private turns fully local mode
 * on. Hybrid led locally names the cloud advisor; Hybrid led from the cloud
 * turns the data boundary on in its own shape. Any other mode clears the
 * advisor's profile and takes the Hybrid boundary off again. Everything else
 * in `runtime`, including the advisor's budget and the private folders, is kept.
 */
export function applyRunMode(
  saved: Runtime,
  mode: RunMode,
  hybrid: { readonly lead: HybridLead; readonly advisor?: { readonly profile: string; readonly model: string } } = { lead: 'cloud' },
  privacy: Partial<RunModePrivacy> = {},
): Record<string, unknown> {
  const next: Record<string, unknown> = { ...saved }
  if (privacy.askScope !== undefined) next.escalation = { ...(isRecord(saved.escalation) ? saved.escalation : {}), ask_scope: privacy.askScope }
  // Re-applying Hybrid led from the cloud keeps a stricter choice already saved.
  const before = readRunModePrivacy(saved), cloudResults = privacy.cloudResults ?? before.cloudResults, allFiles = privacy.allFiles ?? before.allFiles
  if (allFiles) next.private_all_files = true
  else delete next.private_all_files
  if (privacy.askSensitive === false) next.sensitive_files = 'allow'
  else if (privacy.askSensitive) delete next.sensitive_files
  delete next.local_only
  if (next.data_boundary === 'hybrid') { delete next.data_boundary; delete next.boundary }
  if (isRecord(next.advisor)) {
    const { profile: _p, model: _m, ...rest } = next.advisor
    if (Object.keys(rest).length === 0) delete next.advisor
    else next.advisor = rest
  }
  if (mode === 'private') next.local_only = true
  if (mode === 'hybrid' && hybrid.lead === 'local') {
    if (!hybrid.advisor) throw new ValidationError('advisor', 'Hybrid led locally needs a cloud advisor')
    next.advisor = { ...(isRecord(next.advisor) ? next.advisor : {}), profile: hybrid.advisor.profile, model: hybrid.advisor.model }
  } else if (mode === 'hybrid') {
    next.data_boundary = 'hybrid'
    // Everything but what the choice itself decides is kept from a boundary already there.
    const { private_paths: _paths, commands: _commands, ...rest } = isRecord(saved.boundary) ? saved.boundary : {}
    next.boundary = { ...HYBRID_BOUNDARY_DEFAULTS, ...rest, ...(allFiles ? ALL_FILES_BOUNDARY : HYBRID_BOUNDARY), cloud_results: cloudResults }
  }
  parseLocalOnlyConfig(next, {})
  parseAdvisorConfig(next, {})
  parseDataBoundaryConfig(next, {})
  return next
}

/**
 * Who does an agent's work. `cloudWorks`: in Hybrid the cloud model works on files itself, so only `light`
 * agents run here, for the private folders, and any other agent runs on the chat's own model.
 */
export function runModeTiers(mode: RunMode, local: RunModeProfile | undefined, main: RunModeProfile | undefined, cloudWorks = false): AgentIntelligenceConfig {
  if (mode === 'cloud') return {}
  if (!local) throw new ValidationError('mode', `${mode} needs local-model set up on this machine`)
  const fast = { model: local.model, provider_profile: local.name, reasoning_effort: 'off' }
  if (mode === 'hybrid' && main && cloudWorks) {
    const cloud = { model: main.model, provider_profile: main.name }
    // How much a helper for the private folders thinks is set where it runs: limited, never off.
    return { default: 'inherit', light: { model: local.model, provider_profile: local.name }, balanced: cloud, smart: cloud }
  }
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

export function runtimeSettingsFile(path: string): RuntimeSettingsFile {
  const load = (): Record<string, unknown> => {
    let raw: string
    try { raw = readFileSync(path, 'utf8') } catch (e) { if ((e as NodeJS.ErrnoException).code === 'ENOENT') return {}; throw e }
    if (raw.trim() === '') return {}
    const parsed: unknown = JSON.parse(raw)
    if (!isRecord(parsed)) throw new ValidationError('config.json', 'must be a JSON object', path)
    return parsed
  }
  return {
    read: () => { const rt = load().runtime; return isRecord(rt) ? { ...rt } : {} },
    write: runtime => {
      const next = { ...load(), runtime }
      mkdirSync(dirname(path), { recursive: true })
      const tmp = `${path}.${process.pid}.tmp`
      writeFileSync(tmp, JSON.stringify(next, null, 2) + '\n', { mode: 0o600 })
      renameSync(tmp, path)
    },
  }
}

/** The settings a chat reads anew for each message, so changing them needs no restart. */
export const LIVE_BOUNDARY_KEYS = ['data_boundary', 'boundary', 'private_folders', 'private_all_files', 'sensitive_files'] as const

/**
 * The person's folders after adding and removing some. One inside another stays listed on its own, so opening
 * the outer one again never opens it as well.
 */
export function changePrivateFolders(saved: Runtime, add: readonly string[], remove: readonly string[], home = homedir()): string[] {
  const gone = new Set(parsePrivateFolders(remove))
  const added = parsePrivateFolders(add).map(folder => {
    let path: string
    try { path = realpathSync.native(folder); if (!statSync(path).isDirectory()) throw new Error('not a folder') } catch { throw new ValidationError('private_folders', 'There is no such folder.', folder) }
    // Xerxes, its models and the programs it runs live under the home folder, so that one cannot be closed.
    if (home === path || home.startsWith(path.endsWith(sep) ? path : path + sep)) throw new ValidationError('private_folders', 'Choose a folder inside your home folder. To close everything, turn on “Keep every file private” in Hybrid.', folder)
    return path
  })
  return parsePrivateFolders([...parsePrivateFolders(saved.private_folders).filter(f => !gone.has(f)), ...added]).sort((a, b) => a.localeCompare(b))
}

export const runModePayload = (s: RunModeState): Record<string, unknown> =>
  ({
    mode: s.mode, worker: s.worker, lead: s.lead, advisor: s.advisor,
    privacy: { ask_scope: s.privacy.askScope, cloud_results: s.privacy.cloudResults, all_files: s.privacy.allFiles, ask_sensitive: s.privacy.askSensitive }, private_folders: [...s.privateFolders], local_only: s.localOnly, restart_pending: s.restartPending, running_mode: s.runningMode, locked_by: [...s.lockedBy] })
