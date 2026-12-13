// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { dirname } from 'node:path'
import type { AgentIntelligenceConfig } from '../agents/intelligence.js'
import { ValidationError } from '../core/errors.js'
import { parseAdvisorConfig } from '../runtime/advisorBudget.js'
import { LOCAL_ONLY_ENV, parseLocalOnlyConfig } from '../runtime/localOnly.js'
import type { DataTrust } from '../security/boundaryTypes.js'
import { deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'

export type RunMode = 'private' | 'hybrid' | 'cloud'
export const RUN_MODES: readonly RunMode[] = ['private', 'hybrid', 'cloud']
export const HYBRID_BOUNDARY: Readonly<Record<string, unknown>> = Object.freeze({ private_paths: ['**'], cloud_results: 'summary', approve_outbound: 'off' })
const DATA_BOUNDARY_ENV = 'XERXES_DATA_BOUNDARY'

type Env = Readonly<Record<string, string | undefined>>
type Runtime = Readonly<Record<string, unknown>>

export interface RunModeProfile { readonly name: string; readonly model: string; readonly base_url?: string; readonly data_trust?: DataTrust }
export interface RunModeState {
  readonly mode: RunMode | null
  readonly worker: { readonly profile: string; readonly model: string; readonly local: boolean } | null
  readonly localOnly: boolean; readonly restartPending: boolean; readonly lockedBy: readonly string[]
}
export interface RuntimeSettingsFile { read(): Record<string, unknown>; write(runtime: Readonly<Record<string, unknown>>): void }

const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
export const isLocalProfile = (profile: Pick<RunModeProfile, 'base_url' | 'data_trust'>): boolean => deriveDataTrust(profile) === 'local'
const boundaryMode = (runtime: Runtime, env: Env): string => { try { return parseDataBoundaryConfig({ ...runtime }, { ...env }).mode } catch { return 'invalid' } }

export function readRunMode(input: { readonly saved: Runtime; readonly loaded: Runtime; readonly env: Env; readonly worker: RunModeProfile | undefined }): RunModeState {
  const localOnly = parseLocalOnlyConfig(input.saved, input.env)
  const worker = input.worker === undefined ? null : { profile: input.worker.name, model: input.worker.model, local: isLocalProfile(input.worker) }
  const mode: RunMode | null = worker === null ? null
    : worker.local ? (localOnly ? 'private' : null)
    : boundaryMode(input.saved, input.env) === 'hybrid' ? 'hybrid' : 'cloud'
  const bKey = (rt: Runtime) => JSON.stringify([boundaryMode(rt, input.env), rt.boundary ?? null])
  const restartPending = localOnly !== parseLocalOnlyConfig(input.loaded, input.env)
    || bKey(input.saved) !== bKey(input.loaded)
    || parseAdvisorConfig({ ...input.saved }, { ...input.env }).profile !== parseAdvisorConfig({ ...input.loaded }, { ...input.env }).profile
  return { mode, worker, localOnly, restartPending, lockedBy: [LOCAL_ONLY_ENV, DATA_BOUNDARY_ENV].filter(name => (input.env[name]?.trim() ?? '') !== '') }
}

export function applyRunMode(saved: Runtime, mode: RunMode): Record<string, unknown> {
  const next: Record<string, unknown> = { ...saved }
  delete next.local_only
  if (next.data_boundary === 'hybrid') { delete next.data_boundary; delete next.boundary }
  if (isRecord(next.advisor)) {
    const { profile: _p, model: _m, ...rest } = next.advisor
    if (Object.keys(rest).length === 0) delete next.advisor
    else next.advisor = rest
  }
  if (mode === 'private') next.local_only = true
  if (mode === 'hybrid') { next.data_boundary = 'hybrid'; next.boundary = { ...(isRecord(saved.boundary) ? saved.boundary : {}), ...HYBRID_BOUNDARY } }
  parseLocalOnlyConfig(next, {})
  parseAdvisorConfig(next, {})
  parseDataBoundaryConfig(next, {})
  return next
}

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

export const runModePayload = (s: RunModeState): Record<string, unknown> =>
  ({ mode: s.mode, worker: s.worker, local_only: s.localOnly, restart_pending: s.restartPending, locked_by: [...s.lockedBy] })
