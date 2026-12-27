// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isPlainObject, nonNegNum } from '../../client/wireSchema.js'
import type { LocalSetupJobView, LocalSetupThenView, LocalStatusView, RunModeName, RunModeView } from './types.js'

export function isMacPlatform(): boolean {
  if (typeof navigator !== 'undefined') {
    const info = `${navigator.platform ?? ''} ${navigator.userAgent ?? ''}`.trim()
    if (info) return /Mac|iPhone|iPad|iPod/i.test(info)
  }
  return typeof process !== 'undefined' && process.platform === 'darwin'
}

export const localMachineLabel = (capitalized = false): string => (isMacPlatform() ? (capitalized ? 'This Mac' : 'this Mac') : (capitalized ? 'This computer' : 'this computer'))
export const localMachineNoun = (capitalized = false): string => (isMacPlatform() ? 'Mac' : capitalized ? 'Computer' : 'computer')

export interface RunModeChoice { readonly mode: RunModeName; readonly label: string; readonly summary: string; readonly boundary: string }

export const runModeChoices = (machine = localMachineLabel()): ReadonlyArray<RunModeChoice> => [
  { mode: 'private', label: 'Local', summary: `A local model on ${machine} does all the work.`, boundary: 'Nothing leaves during a run.' },
  { mode: 'hybrid', label: 'Hybrid', summary: `A cloud model does the work; a local model on ${machine} handles what you keep private.`, boundary: 'It asks before it opens a file that looks sensitive. Private folders stay here; it gets only short answers about them.' },
  { mode: 'cloud', label: 'Cloud', summary: 'A cloud model does the work.', boundary: 'Task context may leave.' },
]

export const RUN_MODE_CHOICES: ReadonlyArray<RunModeChoice> = runModeChoices()

const rec = (v: unknown): Record<string, unknown> => (isPlainObject(v) ? v : {})
const nonEmpty = (v: unknown): string | null => (typeof v === 'string' && v.trim() !== '' ? v : null)
const countOf = (v: unknown): number | null => nonNegNum(v) ?? null

export function runModeView(result: Readonly<Record<string, unknown>>): RunModeView {
  const named = (value: unknown): RunModeView['mode'] => value === 'private' || value === 'hybrid' || value === 'cloud' ? value : null
  const mode = named(result.mode)
  const w = rec(result.worker), profile = nonEmpty(w.profile), adv = rec(result.advisor), priv = rec(result.privacy)
  // A runtime from before the lead choice reports none: its Hybrid was always led from the cloud.
  const lead = mode !== 'hybrid' ? null : result.lead === 'local' ? 'local' : 'cloud'
  const advisorProfile = nonEmpty(adv.profile)
  // A runtime from before private folders reports none: its Hybrid kept every file from the cloud model.
  const folders = Array.isArray(result.private_folders) ? result.private_folders.filter((f): f is string => typeof f === 'string') : null
  return {
    mode,
    worker: profile === null ? null : { profile, model: nonEmpty(w.model) ?? '', local: w.local === true },
    lead,
    advisor: lead === 'local' && advisorProfile !== null ? { profile: advisorProfile, model: nonEmpty(adv.model) ?? '' } : null,
    // Unknown or missing values read as Hybrid's defaults.
    privacy: { askScope: priv.ask_scope === 'task' ? 'task' : 'request', cloudResults: priv.cloud_results === 'withhold' ? 'withhold' : 'summary', allFiles: folders === null || priv.all_files === true, askSensitive: priv.ask_sensitive === true },
    privateFolders: folders,
    restartPending: result.restart_pending === true || result.restart_required === true,
    runningMode: result.running_mode === undefined ? mode : named(result.running_mode),
    lockedBy: Array.isArray(result.locked_by) ? result.locked_by.filter((n): n is string => typeof n === 'string') : [],
  }
}

export function localStatusView(raw: unknown): LocalStatusView | null {
  const s = rec(raw)
  if (Object.keys(s).length === 0) return null
  const e = rec(s.engine), m = rec(s.model), srv = rec(s.server)
  return {
    ready: s.ready === true,
    engine: { name: nonEmpty(e.name) ?? 'llama-server', label: nonEmpty(e.label) ?? 'llama.cpp', found: e.found === true, version: nonEmpty(e.version), newEnough: typeof e.new_enough === 'boolean' ? e.new_enough : null },
    model: { id: nonEmpty(m.id), label: nonEmpty(m.label), bytes: countOf(m.bytes), downloaded: m.downloaded === true },
    server: { running: srv.running === true, port: countOf(srv.port), contextLength: countOf(srv.context_length) },
    memoryBytes: countOf(s.memory_bytes),
    blocker: nonEmpty(s.blocker),
  }
}

export function localSetupJobView(raw: unknown): LocalSetupJobView | null {
  const j = rec(raw), id = nonEmpty(j.id)
  const state = j.state === 'running' || j.state === 'done' || j.state === 'failed' || j.state === 'cancelled' ? j.state : null
  return id === null || state === null ? null : { id, state, step: nonEmpty(j.step) ?? '', percent: state === 'running' ? countOf(j.percent) : null, error: nonEmpty(rec(j.error).message), code: nonEmpty(rec(j.error).code) ?? '' }
}

export function localSetupThenView(raw: unknown): LocalSetupThenView | null {
  const t = rec(raw), mode = t.mode === 'private' || t.mode === 'hybrid' ? t.mode : null
  if (mode === null) return null
  return { mode, lead: t.lead === 'local' || t.lead === 'cloud' ? t.lead : null, profile: nonEmpty(t.worker_profile), model: nonEmpty(t.worker_model) }
}

export const memoryGigabytes = (bytes: number): string => `${Math.round(bytes / 2 ** 30)} GB`
export const gigabytes = (bytes: number): string => `${(bytes / 1e9).toFixed(bytes >= 1e10 ? 0 : 1)} GB`
