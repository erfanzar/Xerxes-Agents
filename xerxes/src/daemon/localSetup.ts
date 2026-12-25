// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { randomUUID } from 'node:crypto'

const NO_ENGINE_HELP =
  'No local engine was found. Install one, in the order Xerxes prefers them: llama.cpp (`brew install llama.cpp`, ' +
  'v0.7.0 or newer for Ternary local-model 2 27B, build b11556 or newer for 2.5), mlx-lm on Apple silicon (`uv tool install mlx-lm`, 0.32.2 or newer), ' +
  'or LM Studio (https://lmstudio.ai). Then run `xerxes local setup` again.'
const ENGINE_LABELS: Record<LocalEngine, string> = { 'llama-server': 'llama.cpp', mlx: 'MLX', lmstudio: 'LM Studio' }
const PERCENT = /:\s(\d{1,3})% \(/

export type LocalCommandRunner = (argv: readonly string[], io: { stdout(text: string): void; stderr(text: string): void; readonly signal: AbortSignal }) => Promise<number>
export type LocalEngine = 'llama-server' | 'mlx' | 'lmstudio'
interface JobBase { readonly id: string; readonly startedAt: number; readonly step: string }
export type LocalSetupJob =
  | (JobBase & { readonly state: 'running'; readonly percent: number | null })
  | (JobBase & { readonly state: 'done'; readonly finishedAt: number; readonly result: Readonly<Record<string, unknown>> })
  | (JobBase & { readonly state: 'failed'; readonly finishedAt: number; readonly error: { readonly code: string; readonly message: string } })
  | (JobBase & { readonly state: 'cancelled'; readonly finishedAt: number })
export interface LocalStatus {
  readonly ready: boolean
  readonly engine: { readonly name: LocalEngine; readonly label: string; readonly found: boolean; readonly version: string | null; readonly newEnough: boolean | null }
  readonly model: { readonly id: string | null; readonly label: string | null; readonly bytes: number | null; readonly downloaded: boolean }
  readonly server: { readonly running: boolean; readonly port: number | null; readonly contextLength: number | null }
  readonly memoryBytes: number | null; readonly blocker: string | null
}
export interface LocalSetupJobsOptions {
  readonly run: LocalCommandRunner; readonly publish: (job: LocalSetupJob) => void
  readonly onSucceeded?: (result: Readonly<Record<string, unknown>>) => Promise<void>; readonly now?: () => number
}
export interface LocalSetupJobs {
  status(): Promise<{ ok: true; status: LocalStatus; job: LocalSetupJob | null } | { ok: false; code: string; error: string; job: LocalSetupJob | null }>
  start(): { ok: true; job: LocalSetupJob } | { ok: false; code: 'busy'; job: LocalSetupJob }
  cancel(): boolean; current(): LocalSetupJob | null
}

const rec = (v: unknown): Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v) ? v as Record<string, unknown> : {}
const text = (v: unknown): string | null => typeof v === 'string' && v.trim() !== '' ? v : null
const count = (v: unknown): number | null => typeof v === 'number' && Number.isFinite(v) && v >= 0 ? v : null
const errMsg = (e: unknown): string => e instanceof Error ? e.message : String(e)

export function parseCommandJson(stdout: string): { ok: true; payload: Record<string, unknown> } | { ok: false; code: string; message: string } {
  const line = stdout.trim().split('\n').filter(Boolean).at(-1)
  if (line === undefined) return { ok: false, code: 'NO_OUTPUT', message: 'The local command printed no result.' }
  let parsed: unknown
  try { parsed = JSON.parse(line) } catch { return { ok: false, code: 'BAD_OUTPUT', message: 'The local command printed a result that is not JSON.' } }
  const payload = rec(parsed)
  if (payload.ok === true) return { ok: true, payload }
  const err = rec(payload.error)
  return { ok: false, code: text(err.code) ?? 'FAILED', message: text(err.message) ?? 'The local command failed.' }
}

export function localStatusFromDoctor(payload: Readonly<Record<string, unknown>>): LocalStatus {
  const name: LocalEngine = payload.engine === 'mlx' || payload.engine === 'lmstudio' ? payload.engine : 'llama-server'
  const binary = rec(name === 'mlx' ? payload.mlx_server : name === 'lmstudio' ? payload.lms : payload.llama_server)
  const found = binary.found === true, newEnough = typeof binary.new_enough === 'boolean' ? binary.new_enough : null
  const version = name === 'mlx' ? text(binary.mlx_lm_version) : text(binary.version) ?? (count(binary.build) === null ? null : `build ${String(binary.build)}`)
  const model = rec(payload.model), server = rec(payload.server), selection = rec(payload.selection), label = ENGINE_LABELS[name]
  const downloaded = name === 'mlx' ? count(model.files_total) !== null && model.files_total !== 0 && model.files_verified === model.files_total
    : name === 'lmstudio' ? model.present === true : model.verified === true || (model.verified === null && model.present === true)
  // Setup installs llama.cpp itself where it can, so a missing or old one is only a blocker elsewhere.
  const installable = binary.installable === true
  const blocker = text(payload.unavailable) ?? (!downloaded ? text(rec(payload.disk).reason) : null) ?? (installable ? null : !found ? NO_ENGINE_HELP
    : newEnough === false ? `${label} ${version ?? ''} is older than this model needs. Update it (\`brew upgrade llama.cpp\` or \`uv tool upgrade mlx-lm\`), then check again.`.replace('  ', ' ')
      : null) ?? (selection.ok === false ? text(selection.reason) ?? 'No model fits this machine.' : null)
  return {
    ready: payload.ready === true, engine: { name, label, found, version, newEnough },
    model: { id: text(model.id), label: text(model.label), bytes: count(model.bytes), downloaded },
    server: { running: server.running === true, port: count(server.port), contextLength: count(server.context_length) },
    memoryBytes: count(rec(payload.hardware).total_mem_bytes), blocker,
  }
}

export function createLocalSetupJobs(options: LocalSetupJobsOptions): LocalSetupJobs {
  const now = options.now ?? Date.now
  let job: LocalSetupJob | null = null, controller: AbortController | null = null
  const set = (next: LocalSetupJob): void => { job = next; options.publish(next) }

  async function runSetup(id: string, startedAt: number, signal: AbortSignal): Promise<void> {
    let stdout = '', step = 'Starting…', percent: number | null = null, pending = '', exit: number
    const fail = (code: string, message: string) => set({ id, startedAt, state: 'failed', step, finishedAt: now(), error: { code, message } })
    const cancel = () => set({ id, startedAt, state: 'cancelled', step, finishedAt: now() })
    const onLine = (line: string): void => {
      const trimmed = line.trim()
      if (!trimmed || job?.id !== id || job.state !== 'running') return
      step = trimmed
      const m = PERCENT.exec(trimmed)
      percent = m === null ? (trimmed.startsWith('Download') ? percent : null) : Math.min(100, Number(m[1]))
      set({ id, startedAt, state: 'running', step, percent })
    }
    try {
      exit = await options.run(['setup', '--json'], {
        stdout: c => { stdout += c },
        stderr: c => { pending += c; for (let nl = pending.indexOf('\n'); nl >= 0; nl = pending.indexOf('\n')) { onLine(pending.slice(0, nl)); pending = pending.slice(nl + 1) } },
        signal,
      })
    } catch (e) { if (signal.aborted) cancel(); else fail('FAILED', errMsg(e)); return }
    if (pending.trim()) onLine(pending)
    if (signal.aborted) { cancel(); return }
    const p = parseCommandJson(stdout)
    if (!p.ok || exit !== 0) { fail(p.ok ? 'FAILED' : p.code, p.ok ? `Setup exited with status ${exit}.` : p.message); return }
    try { await options.onSucceeded?.(p.payload) }
    catch (e) { fail('MODE_NOT_APPLIED', `The local model is ready, but Xerxes could not switch to the mode you chose: ${errMsg(e)}`); return }
    set({ id, startedAt, state: 'done', step, finishedAt: now(), result: p.payload })
  }

  return {
    async status() {
      let stdout = ''
      try { await options.run(['doctor', '--json'], { stdout: c => { stdout += c }, stderr: () => {}, signal: new AbortController().signal }) }
      catch (e) { return { ok: false, code: 'FAILED', error: errMsg(e), job } }
      const p = parseCommandJson(stdout)
      return p.ok ? { ok: true, status: localStatusFromDoctor(p.payload), job } : { ok: false, code: p.code, error: p.message, job }
    },
    start() {
      if (job?.state === 'running') return { ok: false, code: 'busy', job }
      const id = randomUUID(), startedAt = now(), running = new AbortController()
      controller = running
      set({ id, startedAt, state: 'running', step: 'Starting…', percent: null })
      const started = job!
      void runSetup(id, startedAt, running.signal).finally(() => { if (controller === running) controller = null })
      return { ok: true, job: started }
    },
    cancel() { if (job?.state !== 'running' || !controller) return false; controller.abort(); return true },
    current: () => job,
  }
}

export const localSetupJobPayload = (job: LocalSetupJob | null): Record<string, unknown> | null => !job ? null : {
  id: job.id, state: job.state, step: job.step, started_at: job.startedAt,
  ...(job.state === 'running' ? { percent: job.percent } : { finished_at: job.finishedAt }),
  ...(job.state === 'done' ? { result: job.result } : {}), ...(job.state === 'failed' ? { error: job.error } : {}),
}

export const localStatusPayload = (s: LocalStatus): Record<string, unknown> => ({
  ready: s.ready, memory_bytes: s.memoryBytes, blocker: s.blocker,
  engine: { name: s.engine.name, label: s.engine.label, found: s.engine.found, version: s.engine.version, new_enough: s.engine.newEnough },
  model: { id: s.model.id, label: s.model.label, bytes: s.model.bytes, downloaded: s.model.downloaded },
  server: { running: s.server.running, port: s.server.port, context_length: s.server.contextLength },
})
