// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

export type ProcessSignal = number | NodeJS.Signals

const PROCESS_GROUPS_AVAILABLE = process.platform !== 'win32'
export const PROCESS_TREE_GRACE_MS = 2_000

export interface BunSubprocessLike {
  readonly exited: Promise<number>; readonly exitCode: number | null; readonly pid: number
  readonly signalCode?: string | null; kill(signal?: ProcessSignal): void
}

const SIGNAL_EXIT_CODES: Readonly<Record<string, number>> = {
  SIGHUP: 129, SIGINT: 130, SIGQUIT: 131, SIGABRT: 134, SIGKILL: 137, SIGTERM: 143,
  SIGSTOP: 159, SIGTSTP: 148, SIGPIPE: 141, SIGALRM: 142, SIGUSR1: 138, SIGUSR2: 140,
}

/** Exit status of a finished subprocess, or null while running. Maps signal deaths to 128+n. */
export function terminalExitCode(child: Pick<BunSubprocessLike, 'exitCode' | 'signalCode'>): number | null {
  const exit = normalizedExitCode(child.exitCode)
  if (exit !== null) return exit
  return typeof child.signalCode === 'string' && child.signalCode !== '' ? (SIGNAL_EXIT_CODES[child.signalCode] ?? -1) : null
}

export interface ProcessRecord {
  readonly command: string; readonly cwd: string | null; readonly metadata: Readonly<Record<string, unknown>>
  readonly name: string; readonly pid: number; readonly procId: string; readonly startedAt: number
}

export interface ProcessRegistrationOptions {
  readonly command?: string; readonly cwd?: string | null; readonly processGroupLeader?: boolean
  readonly metadata?: Readonly<Record<string, unknown>>; readonly name?: string
}

export interface ProcessRegistryOptions { readonly idFactory?: () => string; readonly now?: () => number }

const MAX_ID_ATTEMPTS = 100

/** In-memory registry for process handles started by background execution tools. */
export class ProcessRegistry {
  private readonly groupLeaders = new Set<string>()
  private readonly handles = new Map<string, BunSubprocessLike>()
  private readonly records = new Map<string, ProcessRecord>()
  private readonly idFactory: () => string
  private readonly now: () => number

  constructor(options: ProcessRegistryOptions = {}) {
    this.idFactory = options.idFactory ?? defaultProcessId
    this.now = options.now ?? (() => Date.now() / 1_000)
  }

  get size(): number { return this.records.size }

  register(proc: BunSubprocessLike, options: ProcessRegistrationOptions = {}): string {
    const pid = validatePid(proc.pid), procId = this.nextId(), startedAt = validateTimestamp(this.now())
    const record = freezeRecord({
      procId, pid, name: options.name?.trim() || `pid-${pid}`,
      command: options.command ?? '', cwd: options.cwd ?? null, metadata: { ...(options.metadata ?? {}) }, startedAt,
    })
    this.handles.set(procId, proc)
    if (options.processGroupLeader === true) this.groupLeaders.add(procId)
    this.records.set(procId, record)
    return procId
  }

  list(): ProcessRecord[] { return [...this.records.values()].map(freezeRecord) }
  get(procId: string): BunSubprocessLike | undefined { return this.handles.get(procId) }
  record(procId: string): ProcessRecord | undefined { const r = this.records.get(procId); return r === undefined ? undefined : freezeRecord(r) }
  poll(procId: string): number | null | undefined { const p = this.handles.get(procId); return p === undefined ? undefined : terminalExitCode(p) }

  async wait(procId: string, timeout?: number): Promise<number | null | undefined> {
    const proc = this.handles.get(procId)
    if (proc === undefined) return undefined
    const current = terminalExitCode(proc)
    if (current !== null) return current
    const ms = timeout === undefined ? undefined : (!Number.isFinite(timeout) || timeout < 0 ? 0 : Math.floor(timeout * 1_000))
    try {
      return ms === undefined ? normalizedExitCode(await proc.exited) : await raceTimeout(proc.exited.then(normalizedExitCode, () => null), ms, null)
    } catch { return null }
  }

  terminate(procId: string): boolean { return this.sendSignal(procId, 'SIGTERM') }
  kill(procId: string): boolean { return this.sendSignal(procId, 'SIGKILL') }
  signal(procId: string, signal: ProcessSignal): boolean { return this.sendSignal(procId, signal) }

  remove(procId: string): boolean {
    const present = this.handles.delete(procId); this.groupLeaders.delete(procId); this.records.delete(procId); return present
  }

  clear(): number {
    const count = this.records.size; this.handles.clear(); this.groupLeaders.clear(); this.records.clear(); return count
  }

  private nextId(): string {
    for (let i = 0; i < MAX_ID_ATTEMPTS; i += 1) {
      const candidate = this.idFactory().trim()
      if (!candidate) throw new TypeError('process id factory returned an empty identifier')
      if (!this.handles.has(candidate)) return candidate
    }
    throw new Error('process id factory produced too many duplicate identifiers')
  }

  private sendSignal(procId: string, signal: ProcessSignal): boolean {
    const proc = this.handles.get(procId)
    return proc !== undefined && terminalExitCode(proc) === null && deliverProcessSignal(proc, signal, this.groupLeaders.has(procId))
  }
}

/** Deliver a signal to a subprocess, targeting its POSIX process group when detached. */
export function deliverProcessSignal(child: BunSubprocessLike, signal: ProcessSignal, processGroupLeader: boolean): boolean {
  if (processGroupLeader && PROCESS_GROUPS_AVAILABLE) {
    try { process.kill(-child.pid, signal); return true } catch { /* fall through to direct child */ }
  }
  try { child.kill(signal); return true } catch { return false }
}

/** Terminate a detached subprocess and its process group, escalating SIGTERM -> SIGKILL then sweeping late forks. */
export async function terminateProcessSubtree(child: BunSubprocessLike, options: { readonly initialSignal?: ProcessSignal; readonly processGroupLeader?: boolean } = {}): Promise<void> {
  if (terminalExitCode(child) !== null) return
  const groupLeader = options.processGroupLeader ?? false, initialSignal = options.initialSignal ?? 'SIGTERM'
  deliverProcessSignal(child, initialSignal, groupLeader)
  if (initialSignal !== 'SIGKILL' && !(await exitedWithin(child, PROCESS_TREE_GRACE_MS))) deliverProcessSignal(child, 'SIGKILL', groupLeader)
  await sweepProcessGroupAfterExit(child)
}

/** SIGKILL whatever remains of a terminated child's process group, once. */
export async function sweepProcessGroupAfterExit(child: BunSubprocessLike): Promise<void> {
  if (!PROCESS_GROUPS_AVAILABLE) return
  await exitedWithin(child, PROCESS_TREE_GRACE_MS)
  try { process.kill(-child.pid, 'SIGKILL') } catch { /* ESRCH: group already gone */ }
}

const exitedWithin = (child: BunSubprocessLike, graceMs: number): Promise<boolean> =>
  terminalExitCode(child) !== null ? Promise.resolve(true) : raceTimeout(child.exited.then(() => true, () => true), graceMs, false)

let defaultRegistry: ProcessRegistry | undefined
export function getDefaultProcessRegistry(): ProcessRegistry { return (defaultRegistry ??= new ProcessRegistry()) }
export const getDefaultRegistry = getDefaultProcessRegistry

const defaultProcessId = (): string => crypto.randomUUID().replaceAll('-', '').slice(0, 12)
const normalizedExitCode = (v: number | null): number | null => typeof v === 'number' && Number.isFinite(v) ? v : null
const freezeRecord = (r: ProcessRecord): ProcessRecord => Object.freeze({ ...r, metadata: Object.freeze({ ...r.metadata }) })
const validatePid = (pid: number): number => { if (!Number.isInteger(pid) || pid < 1) throw new TypeError('process.pid must be a positive integer'); return pid }
const validateTimestamp = (v: number): number => { if (!Number.isFinite(v) || v < 0) throw new RangeError('process registry clock must return a non-negative finite epoch timestamp'); return v }

async function raceTimeout<T>(promise: Promise<T>, ms: number, fallback: T): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined
  try { return await Promise.race([promise, new Promise<T>(resolve => { timer = setTimeout(() => resolve(fallback), ms); timer.unref?.() })]) }
  finally { if (timer !== undefined) clearTimeout(timer) }
}
