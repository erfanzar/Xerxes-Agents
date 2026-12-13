// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { dlopen, FFIType, ptr } from 'bun:ffi'
import { readdirSync, readFileSync } from 'node:fs'
import { totalmem } from 'node:os'

import { atomicWriteText, readJson } from '../core/atomicFs.js'
import { isRecord } from '../core/parse.js'

export interface ProcessRow { readonly pid: number; readonly ppid: number; readonly command: string }
export interface MemoryGuardPorts {
  listProcesses(): Promise<readonly ProcessRow[]>
  hasChildren?(rootPid: number): boolean
  footprintBytes(pid: number): number | undefined
  kill(pid: number, signal: 'SIGTERM' | 'SIGKILL'): void
}
export interface MemoryGuardStop {
  readonly rootPid: number; readonly pids: readonly number[]; readonly command: string
  readonly bytes: number; readonly limitBytes: number; readonly at: number
}
export interface MemoryGuardOptions {
  readonly rootPid: number; readonly limitBytes: () => number; readonly ports: MemoryGuardPorts
  readonly onStop?: (stop: MemoryGuardStop) => void; readonly exclude?: () => ReadonlySet<number>; readonly graceMs?: number
}
export interface MemoryGuardSettings { readonly limitMb?: number }

const DEFAULT_GRACE_MS = 3_000
const DEFAULT_INTERVAL_MS = 2_000
const MAX_NOTES = 512
const notes = new Map<number, { readonly note: string; readonly at: number }>()
let lastSoftGcMs = 0

export const memoryGuardNote = (pid: number | undefined, startedAt: number): string | undefined => {
  const entry = pid === undefined ? undefined : notes.get(pid)
  return entry && entry.at >= startedAt ? entry.note : undefined
}

function rememberNote(pids: readonly number[], note: string, at: number): void {
  for (const pid of pids) { notes.delete(pid); notes.set(pid, { note, at }) }
  while (notes.size > MAX_NOTES) notes.delete(notes.keys().next().value!)
}

export const formatBytes = (bytes: number): string =>
  bytes >= 1024 ** 3 ? `${(bytes / 1024 ** 3).toFixed(1)} GB` : `${Math.round(bytes / 1024 ** 2)} MB`

export const memoryGuardStopNote = (stop: Pick<MemoryGuardStop, 'bytes' | 'limitBytes'>): string =>
  `[memory guard] Stopped: this command and the processes it started used ${formatBytes(stop.bytes)} of memory, `
  + `over the ${formatBytes(stop.limitBytes)} limit, so it was ended to keep the computer responsive. Do not rerun it `
  + 'unchanged: run less at once (one test file or batch per command), or find what keeps growing. The limit is '
  + 'set in Settings → General.'

export class MemoryGuard {
  private readonly stopping = new Set<number>()
  private timer: ReturnType<typeof setInterval> | undefined
  private running = false

  constructor(private readonly options: MemoryGuardOptions) {}

  async tick(): Promise<readonly MemoryGuardStop[]> {
    const limitBytes = this.options.limitBytes()
    if (!(limitBytes > 0)) return []
    if (this.options.ports.hasChildren && !this.options.ports.hasChildren(this.options.rootPid)) return []
    const rows = await this.options.ports.listProcesses()
    const children = new Map<number, number[]>()
    const commands = new Map<number, string>()
    for (const row of rows) {
      commands.set(row.pid, row.command)
      const list = children.get(row.ppid)
      if (list) list.push(row.pid); else children.set(row.ppid, [row.pid])
    }
    const excluded = this.options.exclude?.() ?? new Set<number>()
    const stops: MemoryGuardStop[] = []
    for (const rootPid of children.get(this.options.rootPid) ?? []) {
      if (excluded.has(rootPid) || this.stopping.has(rootPid)) continue
      const pids = subtree(rootPid, children)
      let bytes = 0, heaviest = rootPid, heaviestSize = -1
      for (const pid of pids) {
        const size = this.options.ports.footprintBytes(pid) ?? 0
        bytes += size
        if (size > heaviestSize) { heaviestSize = size; heaviest = pid }
      }
      if (bytes <= limitBytes) continue
      const stop: MemoryGuardStop = { rootPid, pids, command: commands.get(heaviest) ?? commands.get(rootPid) ?? '', bytes, limitBytes, at: Date.now() }
      this.stopTree(stop)
      stops.push(stop)
    }
    return stops
  }

  start(intervalMs = DEFAULT_INTERVAL_MS): () => void {
    if (!this.timer) {
      this.timer = setInterval(() => {
        if (this.running) return
        this.running = true
        void this.tick().catch(() => undefined).finally(() => { this.running = false })
      }, intervalMs)
      this.timer.unref?.()
    }
    return () => this.stop()
  }

  stop(): void { if (this.timer) clearInterval(this.timer); this.timer = undefined }

  private stopTree(stop: MemoryGuardStop): void {
    this.stopping.add(stop.rootPid)
    rememberNote(stop.pids, memoryGuardStopNote(stop), stop.at)
    const rev = [...stop.pids].reverse()
    for (const pid of rev) this.options.ports.kill(pid, 'SIGTERM')
    const escalate = setTimeout(() => {
      for (const pid of rev) this.options.ports.kill(pid, 'SIGKILL')
      this.stopping.delete(stop.rootPid)
    }, this.options.graceMs ?? DEFAULT_GRACE_MS)
    escalate.unref?.()
    this.options.onStop?.(stop)
  }
}

function subtree(rootPid: number, children: ReadonlyMap<number, readonly number[]>): number[] {
  const pids: number[] = [], queue = [rootPid], seen = new Set<number>()
  for (let i = 0; i < queue.length; i += 1) {
    const pid = queue[i]!
    if (seen.has(pid)) continue
    seen.add(pid)
    pids.push(pid)
    const kids = children.get(pid)
    if (kids) queue.push(...kids)
  }
  return pids
}

export const defaultMemoryLimitBytes = (totalBytes: number = totalmem()): number => Math.floor(totalBytes / 2)

export function resolveMemoryLimitBytes(
  settings: MemoryGuardSettings,
  env: Readonly<Record<string, string | undefined>> = process.env,
  totalBytes: number = totalmem(),
): number {
  const fromEnv = env.XERXES_COMMAND_MEMORY_LIMIT_MB?.trim()
  if (fromEnv !== undefined && /^\d+$/.test(fromEnv)) return Number(fromEnv) * 1024 * 1024
  return settings.limitMb !== undefined ? settings.limitMb * 1024 * 1024 : defaultMemoryLimitBytes(totalBytes)
}

export async function readMemoryGuardSettings(file: string): Promise<MemoryGuardSettings> {
  const value = await readJson(file)
  const limit = isRecord(value) ? value.limit_mb : undefined
  return typeof limit === 'number' && Number.isSafeInteger(limit) && limit >= 0 ? { limitMb: limit } : {}
}

export async function saveMemoryGuardSettings(file: string, limitMb: number | undefined): Promise<void> {
  if (limitMb !== undefined && (!Number.isSafeInteger(limitMb) || limitMb < 0)) throw new Error('limit_mb must be a whole number of megabytes, 0 or more')
  await atomicWriteText(file, `${JSON.stringify(limitMb === undefined ? {} : { limit_mb: limitMb })}\n`)
}

export const memoryGuardSupported = (platform: NodeJS.Platform = process.platform): boolean => platform === 'darwin' || platform === 'linux'

export function hostMemoryGuardPorts(platform: NodeJS.Platform = process.platform): MemoryGuardPorts {
  const darwin = platform === 'darwin' ? loadDarwinProcPorts() : undefined
  return {
    async listProcesses() {
      const child = Bun.spawn(['ps', '-A', '-o', 'pid=,ppid=,command='], { stdout: 'pipe', stderr: 'ignore', stdin: 'ignore' })
      const [text] = await Promise.all([new Response(child.stdout).text(), child.exited])
      const rows: ProcessRow[] = []
      for (const line of text.split('\n')) {
        const m = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line)
        if (m) rows.push({ pid: Number(m[1]), ppid: Number(m[2]), command: m[3]!.trim() })
      }
      return rows
    },
    ...(darwin ? { hasChildren: darwin.hasChildren } : platform === 'linux' ? { hasChildren: linuxHasChildren } : {}),
    footprintBytes: darwin ? darwin.footprintBytes : platform === 'linux' ? pid => linuxFootprint(pid) : () => undefined,
    kill(pid, signal) { try { process.kill(pid, signal) } catch { /* already gone */ } },
  }
}

export function triggerSoftGc(minIntervalMs = 15_000, nowMs: number = Date.now()): boolean {
  if (nowMs - lastSoftGcMs < minIntervalMs || typeof Bun === 'undefined' || typeof Bun.gc !== 'function') return false
  lastSoftGcMs = nowMs
  Bun.gc(false)
  return true
}

function loadDarwinProcPorts(): { readonly footprintBytes: (pid: number) => number | undefined; readonly hasChildren: (rootPid: number) => boolean } {
  try {
    const lib = dlopen('/usr/lib/libSystem.B.dylib', {
      proc_pid_rusage: { args: [FFIType.i32, FFIType.i32, FFIType.ptr], returns: FFIType.i32 },
      proc_listchildpids: { args: [FFIType.i32, FFIType.ptr, FFIType.i32], returns: FFIType.i32 },
    })
    const rusage = new BigUint64Array(64)
    const childPids = new Int32Array(4)
    return {
      footprintBytes: pid => (lib.symbols.proc_pid_rusage(pid, 4, ptr(rusage)) === 0 ? Number(rusage[9]) : undefined),
      hasChildren: rootPid => lib.symbols.proc_listchildpids(rootPid, ptr(childPids), childPids.byteLength) !== 0,
    }
  } catch {
    return { footprintBytes: () => undefined, hasChildren: () => true }
  }
}

function linuxHasChildren(rootPid: number): boolean {
  try {
    for (const tid of readdirSync(`/proc/${rootPid}/task`)) {
      if (readFileSync(`/proc/${rootPid}/task/${tid}/children`, 'utf8').trim().length > 0) return true
    }
    return false
  } catch { return true }
}

export function linuxFootprint(pid: number, read: (path: string) => string = p => readFileSync(p, 'utf8')): number | undefined {
  const kb = (path: string, pattern: RegExp): number | undefined => {
    try { const m = pattern.exec(read(path)); return m ? Number(m[1]) * 1024 : undefined } catch { return undefined }
  }
  return kb(`/proc/${pid}/smaps_rollup`, /^Pss:\s+(\d+)\s+kB/m) ?? kb(`/proc/${pid}/status`, /^RssAnon:\s+(\d+)\s+kB/m)
}
