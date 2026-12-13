// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'
import type { ObservationHosts } from '../hub/supervisor/abilities/observations.js'

const MAX_OUTPUT_BYTES = 64 * 1024
const MAX_READ_BYTES = 4 * 1024
const MAX_DEVICES = 64
const DEFAULT_TIMEOUT_MS = 5000
const MAX_TIMEOUT_MS = 5000
const MIB = 1024 * 1024
const SCRUBBED_ENV: Readonly<Record<string, string>> = Object.freeze({
  PATH: '/usr/local/nvidia/bin:/usr/local/cuda/bin:/opt/rocm/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin',
  LC_ALL: 'C', LANG: 'C',
})
const CTRL_RE = /[\0-\x1f\x7f]+/g, NA_RE = /^\[?(?:n\/a|not supported)\]?$/i, CARD_RE = /^card(\d+)$/i, ACCEL_DEV_RE = /^accel(\d+)$/, PAGE_SIZE_RE = /page size of (\d+) bytes/i
const VM_PAGE_RES = [/^Pages active:\s*(\d+)\.?$/im, /^Pages wired down:\s*(\d+)\.?$/im, /^Pages occupied by compressor:\s*(\d+)\.?$/im] as const

export type AcceleratorVendor = 'nvidia' | 'amd' | 'apple' | 'google'
export type AcceleratorKind = 'gpu' | 'tpu'
export type AcceleratorDevice = {
  readonly vendor: AcceleratorVendor; readonly kind: AcceleratorKind; readonly index: number; readonly name: string
  readonly memory_used_mib?: number; readonly memory_total_mib?: number; readonly utilization_percent?: number
  readonly temperature_c?: number; readonly unified_memory?: boolean; readonly device_path?: string
  readonly tpu_name?: string; readonly tpu_task_id?: string
}
export type AcceleratorProbeResult = {
  readonly available: boolean; readonly accelerators: readonly AcceleratorDevice[]
  readonly host_platform: string; readonly probed: readonly string[]; readonly note?: string
}
export type AcceleratorCommandOutput = { readonly stdout: string; readonly exitCode: number; readonly truncated?: boolean }
export type AcceleratorCommandRunner = (argv: readonly string[], options: { readonly env: Readonly<Record<string, string>>; readonly signal: AbortSignal }) => Promise<AcceleratorCommandOutput>
export type AcceleratorProbeOptions = {
  readonly run?: AcceleratorCommandRunner; readonly platform?: NodeJS.Platform; readonly env?: Readonly<Record<string, string | undefined>>
  readonly readFile?: (path: string, signal?: AbortSignal) => Promise<string | undefined>; readonly listDir?: (path: string) => Promise<readonly string[]>; readonly timeoutMs?: number
}

const sanitizeLabel = (value: string | undefined, maxLength = 128): string | undefined => {
  if (value === undefined) return undefined
  const cleaned = value.replace(CTRL_RE, ' ').trim()
  return cleaned === '' ? undefined : cleaned.length > maxLength ? cleaned.slice(0, maxLength) : cleaned
}
const parseOptionalNumber = (raw: string | undefined): number | undefined => {
  const trimmed = raw?.trim()
  if (!trimmed || NA_RE.test(trimmed)) return undefined
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : undefined
}
const parseNonNegativeNumber = (raw: string | undefined): number | undefined => { const v = parseOptionalNumber(raw); return v !== undefined && v >= 0 ? v : undefined }
const isPlainRecord = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value)

async function defaultRunCommand(argv: readonly string[], options: { readonly env: Readonly<Record<string, string>>; readonly signal: AbortSignal }): Promise<AcceleratorCommandOutput> {
  options.signal.throwIfAborted()
  let child: ReturnType<typeof Bun.spawn>
  try { child = Bun.spawn([...argv], { stdin: 'ignore', stdout: 'pipe', stderr: 'pipe', env: { ...options.env } }) }
  catch { return { stdout: '', exitCode: -1 } }
  const abort = () => { try { child.kill('SIGKILL') } catch { /* already exited */ } }
  options.signal.addEventListener('abort', abort, { once: true })
  if (options.signal.aborted) abort()
  let used = 0, truncated = false
  const consume = async (stream: ReadableStream<Uint8Array> | number | undefined): Promise<string> => {
    if (stream === undefined || typeof stream === 'number') return ''
    const chunks: Uint8Array[] = [], reader = stream.getReader()
    try {
      while (true) {
        const { done, value: chunk } = await reader.read()
        if (done) break
        const remaining = Math.max(0, MAX_OUTPUT_BYTES - used)
        chunks.push(chunk.subarray(0, remaining)); used += Math.min(remaining, chunk.length)
        if (chunk.length > remaining) { truncated = true; abort(); await reader.cancel(); break }
      }
    } finally { reader.releaseLock() }
    return Buffer.concat(chunks).toString('utf8')
  }
  try {
    const [stdout, , exitCode] = await Promise.all([consume(child.stdout), consume(child.stderr), child.exited])
    options.signal.throwIfAborted()
    return { stdout, exitCode, ...(truncated ? { truncated: true } : {}) }
  } finally { options.signal.removeEventListener('abort', abort); if (child.exitCode === null) abort() }
}

async function defaultReadFile(path: string, signal?: AbortSignal): Promise<string | undefined> {
  signal?.throwIfAborted()
  try {
    const file = Bun.file(path)
    if (!(await file.exists())) return undefined
    const bytes = new Uint8Array(await file.slice(0, MAX_READ_BYTES).arrayBuffer())
    return bytes.includes(0) ? undefined : new TextDecoder().decode(bytes)
  } catch { return undefined }
}

const defaultListDir = async (path: string): Promise<readonly string[]> => { try { return await readdir(path) } catch { return [] } }

export function parseNvidiaSmiCsv(stdout: string): readonly AcceleratorDevice[] {
  const devices: AcceleratorDevice[] = []
  for (const rawLine of stdout.split(/\r?\n/)) {
    if (devices.length >= MAX_DEVICES) break
    const line = rawLine.trim()
    if (!line) continue
    const parts = line.split(',')
    if (parts.length < 6) continue
    const indexRaw = parts[0]?.trim()
    const index = indexRaw && /^\d+$/.test(indexRaw) ? Number.parseInt(indexRaw, 10) : undefined
    const name = sanitizeLabel(parts.slice(1, parts.length - 4).join(','))
    if (index === undefined || !Number.isSafeInteger(index) || name === undefined) continue
    const memUsed = parseNonNegativeNumber(parts[parts.length - 4]), memTotal = parseNonNegativeNumber(parts[parts.length - 3])
    const util = parseNonNegativeNumber(parts[parts.length - 2]), temp = parseOptionalNumber(parts[parts.length - 1])
    devices.push({
      vendor: 'nvidia', kind: 'gpu', index, name,
      ...(memUsed === undefined ? {} : { memory_used_mib: Math.round(memUsed) }),
      ...(memTotal === undefined ? {} : { memory_total_mib: Math.round(memTotal) }),
      ...(util === undefined ? {} : { utilization_percent: Math.min(100, Math.round(util)) }),
      ...(temp === undefined ? {} : { temperature_c: Math.round(temp) }),
    })
  }
  return devices
}

export function parseRocmSmiJson(stdout: string): readonly AcceleratorDevice[] {
  const trimmed = stdout.trim()
  if (!trimmed) return []
  let parsed: unknown
  try { parsed = JSON.parse(trimmed) } catch { return [] }
  if (!isPlainRecord(parsed)) return []
  const devices: AcceleratorDevice[] = []
  for (const [cardKey, entry] of Object.entries(parsed)) {
    if (devices.length >= MAX_DEVICES) break
    const cardMatch = CARD_RE.exec(cardKey)
    if (!cardMatch || !isPlainRecord(entry)) continue
    const index = Number.parseInt(cardMatch[1] ?? '0', 10)
    if (!Number.isSafeInteger(index) || index < 0) continue
    let memUsedMib: number | undefined, memTotalMib: number | undefined, util: number | undefined, temp: number | undefined, series: string | undefined, model: string | undefined, recognized = 0
    for (const [key, rawValue] of Object.entries(entry)) {
      const strValue = typeof rawValue === 'number' ? String(rawValue) : typeof rawValue === 'string' ? rawValue : undefined
      if (strValue === undefined) continue
      const lower = key.toLowerCase()
      if (lower.includes('vram') && (lower.includes('used') || lower.includes('total'))) {
        const n = parseNonNegativeNumber(strValue)
        if (n !== undefined) { const mib = lower.includes('(b)') ? Math.round(n / MIB) : Math.round(n); if (lower.includes('used')) memUsedMib = mib; else memTotalMib = mib; recognized += 1 }
      } else if (lower.includes('gpu use')) {
        const n = parseNonNegativeNumber(strValue.replace(/%$/, '')); if (n !== undefined) { util = Math.min(100, Math.round(n)); recognized += 1 }
      } else if (lower.includes('temperature') && lower.includes('(c)') && temp === undefined) {
        const n = parseOptionalNumber(strValue); if (n !== undefined) { temp = Math.round(n); recognized += 1 }
      } else if (lower === 'card series' || lower === 'product name') series = sanitizeLabel(strValue)
      else if (lower === 'card model') model = sanitizeLabel(strValue)
    }
    if (recognized === 0 && series === undefined && model === undefined) continue
    devices.push({
      vendor: 'amd', kind: 'gpu', index, name: series ?? (model !== undefined ? `AMD ROCm GPU (${model})` : `AMD ROCm GPU (${cardKey})`),
      ...(memUsedMib === undefined ? {} : { memory_used_mib: memUsedMib }), ...(memTotalMib === undefined ? {} : { memory_total_mib: memTotalMib }),
      ...(util === undefined ? {} : { utilization_percent: util }), ...(temp === undefined ? {} : { temperature_c: temp }),
    })
  }
  return devices
}

export function parseVmStatUsedBytes(stdout: string): number | undefined {
  const pageSize = Number.parseInt(PAGE_SIZE_RE.exec(stdout)?.[1] ?? '0', 10)
  if (!Number.isSafeInteger(pageSize) || pageSize <= 0) return undefined
  let totalPages = 0
  for (const re of VM_PAGE_RES) { const n = Number.parseInt(re.exec(stdout)?.[1] ?? '0', 10); if (Number.isSafeInteger(n) && n >= 0) totalPages += n }
  return totalPages > 0 ? totalPages * pageSize : undefined
}

/** Bounded, shell-free, scrubbed-env hardware accelerator probe for Tier-A `machine.health` observations. */
export function createAcceleratorProbeHost(options: AcceleratorProbeOptions = {}): NonNullable<ObservationHosts['accelerators']> {
  const run = options.run ?? defaultRunCommand, platform = options.platform ?? process.platform, envSource = options.env ?? process.env
  const readFile = options.readFile ?? defaultReadFile, listDir = options.listDir ?? defaultListDir
  const timeoutMs = options.timeoutMs !== undefined && Number.isFinite(options.timeoutMs) ? Math.max(1, Math.min(MAX_TIMEOUT_MS, Math.floor(options.timeoutMs))) : DEFAULT_TIMEOUT_MS

  return async (signal?: AbortSignal): Promise<AcceleratorProbeResult> => {
    signal?.throwIfAborted()
    const deadline = AbortSignal.timeout(timeoutMs), bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
    const accelerators: AcceleratorDevice[] = [], probed: string[] = []
    let timedOut = false

    const safeRun = async (argv: readonly string[]): Promise<AcceleratorCommandOutput | undefined> => {
      signal?.throwIfAborted()
      if (deadline.aborted) { timedOut = true; return undefined }
      try {
        const output = await run(argv, { env: SCRUBBED_ENV, signal: bounded })
        signal?.throwIfAborted()
        if (deadline.aborted) { timedOut = true; return undefined }
        return output
      } catch (error) { if (signal?.aborted) throw error; if (deadline.aborted) timedOut = true; return undefined }
    }

    probed.push('nvidia-smi')
    const nvidia = await safeRun(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu', '--format=csv,noheader,nounits'])
    if (nvidia?.exitCode === 0) accelerators.push(...parseNvidiaSmiCsv(nvidia.stdout))

    if (!timedOut) {
      probed.push('rocm-smi')
      const rocm = await safeRun(['rocm-smi', '--showmeminfo', 'vram', '--showuse', '--json'])
      if (rocm?.exitCode === 0) accelerators.push(...parseRocmSmiJson(rocm.stdout))
    }

    if (!timedOut && platform === 'darwin') {
      probed.push('apple-silicon')
      const brandOut = await safeRun(['sysctl', '-n', 'machdep.cpu.brand_string'])
      const brand = brandOut?.exitCode === 0 ? sanitizeLabel(brandOut.stdout) : undefined
      if (brand !== undefined && /\bApple\b/i.test(brand)) {
        const memOut = await safeRun(['sysctl', '-n', 'hw.memsize']), vmOut = await safeRun(['vm_stat'])
        const totalBytes = memOut?.exitCode === 0 ? parseNonNegativeNumber(memOut.stdout) : undefined
        const totalMib = totalBytes !== undefined && totalBytes > 0 ? Math.round(totalBytes / MIB) : undefined
        const usedBytes = vmOut?.exitCode === 0 ? parseVmStatUsedBytes(vmOut.stdout) : undefined
        const usedMib = usedBytes !== undefined ? Math.round((totalBytes !== undefined ? Math.min(usedBytes, totalBytes) : usedBytes) / MIB) : undefined
        accelerators.push({
          vendor: 'apple', kind: 'gpu', index: 0, name: brand, unified_memory: true,
          ...(usedMib === undefined ? {} : { memory_used_mib: usedMib }), ...(totalMib === undefined ? {} : { memory_total_mib: totalMib }),
        })
      }
    }

    if (!timedOut) {
      signal?.throwIfAborted(); probed.push('google-tpu')
      const tpuName = sanitizeLabel(envSource.TPU_NAME, 128), tpuTaskId = sanitizeLabel(envSource.CLOUD_TPU_TASK_ID, 64), tpuType = sanitizeLabel(envSource.TPU_ACCELERATOR_TYPE, 64)
      const tpuMeta = { ...(tpuName === undefined ? {} : { tpu_name: tpuName }), ...(tpuTaskId === undefined ? {} : { tpu_task_id: tpuTaskId }) }
      const devEntries = platform === 'linux' || options.listDir !== undefined ? await listDir('/dev') : []
      signal?.throwIfAborted()
      const accelNodes = devEntries
        .flatMap(name => { const m = ACCEL_DEV_RE.exec(name), index = m ? Number.parseInt(m[1] ?? '0', 10) : Number.NaN; return Number.isSafeInteger(index) ? [{ name, index }] : [] })
        .sort((a, b) => a.index - b.index).slice(0, MAX_DEVICES)
      if (accelNodes.length > 0) {
        for (const node of accelNodes) {
          signal?.throwIfAborted(); if (deadline.aborted) { timedOut = true; break }
          const sysDevice = sanitizeLabel(await readFile(`/sys/class/accel/${node.name}/device/device`, bounded), 64)
          accelerators.push({ vendor: 'google', kind: 'tpu', index: node.index, name: tpuType ? `Google TPU (${tpuType})` : sysDevice ? `Google TPU (${sysDevice})` : 'Google TPU', device_path: `/dev/${node.name}`, ...tpuMeta })
        }
      } else if (tpuName !== undefined || tpuTaskId !== undefined) {
        accelerators.push({ vendor: 'google', kind: 'tpu', index: 0, name: tpuType ? `Google TPU (${tpuType})` : 'Google Cloud TPU', ...tpuMeta })
      }
    }

    signal?.throwIfAborted()
    const note = timedOut ? 'Accelerator probe timed out before completing all checks' : accelerators.length === 0 ? 'No supported GPU or TPU accelerators detected' : undefined
    return { available: accelerators.length > 0, accelerators, host_platform: platform, probed, ...(note === undefined ? {} : { note }) }
  }
}
