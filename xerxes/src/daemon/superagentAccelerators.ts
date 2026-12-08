// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { readdir } from 'node:fs/promises'
import type { ObservationHosts } from '../hub/supervisor/abilities/observations.js'

const MAX_OUTPUT_BYTES = 64 * 1024
const MAX_READ_BYTES = 4 * 1024
const MAX_DEVICES = 64
const DEFAULT_TIMEOUT_MS = 5000
const MAX_TIMEOUT_MS = 5000

const SCRUBBED_ENV: Readonly<Record<string, string>> = Object.freeze({
  PATH: '/usr/local/nvidia/bin:/usr/local/cuda/bin:/opt/rocm/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin',
  LC_ALL: 'C',
  LANG: 'C',
})

export type AcceleratorVendor = 'nvidia' | 'amd' | 'apple' | 'google'
export type AcceleratorKind = 'gpu' | 'tpu'

export type AcceleratorDevice = {
  readonly vendor: AcceleratorVendor
  readonly kind: AcceleratorKind
  readonly index: number
  readonly name: string
  readonly memory_used_mib?: number
  readonly memory_total_mib?: number
  readonly utilization_percent?: number
  readonly temperature_c?: number
  readonly unified_memory?: boolean
  readonly device_path?: string
  readonly tpu_name?: string
  readonly tpu_task_id?: string
}

export type AcceleratorProbeResult = {
  readonly available: boolean
  readonly accelerators: readonly AcceleratorDevice[]
  readonly host_platform: string
  readonly probed: readonly string[]
  readonly note?: string
}

export type AcceleratorCommandOutput = {
  readonly stdout: string
  readonly exitCode: number
  readonly truncated?: boolean
}

export type AcceleratorCommandRunner = (
  argv: readonly string[],
  options: { readonly env: Readonly<Record<string, string>>; readonly signal: AbortSignal },
) => Promise<AcceleratorCommandOutput>

export type AcceleratorProbeOptions = {
  readonly run?: AcceleratorCommandRunner
  readonly platform?: NodeJS.Platform
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly readFile?: (path: string, signal?: AbortSignal) => Promise<string | undefined>
  readonly listDir?: (path: string) => Promise<readonly string[]>
  readonly timeoutMs?: number
}

function sanitizeLabel(value: string | undefined, maxLength = 128): string | undefined {
  if (value === undefined) return undefined
  const cleaned = value.replace(/[\0-\x1f\x7f]+/g, ' ').trim()
  if (cleaned === '') return undefined
  return cleaned.length > maxLength ? cleaned.slice(0, maxLength) : cleaned
}

function parseOptionalNumber(raw: string | undefined): number | undefined {
  if (raw === undefined) return undefined
  const trimmed = raw.trim()
  if (trimmed === '' || /^\[?(?:n\/a|not supported)\]?$/i.test(trimmed)) return undefined
  const value = Number(trimmed)
  return Number.isFinite(value) ? value : undefined
}

function parseNonNegativeNumber(raw: string | undefined): number | undefined {
  const value = parseOptionalNumber(raw)
  return value !== undefined && value >= 0 ? value : undefined
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

async function defaultRunCommand(
  argv: readonly string[],
  options: { readonly env: Readonly<Record<string, string>>; readonly signal: AbortSignal },
): Promise<AcceleratorCommandOutput> {
  options.signal.throwIfAborted()
  let child: ReturnType<typeof Bun.spawn>
  try {
    child = Bun.spawn([...argv], {
      stdin: 'ignore',
      stdout: 'pipe',
      stderr: 'pipe',
      env: { ...options.env },
    })
  } catch {
    return { stdout: '', exitCode: -1 }
  }
  const abort = () => {
    try { child.kill('SIGKILL') } catch { /* already exited */ }
  }
  options.signal.addEventListener('abort', abort, { once: true })
  if (options.signal.aborted) abort()
  let used = 0
  let truncated = false
  const consume = async (stream: ReadableStream<Uint8Array> | number | undefined): Promise<string> => {
    if (stream === undefined || typeof stream === 'number') return ''
    const chunks: Uint8Array[] = []
    const reader = stream.getReader()
    try {
      while (true) {
        const { done, value: chunk } = await reader.read()
        if (done) break
        const remaining = Math.max(0, MAX_OUTPUT_BYTES - used)
        chunks.push(chunk.subarray(0, remaining))
        used += Math.min(remaining, chunk.length)
        if (chunk.length > remaining) {
          truncated = true
          abort()
          await reader.cancel()
          break
        }
      }
    } finally {
      reader.releaseLock()
    }
    return Buffer.concat(chunks).toString('utf8')
  }
  try {
    const [stdout, , exitCode] = await Promise.all([
      consume(child.stdout),
      consume(child.stderr),
      child.exited,
    ])
    options.signal.throwIfAborted()
    return { stdout, exitCode, ...(truncated ? { truncated: true } : {}) }
  } finally {
    options.signal.removeEventListener('abort', abort)
    if (child.exitCode === null) abort()
  }
}

async function defaultReadFile(path: string, signal?: AbortSignal): Promise<string | undefined> {
  signal?.throwIfAborted()
  try {
    const file = Bun.file(path)
    if (!(await file.exists())) return undefined
    const bytes = new Uint8Array(await file.slice(0, MAX_READ_BYTES).arrayBuffer())
    if (bytes.includes(0)) return undefined
    return new TextDecoder().decode(bytes)
  } catch {
    return undefined
  }
}

async function defaultListDir(path: string): Promise<readonly string[]> {
  try {
    return await readdir(path)
  } catch {
    return []
  }
}

export function parseNvidiaSmiCsv(stdout: string): readonly AcceleratorDevice[] {
  const devices: AcceleratorDevice[] = []
  for (const rawLine of stdout.split(/\r?\n/)) {
    if (devices.length >= MAX_DEVICES) break
    const line = rawLine.trim()
    if (line === '') continue
    const parts = line.split(',')
    if (parts.length < 6) continue
    const indexRaw = parts[0]?.trim()
    const index = indexRaw !== undefined && /^\d+$/.test(indexRaw) ? Number.parseInt(indexRaw, 10) : undefined
    if (index === undefined || !Number.isSafeInteger(index)) continue
    const name = sanitizeLabel(parts.slice(1, parts.length - 4).join(','))
    if (name === undefined) continue
    const memUsed = parseNonNegativeNumber(parts[parts.length - 4])
    const memTotal = parseNonNegativeNumber(parts[parts.length - 3])
    const utilization = parseNonNegativeNumber(parts[parts.length - 2])
    const temperature = parseOptionalNumber(parts[parts.length - 1])
    devices.push({
      vendor: 'nvidia',
      kind: 'gpu',
      index,
      name,
      ...(memUsed === undefined ? {} : { memory_used_mib: Math.round(memUsed) }),
      ...(memTotal === undefined ? {} : { memory_total_mib: Math.round(memTotal) }),
      ...(utilization === undefined ? {} : { utilization_percent: Math.min(100, Math.round(utilization)) }),
      ...(temperature === undefined ? {} : { temperature_c: Math.round(temperature) }),
    })
  }
  return devices
}

export function parseRocmSmiJson(stdout: string): readonly AcceleratorDevice[] {
  const trimmed = stdout.trim()
  if (trimmed === '') return []
  let parsed: unknown
  try {
    parsed = JSON.parse(trimmed)
  } catch {
    return []
  }
  if (!isPlainRecord(parsed)) return []
  const devices: AcceleratorDevice[] = []
  for (const [cardKey, entry] of Object.entries(parsed)) {
    if (devices.length >= MAX_DEVICES) break
    const cardMatch = /^card(\d+)$/i.exec(cardKey)
    if (cardMatch === null || !isPlainRecord(entry)) continue
    const index = Number.parseInt(cardMatch[1] ?? '0', 10)
    if (!Number.isSafeInteger(index) || index < 0) continue

    let memUsedMib: number | undefined
    let memTotalMib: number | undefined
    let utilization: number | undefined
    let temperature: number | undefined
    let series: string | undefined
    let model: string | undefined
    let recognizedMetrics = 0

    for (const [key, rawValue] of Object.entries(entry)) {
      const lower = key.toLowerCase()
      const strValue = typeof rawValue === 'number' ? String(rawValue) : typeof rawValue === 'string' ? rawValue : undefined
      if (strValue === undefined) continue
      if (lower.includes('vram') && lower.includes('used')) {
        const numeric = parseNonNegativeNumber(strValue)
        if (numeric !== undefined) {
          memUsedMib = lower.includes('(b)') ? Math.round(numeric / (1024 * 1024)) : Math.round(numeric)
          recognizedMetrics += 1
        }
      } else if (lower.includes('vram') && lower.includes('total')) {
        const numeric = parseNonNegativeNumber(strValue)
        if (numeric !== undefined) {
          memTotalMib = lower.includes('(b)') ? Math.round(numeric / (1024 * 1024)) : Math.round(numeric)
          recognizedMetrics += 1
        }
      } else if (lower.includes('gpu use')) {
        const numeric = parseNonNegativeNumber(strValue.replace(/%$/, ''))
        if (numeric !== undefined) {
          utilization = Math.min(100, Math.round(numeric))
          recognizedMetrics += 1
        }
      } else if (lower.includes('temperature') && lower.includes('(c)')) {
        const numeric = parseOptionalNumber(strValue)
        if (numeric !== undefined && temperature === undefined) {
          temperature = Math.round(numeric)
          recognizedMetrics += 1
        }
      } else if (lower === 'card series' || lower === 'product name') {
        series = sanitizeLabel(strValue)
      } else if (lower === 'card model') {
        model = sanitizeLabel(strValue)
      }
    }

    if (recognizedMetrics === 0 && series === undefined && model === undefined) continue
    const name = series ?? (model !== undefined ? `AMD ROCm GPU (${model})` : `AMD ROCm GPU (${cardKey})`)
    devices.push({
      vendor: 'amd',
      kind: 'gpu',
      index,
      name,
      ...(memUsedMib === undefined ? {} : { memory_used_mib: memUsedMib }),
      ...(memTotalMib === undefined ? {} : { memory_total_mib: memTotalMib }),
      ...(utilization === undefined ? {} : { utilization_percent: utilization }),
      ...(temperature === undefined ? {} : { temperature_c: temperature }),
    })
  }
  return devices
}

export function parseVmStatUsedBytes(stdout: string): number | undefined {
  const pageMatch = /page size of (\d+) bytes/i.exec(stdout)
  if (pageMatch === null) return undefined
  const pageSize = Number.parseInt(pageMatch[1] ?? '0', 10)
  if (!Number.isSafeInteger(pageSize) || pageSize <= 0) return undefined

  const readPages = (label: string): number => {
    const match = new RegExp(`^${label}:\\s*(\\d+)\\.?$`, 'im').exec(stdout)
    if (match === null) return 0
    const count = Number.parseInt(match[1] ?? '0', 10)
    return Number.isSafeInteger(count) && count >= 0 ? count : 0
  }

  const active = readPages('Pages active')
  const wired = readPages('Pages wired down')
  const compressor = readPages('Pages occupied by compressor')
  const totalPages = active + wired + compressor
  if (totalPages === 0) return undefined
  return totalPages * pageSize
}

/**
 * Bounded, shell-free, scrubbed-env hardware accelerator probe for Tier-A
 * `machine.health` observations. Never fabricates devices when none exist.
 */
export function createAcceleratorProbeHost(options: AcceleratorProbeOptions = {}): NonNullable<ObservationHosts['accelerators']> {
  const run = options.run ?? defaultRunCommand
  const platform = options.platform ?? process.platform
  const envSource = options.env ?? process.env
  const readFile = options.readFile ?? defaultReadFile
  const listDir = options.listDir ?? defaultListDir
  const timeoutMs = options.timeoutMs !== undefined && Number.isFinite(options.timeoutMs)
    ? Math.max(1, Math.min(MAX_TIMEOUT_MS, Math.floor(options.timeoutMs)))
    : DEFAULT_TIMEOUT_MS

  return async (signal?: AbortSignal): Promise<AcceleratorProbeResult> => {
    signal?.throwIfAborted()
    const deadline = AbortSignal.timeout(timeoutMs)
    const bounded = signal === undefined ? deadline : AbortSignal.any([signal, deadline])
    const accelerators: AcceleratorDevice[] = []
    const probed: string[] = []
    let timedOut = false

    const safeRun = async (argv: readonly string[]): Promise<AcceleratorCommandOutput | undefined> => {
      signal?.throwIfAborted()
      if (deadline.aborted) {
        timedOut = true
        return undefined
      }
      try {
        const output = await run(argv, { env: SCRUBBED_ENV, signal: bounded })
        signal?.throwIfAborted()
        if (deadline.aborted) {
          timedOut = true
          return undefined
        }
        return output
      } catch (error) {
        if (signal?.aborted) throw error
        if (deadline.aborted) {
          timedOut = true
          return undefined
        }
        return undefined
      }
    }

    // 1. NVIDIA GPUs via nvidia-smi
    probed.push('nvidia-smi')
    const nvidia = await safeRun([
      'nvidia-smi',
      '--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu',
      '--format=csv,noheader,nounits',
    ])
    if (nvidia !== undefined && nvidia.exitCode === 0) {
      accelerators.push(...parseNvidiaSmiCsv(nvidia.stdout))
    }

    // 2. AMD ROCm GPUs via rocm-smi (optional fallback when present)
    if (!timedOut) {
      probed.push('rocm-smi')
      const rocm = await safeRun(['rocm-smi', '--showmeminfo', 'vram', '--showuse', '--json'])
      if (rocm !== undefined && rocm.exitCode === 0) {
        accelerators.push(...parseRocmSmiJson(rocm.stdout))
      }
    }

    // 3. Apple Silicon unified memory GPU on darwin
    if (!timedOut && platform === 'darwin') {
      probed.push('apple-silicon')
      const brandOut = await safeRun(['sysctl', '-n', 'machdep.cpu.brand_string'])
      const brand = brandOut !== undefined && brandOut.exitCode === 0 ? sanitizeLabel(brandOut.stdout) : undefined
      if (brand !== undefined && /\bApple\b/i.test(brand)) {
        const memOut = await safeRun(['sysctl', '-n', 'hw.memsize'])
        const vmOut = await safeRun(['vm_stat'])
        const totalBytes = memOut !== undefined && memOut.exitCode === 0 ? parseNonNegativeNumber(memOut.stdout) : undefined
        const totalMib = totalBytes !== undefined && totalBytes > 0 ? Math.round(totalBytes / (1024 * 1024)) : undefined
        const usedBytes = vmOut !== undefined && vmOut.exitCode === 0 ? parseVmStatUsedBytes(vmOut.stdout) : undefined
        const clampedUsedBytes = usedBytes !== undefined && totalBytes !== undefined ? Math.min(usedBytes, totalBytes) : usedBytes
        const usedMib = clampedUsedBytes !== undefined ? Math.round(clampedUsedBytes / (1024 * 1024)) : undefined
        accelerators.push({
          vendor: 'apple',
          kind: 'gpu',
          index: 0,
          name: brand,
          unified_memory: true,
          ...(usedMib === undefined ? {} : { memory_used_mib: usedMib }),
          ...(totalMib === undefined ? {} : { memory_total_mib: totalMib }),
        })
      }
    }

    // 4. Google TPU detection via local /dev/accel* and explicit TPU env metadata (no cloud metadata network calls)
    if (!timedOut) {
      signal?.throwIfAborted()
      probed.push('google-tpu')
      const tpuName = sanitizeLabel(envSource.TPU_NAME, 128)
      const tpuTaskId = sanitizeLabel(envSource.CLOUD_TPU_TASK_ID, 64)
      const tpuType = sanitizeLabel(envSource.TPU_ACCELERATOR_TYPE, 64)
      const shouldScanDev = platform === 'linux' || options.listDir !== undefined
      const devEntries = shouldScanDev ? await listDir('/dev') : []
      signal?.throwIfAborted()
      const accelNodes = devEntries
        .map(name => {
          const match = /^accel(\d+)$/.exec(name)
          return match === null ? undefined : { name, index: Number.parseInt(match[1] ?? '0', 10) }
        })
        .filter((item): item is { name: string; index: number } => item !== undefined && Number.isSafeInteger(item.index))
        .sort((a, b) => a.index - b.index)
        .slice(0, MAX_DEVICES)

      if (accelNodes.length > 0) {
        for (const node of accelNodes) {
          signal?.throwIfAborted()
          if (deadline.aborted) { timedOut = true; break }
          const sysDevice = sanitizeLabel(await readFile(`/sys/class/accel/${node.name}/device/device`, bounded), 64)
          const label = tpuType !== undefined
            ? `Google TPU (${tpuType})`
            : sysDevice !== undefined
              ? `Google TPU (${sysDevice})`
              : 'Google TPU'
          accelerators.push({
            vendor: 'google',
            kind: 'tpu',
            index: node.index,
            name: label,
            device_path: `/dev/${node.name}`,
            ...(tpuName === undefined ? {} : { tpu_name: tpuName }),
            ...(tpuTaskId === undefined ? {} : { tpu_task_id: tpuTaskId }),
          })
        }
      } else if (tpuName !== undefined || tpuTaskId !== undefined) {
        accelerators.push({
          vendor: 'google',
          kind: 'tpu',
          index: 0,
          name: tpuType !== undefined ? `Google TPU (${tpuType})` : 'Google Cloud TPU',
          ...(tpuName === undefined ? {} : { tpu_name: tpuName }),
          ...(tpuTaskId === undefined ? {} : { tpu_task_id: tpuTaskId }),
        })
      }
    }

    signal?.throwIfAborted()
    const note = timedOut
      ? 'Accelerator probe timed out before completing all checks'
      : accelerators.length === 0
        ? 'No supported GPU or TPU accelerators detected'
        : undefined

    return {
      available: accelerators.length > 0,
      accelerators,
      host_platform: platform,
      probed,
      ...(note === undefined ? {} : { note }),
    }
  }
}
