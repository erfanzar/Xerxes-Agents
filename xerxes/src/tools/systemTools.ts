// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { statfs } from 'node:fs/promises'
import { arch, availableParallelism, cpus, freemem, hostname, loadavg, networkInterfaces, platform, release, totalmem, type, uptime, version } from 'node:os'

import { ValidationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { JsonObject, ToolDefinition } from '../types/toolCalls.js'
import { optionalString, requiredString } from './inputs.js'
import { sEnum, sStr, toolDef } from './schemaKit.js'

const SAFE_ENVIRONMENT_KEYS = new Set(['BUN_VERSION', 'CI', 'COLORTERM', 'HOME', 'LANG', 'NODE_ENV', 'PATH', 'PWD', 'SHELL', 'TERM', 'TMPDIR', 'TZ', 'USER'])
const SYSTEM_INFO_TYPES = ['all', 'os', 'cpu', 'memory', 'disk', 'network', 'process'] as const

export const SYSTEM_INFO_DEFINITION: ToolDefinition = toolDef(
  'SystemInfo',
  'Report the host machine\'s own state: OS and kernel, CPU model and load average, RAM, free space, network interface addresses, and this Bun process\'s pid, cwd, and heap. Read-only and entirely local — it reads no workspace file and makes no network request, and there is nothing here that can be changed. The default info_type="all" returns every group in one call; name a single group only to keep the result small. The disk group measures the filesystem holding the daemon\'s working directory, not a path you choose, and degrades to {available:false, error} rather than failing the call when statfs is refused. load_average is always zeros on Windows. For installed tool versions, git state, or anything about other processes, run exec_command instead — none of that is here.',
  { info_type: sEnum(SYSTEM_INFO_TYPES, undefined, { default: 'all' }) },
)

export const ENVIRONMENT_MANAGER_DEFINITION: ToolDefinition = toolDef(
  'EnvironmentManager',
  'Read process environment variables through a fixed allowlist: BUN_VERSION, CI, COLORTERM, HOME, LANG, NODE_ENV, PATH, PWD, SHELL, TERM, TMPDIR, TZ, USER, and any LC_* name. Every other variable — every API key, token, and credential — answers exists:false with value null, byte-for-byte identical to a genuinely unset variable, so that the response cannot be used to probe which secrets exist. Never report that a variable is unset based on this tool; it can only confirm the allowlisted ones. operation="list" reuses `key` as a prefix filter over that same allowlist, so an empty list means the prefix matched nothing allowlisted, not that the environment is empty. There is no set or remove — this tool cannot mutate anything; pass per-invocation variables to a child process through exec_command. The `redacted` field is always false and carries no information.',
  { operation: sEnum(['get', 'list']), key: sStr('Variable name for get, or an optional prefix for the safe list.') },
  ['operation'],
)

export const SYSTEM_TOOL_DEFINITIONS: readonly ToolDefinition[] = [SYSTEM_INFO_DEFINITION, ENVIRONMENT_MANAGER_DEFINITION]

export function registerSystemTools(registry: ToolRegistry): void {
  registry.register(SYSTEM_INFO_DEFINITION, systemInfo)
  registry.register(ENVIRONMENT_MANAGER_DEFINITION, inspectEnvironment)
}

export async function systemInfo(inputs: JsonObject): Promise<JsonObject> {
  const infoType = optionalString(inputs, 'info_type') ?? 'all'
  if (!SYSTEM_INFO_TYPES.includes(infoType as (typeof SYSTEM_INFO_TYPES)[number])) {
    throw new ValidationError('info_type', 'must be all, os, cpu, memory, disk, network, or process', infoType)
  }
  const sections: Record<Exclude<(typeof SYSTEM_INFO_TYPES)[number], 'all'>, () => JsonObject | Promise<JsonObject>> = { os: osInfo, cpu: cpuInfo, memory: memoryInfo, disk: diskInfo, network: networkInfo, process: processInfo }
  if (infoType !== 'all') return { [infoType]: await sections[infoType as keyof typeof sections]() }
  return { cpu: cpuInfo(), disk: await diskInfo(), memory: memoryInfo(), network: networkInfo(), os: osInfo(), process: processInfo() }
}

export function inspectEnvironment(inputs: JsonObject): JsonObject {
  const operation = requiredString(inputs, 'operation')
  if (operation === 'get') {
    const key = requiredString(inputs, 'key'), value = isInspectableKey(key) ? process.env[key] : undefined
    return { exists: value !== undefined, key, redacted: false, value: value ?? null }
  }
  if (operation === 'list') {
    const prefix = optionalString(inputs, 'key'), environment: JsonObject = {}
    for (const key of Object.keys(process.env).sort((a, b) => a.localeCompare(b))) {
      if (!isInspectableKey(key) || (prefix !== undefined && !key.startsWith(prefix))) continue
      const value = process.env[key]
      if (value !== undefined) environment[key] = value
    }
    return { count: Object.keys(environment).length, environment }
  }
  throw new ValidationError('operation', 'must be get or list; set and remove are not inspection operations', operation)
}

const isInspectableKey = (key: string): boolean => SAFE_ENVIRONMENT_KEYS.has(key) || key.startsWith('LC_')
const round = (v: number): number => Math.round(v * 100) / 100
const gb = (v: number): number => round(v / 1024 ** 3)
const osInfo = (): JsonObject => ({ architecture: arch(), hostname: hostname(), platform: platform(), release: release(), system: type(), version: version() })
const cpuInfo = (): JsonObject => { const p = cpus(); return { available_parallelism: availableParallelism(), frequency_mhz: p[0]?.speed ?? null, load_average: loadavg(), logical_cores: p.length, model: p[0]?.model ?? null, uptime: uptime() } }
const memoryInfo = (): JsonObject => { const total = totalmem(), available = freemem(), used = total - available; return { available, available_gb: gb(available), percent: total === 0 ? 0 : round((used / total) * 100), total, total_gb: gb(total), used, used_gb: gb(used) } }

async function diskInfo(): Promise<JsonObject> {
  try {
    const fs = await statfs(process.cwd()), b = Number(fs.bsize), total = b * Number(fs.blocks), free = b * Number(fs.bavail), used = total - free
    return { available: true, free, free_gb: gb(free), percent: total === 0 ? 0 : round((used / total) * 100), total, total_gb: gb(total), used, used_gb: gb(used) }
  } catch (error) { return { available: false, error: errorMessage(error) } }
}

const networkInfo = (): JsonObject => ({
  hostname: hostname(),
  interfaces: Object.entries(networkInterfaces()).map(([name, addrs]) => ({
    addresses: (addrs ?? []).map(a => ({ address: a.address, cidr: a.cidr ?? null, family: a.family, internal: a.internal, netmask: a.netmask })), name,
  })),
})

const processInfo = (): JsonObject => {
  const m = process.memoryUsage()
  return {
    architecture: process.arch, bun_version: Bun.version, cwd: process.cwd(), node_compat_version: process.version, pid: process.pid, platform: process.platform, process_uptime: process.uptime(),
    memory: { array_buffers: m.arrayBuffers, external: m.external, heap_total: m.heapTotal, heap_used: m.heapUsed, resident_set: m.rss },
  }
}
