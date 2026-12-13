// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isAbsolute, join } from 'node:path'

import { expandHome } from '../core/atomicFs.js'
import { ValidationError } from '../core/errors.js'
import { isRecord } from '../core/parse.js'
import { xerxesHome } from '../daemon/paths.js'
import { huggingFaceUrl, localModelCards, type LmStudioBuild, type MlxBuild } from '../llms/modelCards.js'
import type { HardwareProfile } from './hardware.js'

export const GIB = 1024 ** 3, OS_RESERVE_BYTES = 4 * GIB, DEFAULT_LOCAL_PORT = 11581

export interface ModelSource { readonly url: string; readonly sha256: string; readonly bytes?: number }
export interface CatalogEntry {
  readonly id: string; readonly label: string; readonly fileName: string
  readonly minMemoryBytes: number; readonly ctxSize: number; readonly nativeContext?: number
  readonly source?: ModelSource; readonly minLlamaCpp?: { readonly build: number; readonly version: string }
  readonly mlx?: MlxBuild; readonly lmstudio?: LmStudioBuild
}
export type LocalEngineName = 'llama-server' | 'mlx' | 'lmstudio'
export const LOCAL_ENGINES: readonly LocalEngineName[] = ['llama-server', 'mlx', 'lmstudio']
export type Catalog = readonly CatalogEntry[]
export interface LocalConfig {
  readonly engine?: LocalEngineName; readonly llamaServerPath?: string; readonly mlxServerPath?: string
  readonly lmsPath?: string; readonly modelsDir: string; readonly port: number; readonly portExplicit: boolean
  readonly models: Readonly<Record<string, ModelSource>>; readonly ctxSize?: number
}

export const BUILTIN_MODELS: Catalog = localModelCards()
  .flatMap((card): CatalogEntry[] => card.llamaServer === undefined ? [] : [{
    id: card.id, label: card.label, fileName: card.llamaServer.fileName,
    minMemoryBytes: card.llamaServer.minMemoryBytes, ctxSize: card.llamaServer.ctxSize,
    ...(card.nativeContext === undefined ? {} : { nativeContext: card.nativeContext }),
    ...(card.llamaServer.published === undefined ? {} : {
      source: { url: huggingFaceUrl(card.llamaServer.published, card.llamaServer.fileName), sha256: card.llamaServer.published.sha256, bytes: card.llamaServer.published.bytes },
    }),
    ...(card.llamaServer.minLlamaCpp === undefined ? {} : { minLlamaCpp: card.llamaServer.minLlamaCpp }),
    ...(card.mlx === undefined ? {} : { mlx: card.mlx }),
    ...(card.lmstudio === undefined ? {} : { lmstudio: card.lmstudio }),
  }])
  .sort((a, b) => a.minMemoryBytes - b.minMemoryBytes)

type Env = Readonly<Record<string, string | undefined>>
const LOCAL_KEYS = new Set(['engine', 'llama_server_path', 'mlx_server_path', 'lms_path', 'models_dir', 'port', 'models', 'ctx_size'])
const MIN_CTX_SIZE = 2048, MAX_CTX_SIZE = 1_048_576, SHA256_PATTERN = /^[0-9a-f]{64}$/i

function parseIntRange(value: unknown, field: string, min: number, max: number): number {
  const n = typeof value === 'string' && /^\d+$/.test(value.trim()) ? Number(value.trim()) : value
  if (typeof n !== 'number' || !Number.isInteger(n) || n < min || n > max) throw new ValidationError(field, `must be an integer from ${min} to ${max}`, value)
  return n
}

function configString(envValue: string | undefined, fileValue: unknown, field: string, expandFile = false): string | undefined {
  if (fileValue !== undefined && (typeof fileValue !== 'string' || fileValue.trim() === '')) throw new ValidationError(field, 'must be a non-empty string', fileValue)
  const fromEnv = envValue?.trim()
  if (fromEnv) return fromEnv
  return typeof fileValue === 'string' ? (expandFile ? expandHome(fileValue.trim()) : fileValue.trim()) : undefined
}

const envOrFile = <T>(envVal: string | undefined, envKey: string, fileVal: unknown, fileKey: string, parse: (v: unknown, f: string) => T): T | undefined =>
  envVal?.trim() ? parse(envVal.trim(), envKey) : fileVal === undefined ? undefined : parse(fileVal, fileKey)

export function parseModelSource(value: unknown, field: string): ModelSource {
  if (!isRecord(value)) throw new ValidationError(field, 'must be an object { url, sha256 }', value)
  for (const key of Object.keys(value)) {
    if (key !== 'url' && key !== 'sha256' && key !== 'bytes') throw new ValidationError(`${field}.${key}`, 'unknown key (allowed: url, sha256, bytes)', value[key])
  }
  const { url, sha256, bytes } = value
  if (typeof url !== 'string') throw new ValidationError(`${field}.url`, 'must be an https URL string', url)
  let parsed: URL
  try { parsed = new URL(url) } catch { throw new ValidationError(`${field}.url`, 'is not a valid URL', url) }
  if (parsed.protocol !== 'https:') throw new ValidationError(`${field}.url`, 'must use https', url)
  if (typeof sha256 !== 'string' || !SHA256_PATTERN.test(sha256)) throw new ValidationError(`${field}.sha256`, 'must be 64 hexadecimal characters', sha256)
  if (bytes !== undefined && (typeof bytes !== 'number' || !Number.isSafeInteger(bytes) || bytes <= 0)) {
    throw new ValidationError(`${field}.bytes`, 'must be a positive integer', bytes)
  }
  return { url, sha256: sha256.toLowerCase(), ...(typeof bytes === 'number' ? { bytes } : {}) }
}

export function parseLocalConfig(runtime: Record<string, unknown>, env: Env): LocalConfig {
  const raw = runtime.local
  if (raw !== undefined && !isRecord(raw)) throw new ValidationError('local', 'must be an object', raw)
  const section: Record<string, unknown> = raw ?? {}
  for (const key of Object.keys(section)) {
    if (!LOCAL_KEYS.has(key)) throw new ValidationError(`local.${key}`, `unknown key (allowed: ${[...LOCAL_KEYS].join(', ')})`, section[key])
  }
  const llamaServerPath = configString(env.XERXES_LOCAL_LLAMA_SERVER, section.llama_server_path, 'local.llama_server_path')
  const mlxServerPath = configString(env.XERXES_LOCAL_MLX_SERVER, section.mlx_server_path, 'local.mlx_server_path', true)
  const lmsPath = configString(env.XERXES_LOCAL_LMS, section.lms_path, 'local.lms_path', true)
  const engine = envOrFile(env.XERXES_LOCAL_ENGINE, 'XERXES_LOCAL_ENGINE', section.engine, 'local.engine', parseEngine)
  const configuredDir = configString(env.XERXES_LOCAL_MODELS_DIR, section.models_dir, 'local.models_dir')
  const modelsDir = configuredDir === undefined ? join(xerxesHome(env), 'local', 'models') : expandHome(configuredDir)
  if (configuredDir !== undefined && !isAbsolute(modelsDir)) throw new ValidationError('local.models_dir', 'must be an absolute path (or start with ~/)', configuredDir)
  const port = envOrFile(env.XERXES_LOCAL_PORT, 'XERXES_LOCAL_PORT', section.port, 'local.port', (v, f) => parseIntRange(v, f, 1, 65535)) ?? DEFAULT_LOCAL_PORT
  const ctxSize = envOrFile(env.XERXES_LOCAL_CTX_SIZE, 'XERXES_LOCAL_CTX_SIZE', section.ctx_size, 'local.ctx_size', parseCtxSize)
  const models: Record<string, ModelSource> = {}
  if (section.models !== undefined) {
    if (!isRecord(section.models)) throw new ValidationError('local.models', 'must be an object keyed by model id', section.models)
    const known = new Set(BUILTIN_MODELS.map(e => e.id))
    for (const [id, value] of Object.entries(section.models)) {
      if (!known.has(id)) throw new ValidationError(`local.models.${id}`, `unknown model id (known: ${[...known].join(', ')})`, value)
      models[id] = parseModelSource(value, `local.models.${id}`)
    }
  }
  return {
    ...(engine === undefined ? {} : { engine }), ...(llamaServerPath === undefined ? {} : { llamaServerPath }),
    ...(mlxServerPath === undefined ? {} : { mlxServerPath }), ...(lmsPath === undefined ? {} : { lmsPath }),
    modelsDir, port, portExplicit: Boolean(env.XERXES_LOCAL_PORT?.trim()) || section.port !== undefined, models,
    ...(ctxSize === undefined ? {} : { ctxSize }),
  }
}

export function parseEngine(value: unknown, field: string): LocalEngineName {
  const name = typeof value === 'string' ? value.trim().toLowerCase() : value
  if (name === 'llama-server' || name === 'mlx' || name === 'lmstudio') return name
  throw new ValidationError(field, `must be one of ${LOCAL_ENGINES.join(', ')}`, value)
}

export const parseCtxSize = (value: unknown, field: string): number => parseIntRange(value, field, MIN_CTX_SIZE, MAX_CTX_SIZE)

export function launchCtxSize(entry: CatalogEntry, config: Pick<LocalConfig, 'ctxSize'>): number {
  const size = config.ctxSize ?? entry.ctxSize
  if (entry.nativeContext !== undefined && size > entry.nativeContext) {
    throw new ValidationError('local.ctx_size', `exceeds ${entry.label}'s ${entry.nativeContext}-token window`, size)
  }
  return size
}

export const catalogWithConfig = (config: { readonly models: Readonly<Record<string, ModelSource>> }): Catalog =>
  BUILTIN_MODELS.map(entry => { const source = config.models[entry.id]; return source === undefined ? entry : { ...entry, source } })

export type BudgetBasis = 'vram' | 'unified-memory' | 'system-memory'
export type ModelSelection =
  | { readonly ok: true; readonly entry: CatalogEntry; readonly budgetBytes: number; readonly basis: BudgetBasis }
  | { readonly ok: false; readonly reason: string; readonly budgetBytes: number; readonly basis: BudgetBasis }

export function memoryBudget(hw: HardwareProfile): { budgetBytes: number; basis: BudgetBasis } {
  if (hw.gpu.vendor === 'nvidia' && hw.gpu.vramBytes !== undefined) return { budgetBytes: hw.gpu.vramBytes, basis: 'vram' }
  if (hw.appleSilicon) return { budgetBytes: Math.max(0, hw.totalMemBytes - OS_RESERVE_BYTES), basis: 'unified-memory' }
  return { budgetBytes: hw.totalMemBytes, basis: 'system-memory' }
}

export const formatGiB = (bytes: number): string => `${(bytes / GIB).toFixed(1)} GiB`

export function selectModel(hw: HardwareProfile, catalog: Catalog): ModelSelection {
  const { budgetBytes, basis } = memoryBudget(hw)
  const bySize = [...catalog].sort((a, b) => b.minMemoryBytes - a.minMemoryBytes)
  const entry = bySize.find(c => c.minMemoryBytes <= budgetBytes)
  if (entry !== undefined) return { ok: true, entry, budgetBytes, basis }
  const smallest = bySize.at(-1)
  const need = smallest === undefined ? 'a local model' : `${smallest.id} (needs ${formatGiB(smallest.minMemoryBytes)})`
  return {
    ok: false, budgetBytes, basis,
    reason: `This machine has ${formatGiB(budgetBytes)} of usable ${basis.replace('-', ' ')}; the smallest local model is ${need}. Use a cloud provider profile instead (run \`xerxes setup\` or \`/provider\` to add one).`,
  }
}
