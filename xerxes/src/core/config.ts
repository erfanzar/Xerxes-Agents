// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { extname, join, resolve, sep } from 'node:path'

import { DEFAULT_MAX_OUTPUT_TOKENS } from '../llms/outputTokens.js'
import { DEFAULT_TEMPERATURE, DEFAULT_TOP_K, DEFAULT_TOP_P } from '../llms/samplingDefaults.js'
import { ConfigurationError } from './errors.js'
import { errorMessage, isPlainRecord } from './parse.js'
import { xerxesSubdirFor } from './paths.js'

export const LogLevel = { DEBUG: 'DEBUG', INFO: 'INFO', WARNING: 'WARNING', ERROR: 'ERROR', CRITICAL: 'CRITICAL' } as const
export type LogLevel = (typeof LogLevel)[keyof typeof LogLevel]
export const EnvironmentType = { DEVELOPMENT: 'development', TESTING: 'testing', STAGING: 'staging', PRODUCTION: 'production' } as const
export type EnvironmentType = (typeof EnvironmentType)[keyof typeof EnvironmentType]
export const LLMProvider = {
  OPENAI: 'openai', OPENROUTER: 'openrouter', GEMINI: 'gemini', ANTHROPIC: 'anthropic',
  COHERE: 'cohere', HUGGINGFACE: 'huggingface', LOCAL: 'local',
} as const
export type LLMProvider = (typeof LLMProvider)[keyof typeof LLMProvider]

export type ConfigPrimitive = boolean | number | null | string
export interface ConfigObject { readonly [key: string]: ConfigValue }
export type ConfigValue = ConfigPrimitive | readonly ConfigValue[] | ConfigObject
export type ConfigRecord = ConfigObject
export type ConfigEnvironment = Readonly<Record<string, string | undefined>>

export interface ExecutorConfigData {
  readonly default_timeout: number; readonly max_retries: number; readonly retry_delay: number
  readonly max_concurrent_executions: number; readonly enable_metrics: boolean; readonly enable_caching: boolean; readonly cache_ttl: number
}
export interface MemoryConfigData {
  readonly max_short_term: number; readonly max_working: number; readonly max_long_term: number
  readonly enable_embeddings: boolean; readonly embedding_model: string | null; readonly enable_persistence: boolean
  readonly persistence_path: string | null; readonly auto_consolidate: boolean; readonly consolidation_threshold: number
}
export interface SecurityConfigData {
  readonly enable_input_validation: boolean; readonly enable_output_sanitization: boolean
  readonly max_input_length: number; readonly max_output_length: number
  readonly allowed_functions: readonly string[] | null; readonly blocked_functions: readonly string[] | null
  readonly enable_rate_limiting: boolean; readonly rate_limit_per_minute: number; readonly rate_limit_per_hour: number
  readonly enable_authentication: boolean; readonly api_key: string | null; readonly api_key_env_var: string
}
export interface LLMConfigData {
  readonly provider: LLMProvider; readonly model: string; readonly api_key: string | null; readonly api_key_env_var: string
  readonly base_url: string | null; readonly temperature: number; readonly max_tokens: number; readonly top_p: number
  readonly top_k: number; readonly frequency_penalty: number; readonly presence_penalty: number
  readonly repetition_penalty: number; readonly timeout: number; readonly max_retries: number
  readonly enable_streaming: boolean; readonly enable_caching: boolean
}
export interface LoggingConfigData {
  readonly level: LogLevel; readonly format: string; readonly file_path: string | null
  readonly enable_console: boolean; readonly enable_file: boolean; readonly max_file_size: number
  readonly backup_count: number; readonly enable_json_format: boolean
}
export interface ObservabilityConfigData {
  readonly enable_tracing: boolean; readonly enable_metrics: boolean; readonly enable_profiling: boolean
  readonly trace_endpoint: string | null; readonly metrics_endpoint: string | null
  readonly service_name: string; readonly service_version: string
  readonly enable_request_logging: boolean; readonly enable_response_logging: boolean; readonly enable_function_logging: boolean
}
export interface XerxesConfigData {
  readonly environment: EnvironmentType; readonly debug: boolean
  readonly executor: ExecutorConfigData; readonly memory: MemoryConfigData; readonly security: SecurityConfigData
  readonly llm: LLMConfigData; readonly logging: LoggingConfigData; readonly observability: ObservabilityConfigData
  readonly plugins: ConfigRecord; readonly features: Readonly<Record<string, boolean>>
}

interface FieldSpec<T> { readonly defaultValue: T | (() => T); readonly parse: (v: unknown, path: string) => T; readonly redact?: boolean }
type FieldSpecs<T extends object> = { readonly [K in keyof T]: FieldSpec<T[K]> }

const toSnake = (k: string): string => k.replace(/([a-z0-9])([A-Z])/g, '$1_$2').toLowerCase()
const assertSafeKey = (key: string, path: string): void => {
  if (key === '__proto__' || key === 'constructor' || key === 'prototype') throw new ConfigurationError(path, `contains unsafe key '${key}'`)
}
const plainRecord = (value: unknown, path: string): Record<string, unknown> => {
  if (!isPlainRecord(value)) throw new ConfigurationError(path, 'must be a mapping object')
  return value
}
const num = (defaultValue: number, min: number, max: number, integer = false): FieldSpec<number> => ({
  defaultValue,
  parse: (v, p) => {
    if (typeof v !== 'number' || !Number.isFinite(v) || (integer && !Number.isInteger(v))) throw new ConfigurationError(p, integer ? 'must be a finite integer' : 'must be a finite number')
    if (v < min || v > max) throw new ConfigurationError(p, `must be between ${min} and ${max}`)
    return v
  },
})
const bool = (defaultValue: boolean): FieldSpec<boolean> => ({ defaultValue, parse: (v, p) => { if (typeof v !== 'boolean') throw new ConfigurationError(p, 'must be a boolean'); return v } })
const str = (defaultValue: string): FieldSpec<string> => ({ defaultValue, parse: (v, p) => { if (typeof v !== 'string' || !v.trim()) throw new ConfigurationError(p, 'must be a non-empty string'); return v } })
const optStr = (redact = false): FieldSpec<string | undefined> => ({ defaultValue: undefined, redact, parse: (v, p) => { if (v === null) return undefined; if (typeof v !== 'string') throw new ConfigurationError(p, 'must be a string or null'); return v } })
const optStrArr = (): FieldSpec<readonly string[] | undefined> => ({ defaultValue: undefined, parse: (v, p) => { if (v === null) return undefined; if (!Array.isArray(v) || v.some(i => typeof i !== 'string')) throw new ConfigurationError(p, 'must be an array of strings or null'); return Object.freeze([...v]) } })
const enm = <T extends string>(values: Readonly<Record<string, T>>, defaultValue: T): FieldSpec<T> => {
  const allowed = new Set(Object.values(values))
  return { defaultValue, parse: (v, p) => { if (typeof v !== 'string' || !allowed.has(v as T)) throw new ConfigurationError(p, `must be one of: ${[...allowed].join(', ')}`); return v as T } }
}
const nested = <T>(Ctor: new (input?: unknown) => T): FieldSpec<T> => ({ defaultValue: () => new Ctor(), parse: v => (v instanceof Ctor ? v : new Ctor(v)) })

function hydrateFrozen<T extends object>(target: object, input: unknown, path: string, specs: FieldSpecs<T>): T {
  const values = parseFields<T>(input, path, specs)
  Object.assign(target, values)
  Object.freeze(target)
  return values
}

function serializeFields<D>(instance: object, specs: Record<string, FieldSpec<unknown>>): D {
  const out: Record<string, unknown> = {}
  for (const [k, spec] of Object.entries(specs)) {
    const raw = (instance as Record<string, unknown>)[k]
    out[toSnake(k)] = spec.redact ? null : raw === undefined ? null : raw
  }
  return out as D
}

const EXECUTOR_SPECS = { defaultTimeout: num(30, 1, 600), maxRetries: num(3, 0, 10, true), retryDelay: num(1, 0.1, 60), maxConcurrentExecutions: num(10, 1, 100, true), enableMetrics: bool(true), enableCaching: bool(false), cacheTtl: num(3600, 60, 86_400, true) }
export class ExecutorConfig {
  readonly defaultTimeout!: number; readonly maxRetries!: number; readonly retryDelay!: number
  readonly maxConcurrentExecutions!: number; readonly enableMetrics!: boolean; readonly enableCaching!: boolean; readonly cacheTtl!: number
  constructor(input: unknown = {}) { hydrateFrozen(this, input, 'executor', EXECUTOR_SPECS) }
  toJSON(): ExecutorConfigData { return serializeFields<ExecutorConfigData>(this, EXECUTOR_SPECS) }
}

const MEMORY_SPECS = { maxShortTerm: num(10, 1, 1_000, true), maxWorking: num(5, 1, 100, true), maxLongTerm: num(1_000, 100, 100_000, true), enableEmbeddings: bool(false), embeddingModel: optStr(), enablePersistence: bool(false), persistencePath: optStr(), autoConsolidate: bool(true), consolidationThreshold: num(0.8, 0.1, 1) }
export class MemoryConfig {
  readonly maxShortTerm!: number; readonly maxWorking!: number; readonly maxLongTerm!: number
  readonly enableEmbeddings!: boolean; readonly embeddingModel!: string | undefined; readonly enablePersistence!: boolean
  readonly persistencePath!: string | undefined; readonly autoConsolidate!: boolean; readonly consolidationThreshold!: number
  constructor(input: unknown = {}) { hydrateFrozen(this, input, 'memory', MEMORY_SPECS) }
  toJSON(): MemoryConfigData { return serializeFields<MemoryConfigData>(this, MEMORY_SPECS) }
}

const SECURITY_SPECS = { enableInputValidation: bool(true), enableOutputSanitization: bool(true), maxInputLength: num(10_000, 100, 1_000_000, true), maxOutputLength: num(10_000, 100, 1_000_000, true), allowedFunctions: optStrArr(), blockedFunctions: optStrArr(), enableRateLimiting: bool(true), rateLimitPerMinute: num(60, 1, 1_000, true), rateLimitPerHour: num(1_000, 10, 10_000, true), enableAuthentication: bool(false), apiKey: optStr(true), apiKeyEnvVar: str('XERXES_API_KEY') }
export class SecurityConfig {
  readonly enableInputValidation!: boolean; readonly enableOutputSanitization!: boolean
  readonly maxInputLength!: number; readonly maxOutputLength!: number
  readonly allowedFunctions!: readonly string[] | undefined; readonly blockedFunctions!: readonly string[] | undefined
  readonly enableRateLimiting!: boolean; readonly rateLimitPerMinute!: number; readonly rateLimitPerHour!: number
  readonly enableAuthentication!: boolean; readonly apiKey!: string | undefined; readonly apiKeyEnvVar!: string
  constructor(input: unknown = {}) { hydrateFrozen(this, input, 'security', SECURITY_SPECS) }
  toJSON(): SecurityConfigData { return serializeFields<SecurityConfigData>(this, SECURITY_SPECS) }
}

const LLM_BASE_SPECS = { provider: enm(LLMProvider, 'openai'), model: str('gpt-4'), apiKey: optStr(true), apiKeyEnvVar: str('OPENAI_API_KEY'), baseUrl: optStr(), temperature: num(DEFAULT_TEMPERATURE, 0, 2), maxTokens: num(DEFAULT_MAX_OUTPUT_TOKENS, 1, 1_000_000, true), topP: num(DEFAULT_TOP_P, 0, 1), topK: num(DEFAULT_TOP_K, 0, 100, true), frequencyPenalty: num(0, -2, 2), presencePenalty: num(0, -2, 2), repetitionPenalty: num(1, 0.1, 2), timeout: num(60, 1, 600), maxRetries: num(3, 0, 10, true), enableStreaming: bool(true), enableCaching: bool(false) }
export class LLMConfig {
  readonly provider!: LLMProvider; readonly model!: string; readonly apiKey!: string | undefined; readonly apiKeyEnvVar!: string
  readonly baseUrl!: string | undefined; readonly temperature!: number; readonly maxTokens!: number; readonly topP!: number
  readonly topK!: number; readonly frequencyPenalty!: number; readonly presencePenalty!: number
  readonly repetitionPenalty!: number; readonly timeout!: number; readonly maxRetries!: number
  readonly enableStreaming!: boolean; readonly enableCaching!: boolean
  constructor(input: unknown = {}, environment: ConfigEnvironment = process.env) {
    const openAi = (plainRecord(input, 'llm').provider ?? LLMProvider.OPENAI) === LLMProvider.OPENAI
    const outTokens = num(openAi ? DEFAULT_MAX_OUTPUT_TOKENS : 2_048, 1, 1_000_000, true)
    const values = parseFields(input, 'llm', { ...LLM_BASE_SPECS, maxTokens: { ...outTokens, parse: (v, p) => (openAi && v === -1 ? -1 : outTokens.parse(v, p)) } })
    Object.assign(this, values, { apiKey: values.apiKey ?? (environment[values.apiKeyEnvVar]?.trim() || undefined) })
    Object.freeze(this)
  }
  toJSON(): LLMConfigData { return serializeFields<LLMConfigData>(this, LLM_BASE_SPECS) }
}

const LOGGING_SPECS = { level: enm(LogLevel, 'INFO'), format: str('%(asctime)s - %(name)s - %(levelname)s - %(message)s'), filePath: optStr(), enableConsole: bool(true), enableFile: bool(false), maxFileSize: num(10_485_760, 1_024, 104_857_600, true), backupCount: num(5, 1, 100, true), enableJsonFormat: bool(false) }
export class LoggingConfig {
  readonly level!: LogLevel; readonly format!: string; readonly filePath!: string | undefined
  readonly enableConsole!: boolean; readonly enableFile!: boolean; readonly maxFileSize!: number
  readonly backupCount!: number; readonly enableJsonFormat!: boolean
  constructor(input: unknown = {}) { hydrateFrozen(this, input, 'logging', LOGGING_SPECS) }
  toJSON(): LoggingConfigData { return serializeFields<LoggingConfigData>(this, LOGGING_SPECS) }
}

const OBSERVABILITY_SPECS = {
  enableTracing: bool(false), enableMetrics: bool(true), enableProfiling: bool(false),
  traceEndpoint: optStr(), metricsEndpoint: optStr(), serviceName: str('xerxes'),
  // Keep in sync with xerxes/package.json "version"; bundled runtime cannot read package.json at load time.
  serviceVersion: str('1.0.0'), enableRequestLogging: bool(true), enableResponseLogging: bool(false), enableFunctionLogging: bool(true),
}
export class ObservabilityConfig {
  readonly enableTracing!: boolean; readonly enableMetrics!: boolean; readonly enableProfiling!: boolean
  readonly traceEndpoint!: string | undefined; readonly metricsEndpoint!: string | undefined
  readonly serviceName!: string; readonly serviceVersion!: string
  readonly enableRequestLogging!: boolean; readonly enableResponseLogging!: boolean; readonly enableFunctionLogging!: boolean
  constructor(input: unknown = {}) { hydrateFrozen(this, input, 'observability', OBSERVABILITY_SPECS) }
  toJSON(): ObservabilityConfigData { return serializeFields<ObservabilityConfigData>(this, OBSERVABILITY_SPECS) }
}

export const DEFAULT_FEATURES: Readonly<Record<string, boolean>> = Object.freeze({
  enable_agent_switching: true, enable_function_chaining: true, enable_context_awareness: true,
  enable_auto_retry: true, enable_adaptive_timeout: false, enable_smart_caching: false,
})

export class XerxesConfig {
  readonly environment!: EnvironmentType; readonly debug!: boolean
  readonly executor!: ExecutorConfig; readonly memory!: MemoryConfig; readonly security!: SecurityConfig
  readonly llm!: LLMConfig; readonly logging!: LoggingConfig; readonly observability!: ObservabilityConfig
  readonly plugins!: ConfigRecord; readonly features!: Readonly<Record<string, boolean>>

  constructor(input: unknown = {}, environment: ConfigEnvironment = process.env) {
    hydrateFrozen(this, input, 'config', {
      environment: enm(EnvironmentType, 'development'), debug: bool(false),
      executor: nested(ExecutorConfig), memory: nested(MemoryConfig), security: nested(SecurityConfig),
      llm: { defaultValue: () => new LLMConfig({}, environment), parse: v => (v instanceof LLMConfig ? v : new LLMConfig(v, environment)) },
      logging: nested(LoggingConfig), observability: nested(ObservabilityConfig),
      plugins: { defaultValue: () => Object.freeze({}) as ConfigRecord, parse: (v, p) => deepFreezeConfigValue(plainRecord(v, p), p) as ConfigRecord },
      features: { defaultValue: () => DEFAULT_FEATURES, parse: parseFeatures },
    })
  }

  static fromFile(path: string, options: ConfigSourceOptions = {}): XerxesConfig { return new XerxesConfig(readConfigFile(path), options.environment ?? process.env) }
  static fromEnv(environment: ConfigEnvironment = process.env, prefix = 'XERXES_'): XerxesConfig { return new XerxesConfig(configDataFromEnvironment(environment, prefix), environment) }

  toFile(path: string): void {
    const ext = configExtension(path)
    mkdirSync(resolve(path, '..'), { recursive: true })
    writeFileSync(path, ext === '.json' ? `${JSON.stringify(this.toJSON(), null, 2)}\n` : Bun.YAML.stringify(this.toJSON()), 'utf8')
  }

  merge(other: XerxesConfig): XerxesConfig {
    if (!(other instanceof XerxesConfig)) throw new ConfigurationError('config', 'can only merge another XerxesConfig')
    const secKey = other.security.apiKey ?? this.security.apiKey, llmKey = other.llm.apiKey ?? this.llm.apiKey
    return new XerxesConfig({
      ...deepMerge(this.toJSON(), other.toJSON()),
      security: new SecurityConfig({ ...deepMerge(this.security.toJSON(), other.security.toJSON()), ...(secKey === undefined ? {} : { api_key: secKey }) }),
      llm: new LLMConfig({ ...deepMerge(this.llm.toJSON(), other.llm.toJSON()), ...(llmKey === undefined ? {} : { api_key: llmKey }) }, {}),
    }, {})
  }

  toJSON(): XerxesConfigData {
    return {
      environment: this.environment, debug: this.debug, executor: this.executor.toJSON(), memory: this.memory.toJSON(),
      security: this.security.toJSON(), llm: this.llm.toJSON(), logging: this.logging.toJSON(),
      observability: this.observability.toJSON(), plugins: this.plugins, features: this.features,
    }
  }
}

export interface ConfigSourceOptions { readonly environment?: ConfigEnvironment }
export interface LoadConfigOptions extends ConfigSourceOptions {
  readonly allowWorkspaceConfig?: boolean; readonly cwd?: string; readonly home?: string
  readonly onIgnoredWorkspaceConfig?: (path: string) => void; readonly path?: string; readonly overrides?: Record<string, unknown>
}
export const ConfigSourceKind = { DEFAULT: 'default', USER_FILE: 'user-file', WORKSPACE_FILE: 'workspace-file', ENVIRONMENT: 'environment', OVERRIDE: 'override' } as const
export type ConfigSourceKind = (typeof ConfigSourceKind)[keyof typeof ConfigSourceKind]
export interface ConfigSourceKindInfo { readonly precedence: number; readonly label: string; readonly writable: boolean }
export const CONFIG_SOURCE_KINDS: Readonly<Record<ConfigSourceKind, ConfigSourceKindInfo>> = Object.freeze({
  default: { precedence: 0, label: 'built-in default', writable: false },
  'user-file': { precedence: 1, label: 'user config file', writable: true },
  'workspace-file': { precedence: 2, label: 'workspace config file', writable: true },
  environment: { precedence: 3, label: 'environment variable', writable: false },
  override: { precedence: 4, label: 'explicit override', writable: false },
})
export const BUILT_IN_DEFAULT_SOURCE = 'built-in default'
export interface ConfigContribution { readonly kind: ConfigSourceKind; readonly source: string; readonly value: ConfigValue }
export interface ConfigProvenanceEntry extends ConfigContribution { readonly path: string; readonly shadowed: readonly ConfigContribution[] }
export interface ConfigProvenanceLayer { readonly kind: ConfigSourceKind; readonly source: string; readonly keyCount: number }
export interface ConfigProvenanceReport { readonly layers: readonly ConfigProvenanceLayer[]; readonly counts: Readonly<Record<ConfigSourceKind, number>>; readonly entries: readonly ConfigProvenanceEntry[] }

const describeContribution = (c: ConfigContribution): string => {
  const label = CONFIG_SOURCE_KINDS[c.kind].label
  return c.source === label || c.source === BUILT_IN_DEFAULT_SOURCE ? label : `${label}: ${c.source}`
}
const formatValue = (v: ConfigValue): string => (typeof v === 'string' ? v : JSON.stringify(v))

export class ConfigProvenance {
  private readonly byPath: ReadonlyMap<string, ConfigProvenanceEntry>
  readonly layers: readonly ConfigProvenanceLayer[]
  constructor(entries: readonly ConfigProvenanceEntry[], layers: readonly ConfigProvenanceLayer[]) {
    this.byPath = new Map(entries.map(e => [e.path, e])); this.layers = Object.freeze([...layers]); Object.freeze(this)
  }
  get entries(): readonly ConfigProvenanceEntry[] { return Object.freeze([...this.byPath.values()]) }
  sourceOf(path: string): ConfigProvenanceEntry | undefined { return this.byPath.get(path) }
  explain(path: string): string {
    const entry = this.byPath.get(path)
    if (!entry) return `${path} is not a known configuration key`
    const shadowed = entry.shadowed.length ? ` (overrides ${entry.shadowed.map(describeContribution).join(', ')})` : ''
    return `${path} = ${formatValue(entry.value)} from ${describeContribution(entry)}${shadowed}`
  }
  report(): ConfigProvenanceReport {
    const counts: Record<ConfigSourceKind, number> = { default: 0, 'user-file': 0, 'workspace-file': 0, environment: 0, override: 0 }
    for (const e of this.byPath.values()) counts[e.kind] += 1
    return Object.freeze({ layers: this.layers, counts: Object.freeze(counts), entries: this.entries })
  }
  toJSON(): ConfigProvenanceReport { return this.report() }
}

export function formatConfigProvenance(provenance: ConfigProvenance, options: { readonly changedOnly?: boolean } = {}): string {
  const lines = provenance.layers.map(l => `${CONFIG_SOURCE_KINDS[l.kind].label}: ${l.source} (${l.keyCount} keys)`)
  if (lines.length) lines.push('')
  for (const e of provenance.entries) {
    if (options.changedOnly && e.kind === ConfigSourceKind.DEFAULT) continue
    lines.push(`${e.path} = ${formatValue(e.value)}  [${describeContribution(e)}]`)
    for (const s of e.shadowed) lines.push(`    shadowed: ${formatValue(s.value)} [${describeContribution(s)}]`)
  }
  return lines.join('\n')
}

export function assertConfigSourceWritable(entry: ConfigProvenanceEntry): void {
  if (!CONFIG_SOURCE_KINDS[entry.kind].writable) throw new ConfigurationError(entry.path, `is supplied by ${describeContribution(entry)}, which cannot be written`)
}

let activeConfig: XerxesConfig | undefined, activeProvenance: ConfigProvenance | undefined
export const getConfig = (): XerxesConfig => (activeConfig ??= new XerxesConfig())
export function setConfig(config: XerxesConfig, provenance?: ConfigProvenance): void {
  if (!(config instanceof XerxesConfig)) throw new ConfigurationError('config', 'must be a XerxesConfig instance')
  activeConfig = config; activeProvenance = provenance
}
export const getConfigProvenance = (): ConfigProvenance => (activeProvenance ??= provenanceFromConfig(getConfig()))

export interface ConfigResolution { readonly config: XerxesConfig; readonly provenance: ConfigProvenance }

export function resolveConfig(options: LoadConfigOptions | string = {}): ConfigResolution {
  const norm = typeof options === 'string' ? { path: options } : options
  const env = norm.environment ?? process.env, cwd = norm.cwd ?? process.cwd(), home = norm.home ?? xerxesSubdirFor(env)
  const explicitPath = norm.path ?? (env.XERXES_CONFIG_FILE?.trim() || undefined)
  const fileSource = explicitPath === undefined
    ? findDefaultConfigSource(cwd, home, { environment: env, ...(norm.allowWorkspaceConfig === undefined ? {} : { allowWorkspaceConfig: norm.allowWorkspaceConfig }), ...(norm.onIgnoredWorkspaceConfig === undefined ? {} : { onIgnoredWorkspaceConfig: norm.onIgnoredWorkspaceConfig }) })
    : { kind: classifyConfigFilePath(explicitPath, cwd, home), path: explicitPath }
  const layers: ResolutionLayer[] = [], fileData = fileSource ? readConfigFile(fileSource.path) : {}
  if (fileSource) layers.push({ kind: fileSource.kind, source: fileSource.path, data: fileData })
  const { data: envData, keySources } = environmentLayer(env)
  if (keySources.size) layers.push({ kind: ConfigSourceKind.ENVIRONMENT, source: 'XERXES_*', data: envData, keySources })
  let merged = deepMerge(fileData, envData)
  if (norm.overrides !== undefined) { layers.push({ kind: ConfigSourceKind.OVERRIDE, source: 'command line', data: norm.overrides }); merged = deepMerge(merged, norm.overrides) }
  const config = new XerxesConfig(merged, env)
  return { config, provenance: buildProvenance(config, layers) }
}

export function loadConfig(options: LoadConfigOptions | string = {}): XerxesConfig {
  const { config, provenance } = resolveConfig(options)
  setConfig(config, provenance)
  return config
}

export const WORKSPACE_CONFIG_OPT_IN_ENV = 'XERXES_ALLOW_WORKSPACE_CONFIG'
const WORKSPACE_OPT_IN_VALUES = new Set(['1', 'on', 'true', 'yes'])
const announcedWorkspaceConfigs = new Set<string>()
export interface DefaultConfigSearchOptions { readonly allowWorkspaceConfig?: boolean; readonly environment?: ConfigEnvironment; readonly onIgnoredWorkspaceConfig?: (path: string) => void }
export interface ConfigFileSource { readonly kind: typeof ConfigSourceKind.USER_FILE | typeof ConfigSourceKind.WORKSPACE_FILE; readonly path: string }

export const findDefaultConfigFile = (cwd = process.cwd(), home = xerxesSubdirFor(process.env), options: DefaultConfigSearchOptions = {}): string | undefined =>
  findDefaultConfigSource(cwd, home, options)?.path

export function findDefaultConfigSource(cwd = process.cwd(), home = xerxesSubdirFor(process.env), options: DefaultConfigSearchOptions = {}): ConfigFileSource | undefined {
  const env = options.environment ?? process.env
  const allowWorkspace = options.allowWorkspaceConfig ?? WORKSPACE_OPT_IN_VALUES.has((env[WORKSPACE_CONFIG_OPT_IN_ENV] ?? '').trim().toLowerCase())
  const homeConfig = ['config.yaml', 'config.yml', 'config.json'].map(f => join(home, f)).find(existsSync)
  const workspaceConfig = ['xerxes.yaml', 'xerxes.yml', 'xerxes.json'].map(f => join(cwd, f)).find(existsSync)
  if (workspaceConfig !== undefined && !allowWorkspace) {
    if (options.onIgnoredWorkspaceConfig !== undefined) options.onIgnoredWorkspaceConfig(workspaceConfig)
    else if (!announcedWorkspaceConfigs.has(workspaceConfig)) {
      announcedWorkspaceConfigs.add(workspaceConfig)
      console.warn(`Ignoring workspace configuration ${workspaceConfig}: a repository cannot reconfigure Xerxes by itself. Set ${WORKSPACE_CONFIG_OPT_IN_ENV}=1 or pass allowWorkspaceConfig to opt in.`)
    }
  }
  if (homeConfig !== undefined) return { kind: ConfigSourceKind.USER_FILE, path: homeConfig }
  return allowWorkspace && workspaceConfig !== undefined ? { kind: ConfigSourceKind.WORKSPACE_FILE, path: workspaceConfig } : undefined
}

const isInside = (target: string, dir: string) => { const b = resolve(dir); return target === b || target.startsWith(b.endsWith(sep) ? b : b + sep) }
const classifyConfigFilePath = (path: string, cwd: string, home: string): ConfigFileSource['kind'] => {
  const t = resolve(path)
  return isInside(t, home) ? ConfigSourceKind.USER_FILE : isInside(t, cwd) ? ConfigSourceKind.WORKSPACE_FILE : ConfigSourceKind.USER_FILE
}

export const configDataFromEnvironment = (environment: ConfigEnvironment = process.env, prefix = 'XERXES_'): Record<string, unknown> => environmentLayer(environment, prefix).data

interface ResolutionLayer { readonly kind: ConfigSourceKind; readonly source: string; readonly data: Record<string, unknown>; readonly keySources?: ReadonlyMap<string, string> }
const SECRET_LEAF_PATTERN = /^(.*_)?(api_?key|auth_token|access_token|refresh_token|secret|password|passphrase|credential)s?$/i
let defaultLeaves: ReadonlyMap<string, unknown> | undefined

function environmentLayer(environment: ConfigEnvironment = process.env, prefix = 'XERXES_') {
  const data: Record<string, unknown> = {}, keySources = new Map<string, string>()
  for (const [key, rawValue] of Object.entries(environment)) {
    if (!key.startsWith(prefix) || rawValue === undefined) continue
    const path = configPathFromEnvironmentKey(key.slice(prefix.length))
    if (!path) continue
    let parsed: unknown = rawValue
    try { parsed = JSON.parse(rawValue) as unknown } catch { /* raw string */ }
    assignPath(data, path, parsed, key); keySources.set(path.join('.'), key)
  }
  return { data, keySources }
}

function buildProvenance(config: XerxesConfig, layers: readonly ResolutionLayer[]): ConfigProvenance {
  const resolved = configLeaves(config.toJSON())
  const flattened = layers.map(layer => {
    const aligned = new Map<string, unknown>()
    for (const [path, val] of configLeaves(layer.data)) aligned.set(resolved.has(path) ? path : path.split('.').map(toSnake).join('.'), val)
    return { layer, leaves: aligned }
  })
  const wins = new Map<ResolutionLayer, number>(), entries: ConfigProvenanceEntry[] = []
  for (const path of [...resolved.keys()].sort()) {
    const contribs: ConfigContribution[] = []
    let winner: ResolutionLayer | undefined
    for (const { layer, leaves } of flattened) {
      if (!leaves.has(path)) continue
      winner = layer
      contribs.push({ kind: layer.kind, source: layer.keySources?.get(path) ?? layer.source, value: provenanceValue(path, leaves.get(path)) })
    }
    const won = contribs.at(-1)
    if (winner) wins.set(winner, (wins.get(winner) ?? 0) + 1)
    entries.push({ path, kind: won?.kind ?? ConfigSourceKind.DEFAULT, source: won?.source ?? BUILT_IN_DEFAULT_SOURCE, value: provenanceValue(path, resolved.get(path)), shadowed: Object.freeze(contribs.slice(0, -1).reverse()) })
  }
  return new ConfigProvenance(entries, layers.map(l => ({ kind: l.kind, source: l.source, keyCount: wins.get(l) ?? 0 })))
}

function provenanceFromConfig(config: XerxesConfig): ConfigProvenance {
  defaultLeaves ??= configLeaves(new XerxesConfig({}, {}).toJSON())
  const data: Record<string, unknown> = {}
  let differs = false
  for (const [path, value] of configLeaves(config.toJSON())) {
    const def = defaultLeaves.get(path)
    if (def === value || JSON.stringify(def) === JSON.stringify(value)) continue
    differs = true; assignPath(data, path.split('.'), value, 'programmatic')
  }
  return buildProvenance(config, differs ? [{ kind: ConfigSourceKind.OVERRIDE, source: 'programmatic', data }] : [])
}

function configLeaves(value: unknown, prefix = '', into = new Map<string, unknown>()): Map<string, unknown> {
  if (isPlainRecord(value) && Object.keys(value).length) {
    for (const [k, child] of Object.entries(value)) configLeaves(child, prefix ? `${prefix}.${k}` : k, into)
    return into
  }
  if (prefix) into.set(prefix, value)
  return into
}

function provenanceValue(path: string, value: unknown): ConfigValue {
  if (value !== null && value !== undefined && SECRET_LEAF_PATTERN.test(path.split('.').at(-1) ?? path)) return '[redacted]'
  try { return deepFreezeConfigValue(value, path) } catch { return String(value) }
}

export function deepMerge(base: object, override: object): Record<string, unknown> {
  const left = plainRecord(base, 'merge base'), right = plainRecord(override, 'merge override'), result: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(left)) { assertSafeKey(k, 'merge base'); result[k] = deepFreezeConfigValue(v, `merge base.${k}`) }
  for (const [k, v] of Object.entries(right)) { assertSafeKey(k, 'merge override'); result[k] = isPlainRecord(result[k]) && isPlainRecord(v) ? deepMerge(result[k], v) : deepFreezeConfigValue(v, `merge override.${k}`) }
  return result
}

function readConfigFile(path: string): Record<string, unknown> {
  const ext = configExtension(path)
  let content: string
  try { content = readFileSync(path, 'utf8') } catch (error) { throw new ConfigurationError(path, `cannot be read: ${errorMessage(error)}`, {}, { cause: error }) }
  try { return plainRecord(ext === '.json' ? JSON.parse(content) : Bun.YAML.parse(content), path) } catch (error) {
    if (error instanceof ConfigurationError) throw error
    throw new ConfigurationError(path, `contains invalid ${ext.slice(1).toUpperCase()}: ${errorMessage(error)}`, {}, { cause: error })
  }
}

function configExtension(path: string): '.json' | '.yaml' | '.yml' {
  const ext = extname(path).toLowerCase()
  if (ext === '.json' || ext === '.yaml' || ext === '.yml') return ext
  throw new ConfigurationError(path, `unsupported configuration file format: ${ext || '(none)'}`)
}

const ROOT_SECTIONS = new Set(['debug', 'environment', 'executor', 'memory', 'security', 'llm', 'logging', 'observability', 'plugins', 'features'])
const ENV_SECTIONS = ['EXECUTOR', 'MEMORY', 'SECURITY', 'LLM', 'LOGGING', 'OBSERVABILITY', 'PLUGINS', 'FEATURES'] as const

function configPathFromEnvironmentKey(suffix: string): readonly string[] | undefined {
  if (!suffix || suffix === 'CONFIG_FILE' || suffix === 'HOME') return undefined
  if (suffix.includes('__')) { const p = suffix.split('__').filter(Boolean).map(s => s.toLowerCase()); return p.length && ROOT_SECTIONS.has(p[0] ?? '') ? p : undefined }
  if (suffix === 'DEBUG' || suffix === 'ENVIRONMENT') return [suffix.toLowerCase()]
  for (const sec of ENV_SECTIONS) if (suffix.startsWith(`${sec}_`)) { const f = suffix.slice(sec.length + 1).toLowerCase(); return f ? [sec.toLowerCase(), f] : undefined }
  return undefined
}

function assignPath(target: Record<string, unknown>, path: readonly string[], value: unknown, source: string): void {
  let cur = target
  for (const seg of path.slice(0, -1)) {
    assertSafeKey(seg, source)
    const ex = cur[seg]
    if (ex === undefined) { cur = (cur[seg] = {}) as Record<string, unknown>; continue }
    if (!isPlainRecord(ex)) throw new ConfigurationError(source, `cannot assign nested setting through non-object '${seg}'`)
    cur = ex
  }
  const last = path.at(-1)
  if (!last) throw new ConfigurationError(source, 'has an empty setting path')
  assertSafeKey(last, source)
  cur[last] = value
}

function parseFields<T extends object>(input: unknown, path: string, specs: FieldSpecs<T>): T {
  const raw = plainRecord(input, path), names = new Map<string, keyof T>()
  for (const key of Object.keys(specs) as (keyof T)[]) {
    const k = String(key), snake = toSnake(k)
    names.set(k, key); if (snake !== k) names.set(snake, key)
  }
  for (const key of Object.keys(raw)) { assertSafeKey(key, path); if (!names.has(key)) throw new ConfigurationError(path, `contains unknown setting '${key}'`) }
  const parsed: Record<string, unknown> = {}
  for (const [key, spec] of Object.entries(specs) as [keyof T, FieldSpec<T[keyof T]>][]) {
    const k = String(key), snake = toSnake(k), aliases = snake === k ? [k] : [k, snake]
    const present = aliases.filter(a => Object.hasOwn(raw, a))
    if (present.length > 1) throw new ConfigurationError(path, `sets '${k}' through multiple aliases: ${present.join(', ')}`)
    parsed[k] = present.length
      ? spec.parse(raw[present[0]!], `${path}.${k}`)
      : typeof spec.defaultValue === 'function' ? (spec.defaultValue as () => T[keyof T])()
      : Array.isArray(spec.defaultValue) || isPlainRecord(spec.defaultValue) ? deepFreezeConfigValue(spec.defaultValue, 'default') : spec.defaultValue
  }
  return parsed as T
}

function parseFeatures(value: unknown, path: string): Readonly<Record<string, boolean>> {
  const features: Record<string, boolean> = { ...DEFAULT_FEATURES }
  for (const [k, v] of Object.entries(plainRecord(value, path))) {
    assertSafeKey(k, path)
    if (typeof v !== 'boolean') throw new ConfigurationError(`${path}.${k}`, 'must be a boolean')
    features[k] = v
  }
  return Object.freeze(features)
}

function deepFreezeConfigValue(value: unknown, path: string): ConfigValue {
  if (value === null || typeof value === 'string' || typeof value === 'boolean') return value
  if (typeof value === 'number') { if (!Number.isFinite(value)) throw new ConfigurationError(path, 'must not contain a non-finite number'); return value }
  if (Array.isArray(value)) return Object.freeze(value.map((item, i) => deepFreezeConfigValue(item, `${path}[${i}]`)))
  const out: Record<string, ConfigValue> = {}
  for (const [k, v] of Object.entries(plainRecord(value, path))) { assertSafeKey(k, path); out[k] = deepFreezeConfigValue(v, `${path}.${k}`) }
  return Object.freeze(out)
}
