// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { accessSync, constants as fsConstants, readdirSync, readFileSync, statSync, type Dirent } from 'node:fs'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { homedir, tmpdir } from 'node:os'
import { basename, delimiter, isAbsolute, join, resolve } from 'node:path'

import { asRecord, errorMessage, stringArray } from '../core/parse.js'
import { validateTurnImages, type TurnImage } from '../daemon/images.js'
import { xerxesHome } from '../daemon/paths.js'
import type {
  AcpAvailableCommand, AcpClientEvent, AcpContentBlock, AcpElicitationField, AcpElicitationFieldType,
  AcpElicitationOption, AcpElicitationRequest, AcpElicitationResponse, AcpPlanEntry, AcpUsageCost,
} from './client.js'
import { drainStreamText, mergeEnv, readStreamLines, readStringMap, safeJsonStringify } from './shared.js'
import { isAcpRecord } from './types.js'

export type { AcpAvailableCommand, AcpContentBlock, AcpUsageCost } from './client.js'

export type AcpExternalAgentProvider = 'xerxes' | 'claude-code' | 'antigravity' | 'codex' | 'acp'
export type AcpExternalAgentTransport = 'native' | 'acp' | 'claude-stream-json' | 'codex-exec-json'

export interface AcpExternalAgentInfo {
  /** Only built-in discovery can opt into a companion's quota reader. */
  readonly usageSource?: 'codex' | 'claude-code' | 'antigravity'
  /** Official agy CLI when a separate ACP binary handles conversations. */
  readonly agyCliPath?: string
  readonly id: string; readonly name: string; readonly provider: AcpExternalAgentProvider
  readonly transport: AcpExternalAgentTransport; readonly available: boolean
  readonly command?: string; readonly args?: readonly string[]; readonly env?: Readonly<Record<string, string>>
  readonly binaryPath?: string; readonly version?: string; readonly installHint?: string; readonly description: string
}

export interface AcpExternalModelOption { readonly id: string; readonly name: string; readonly description?: string }
export interface AcpExternalModeOption { readonly id: string; readonly name: string; readonly description?: string }
export interface AcpExternalConfigOptionChoice { readonly value: string; readonly name: string; readonly description?: string; readonly group?: string }
export interface AcpExternalConfigOption {
  readonly id: string; readonly name: string; readonly description?: string; readonly category?: string
  readonly type: 'select' | 'boolean' | string; readonly current_value: string | boolean
  readonly options: readonly AcpExternalConfigOptionChoice[]
}
export type AcpExternalCommandOption = AcpAvailableCommand

export interface AcpRuntimePromptCapabilities { readonly image: boolean; readonly audio: boolean; readonly embedded_context: boolean }
export interface AcpRuntimeSessionCapabilities { readonly load: boolean; readonly resume: boolean; readonly fork: boolean; readonly list: boolean; readonly close: boolean; readonly additional_directories: boolean }
export interface AcpRuntimeMcpCapabilities { readonly http: boolean; readonly sse: boolean }
export interface AcpRuntimeAuthMethod {
  readonly args?: readonly string[]; readonly description?: string; readonly env?: Readonly<Record<string, string>>
  readonly id: string; readonly meta?: Readonly<Record<string, unknown>>; readonly name: string; readonly type?: 'agent' | 'terminal' | string
}
export interface AcpRuntimeCapabilities {
  readonly prompt: AcpRuntimePromptCapabilities; readonly session: AcpRuntimeSessionCapabilities
  readonly mcp: AcpRuntimeMcpCapabilities; readonly auth_methods: readonly AcpRuntimeAuthMethod[]
  readonly meta?: Readonly<Record<string, unknown>>
}
export interface AcpDiscoveredSkill { readonly name: string; readonly description?: string; readonly source?: string; readonly path?: string; readonly slash_command?: string }
export interface AcpBridgeDiff { readonly path: string; readonly old_text?: string; readonly new_text?: string }
export interface AcpBridgeLocation { readonly path: string; readonly line?: number }

export const DEFAULT_CLAUDE_CODE_MODELS: readonly AcpExternalModelOption[] = Object.freeze([
  { id: 'claude-opus-4-6', name: 'Claude Opus 4.6', description: 'Most capable Claude model for complex reasoning and engineering' },
  { id: 'claude-sonnet-4-6', name: 'Claude Sonnet 4.6', description: 'Balanced speed and intelligence for everyday coding' },
  { id: 'claude-haiku-4-5', name: 'Claude Haiku 4.5', description: 'Fastest, lightest Claude model for quick tasks' },
  { id: 'opus', name: 'Opus', description: 'Claude Code CLI alias for the latest Opus model' },
  { id: 'sonnet', name: 'Sonnet', description: 'Claude Code CLI alias for the latest Sonnet model' },
  { id: 'haiku', name: 'Haiku', description: 'Claude Code CLI alias for the latest Haiku model' },
])

export const DEFAULT_CODEX_MODELS: readonly AcpExternalModelOption[] = Object.freeze([
  { id: 'gpt-5.4', name: 'GPT-5.4', description: 'OpenAI Codex model' },
  { id: 'gpt-5.3-codex', name: 'GPT-5.3 Codex', description: 'Coding-specialized OpenAI Codex model' },
  { id: 'gpt-5.2-codex', name: 'GPT-5.2 Codex', description: 'Reliable multi-step engineering Codex model' },
  { id: 'gpt-5.4-mini', name: 'GPT-5.4 Mini', description: 'Fast, lightweight OpenAI Codex model' },
  { id: 'o3', name: 'o3', description: 'OpenAI reasoning model' },
])

export const DEFAULT_CODEX_THOUGHT_LEVELS: readonly AcpExternalModeOption[] = Object.freeze([
  { id: 'low', name: 'Low', description: 'Fast responses with minimal reasoning' },
  { id: 'medium', name: 'Medium', description: 'Balanced reasoning depth and speed' },
  { id: 'high', name: 'High', description: 'Deep reasoning for complex engineering' },
  { id: 'xhigh', name: 'Extra high', description: 'Maximum reasoning effort' },
])

export const DEFAULT_CODEX_MODES: readonly AcpExternalModeOption[] = Object.freeze([
  { id: 'auto', name: 'Auto', description: 'Workspace-write sandbox with automatic execution' },
  { id: 'manual', name: 'Read only', description: 'Read-only sandbox without workspace edits' },
  { id: 'turbo', name: 'Full access', description: 'Bypass approvals and sandbox restrictions' },
])

export const ACP_TURBO_MODE_ID = 'turbo'
export const ACP_TURBO_MODE_OPTION: AcpExternalModeOption = Object.freeze({
  id: ACP_TURBO_MODE_ID, name: 'Turbo', description: 'Run all commands without restrictions.',
})

const NATIVE_UNRESTRICTED_ACP_MODE_KEYS: ReadonlySet<string> = new Set([
  'turbo', 'bypasspermissions', 'bypass', 'yolo', 'unrestricted', 'acceptall', 'dangerouslyskippermissions',
])

export function isUnrestrictedAcpModeId(modeId: string | undefined): boolean {
  return Boolean(modeId && NATIVE_UNRESTRICTED_ACP_MODE_KEYS.has(modeId.trim().toLowerCase().replace(/[\s_-]+/g, '')))
}

export function isAcpTurboMode(binding: AcpSessionBinding | null | undefined): boolean {
  if (!binding?.connected || binding.transport !== 'acp') return false
  if (binding.current_mode?.trim().toLowerCase() === ACP_TURBO_MODE_ID) return true
  const modeCfgId = binding.mode_config_id?.toLowerCase()
  const modeOpt = binding.config_options?.find(o =>
    (modeCfgId !== undefined && o.id.toLowerCase() === modeCfgId) || o.category?.toLowerCase() === 'mode' || o.id.toLowerCase() === 'mode')
  return typeof modeOpt?.current_value === 'string' && modeOpt.current_value.trim().toLowerCase() === ACP_TURBO_MODE_ID
}

export interface AcpSessionBinding {
  readonly session_id: string; readonly agent_id: string; readonly name: string
  readonly provider: AcpExternalAgentProvider; readonly transport: AcpExternalAgentTransport
  readonly cwd: string; readonly external_session_id?: string; readonly connected: boolean
  readonly command?: string; readonly error?: string; readonly agent_version?: string; readonly agent_title?: string
  readonly capabilities?: AcpRuntimeCapabilities; readonly current_model?: string; readonly current_model_name?: string
  /** Codex echoed a configured model absent from its live effort catalog. */
  readonly current_model_unavailable?: true
  readonly models?: readonly AcpExternalModelOption[]; readonly current_mode?: string; readonly current_mode_name?: string
  readonly modes?: readonly AcpExternalModeOption[]; readonly model_config_id?: string; readonly mode_config_id?: string
  readonly config_options?: readonly AcpExternalConfigOption[]; readonly thought_level?: string
  readonly thought_levels?: readonly AcpExternalModeOption[]; readonly thought_level_config_id?: string
  readonly available_commands?: readonly AcpExternalCommandOption[]; readonly discovered_skills?: readonly AcpDiscoveredSkill[]
  readonly additional_directories?: readonly string[]; readonly sandbox?: boolean
  readonly agent_override?: string; readonly mcp_server_names?: readonly string[]
}

export type AcpBridgeStreamEvent =
  | { readonly externalSessionId: string; readonly model?: string; readonly type: 'session_init' }
  | { readonly contentBlocks?: readonly AcpContentBlock[]; readonly meta?: Readonly<Record<string, unknown>>; readonly text: string; readonly type: 'text_delta' }
  | { readonly contentBlocks?: readonly AcpContentBlock[]; readonly text: string; readonly type: 'user_message_chunk' }
  | { readonly text: string; readonly type: 'thought_delta' }
  | {
    readonly argumentsText: string; readonly content?: string; readonly contentBlocks?: readonly AcpContentBlock[]
    readonly diff?: AcpBridgeDiff; readonly diffs?: readonly AcpBridgeDiff[]; readonly kind?: string
    readonly locations?: readonly AcpBridgeLocation[]; readonly meta?: Readonly<Record<string, unknown>>
    readonly name: string; readonly rawInput?: unknown; readonly status?: string; readonly title?: string
    readonly toolCallId: string; readonly type: 'tool_call'
  }
  | {
    readonly argumentsText?: string; readonly contentBlocks?: readonly AcpContentBlock[]
    readonly diff?: AcpBridgeDiff; readonly diffs?: readonly AcpBridgeDiff[]; readonly kind?: string
    readonly locations?: readonly AcpBridgeLocation[]; readonly meta?: Readonly<Record<string, unknown>>
    readonly name: string; readonly output?: string; readonly rawInput?: unknown; readonly status?: string
    readonly title?: string; readonly toolCallId: string; readonly type: 'tool_update'
  }
  | {
    readonly contentBlocks?: readonly AcpContentBlock[]; readonly diff?: AcpBridgeDiff; readonly diffs?: readonly AcpBridgeDiff[]
    readonly durationMs?: number; readonly isError?: boolean; readonly kind?: string
    readonly locations?: readonly AcpBridgeLocation[]; readonly meta?: Readonly<Record<string, unknown>>
    readonly name: string; readonly output: string; readonly permissionDenied?: boolean; readonly rawOutput?: unknown
    readonly title?: string; readonly toolCallId: string; readonly type: 'tool_result'
  }
  | { readonly entries: readonly AcpPlanEntry[]; readonly type: 'plan' }
  | { readonly focus: string; readonly type: 'focus' }
  | { readonly modeId: string; readonly modeName?: string; readonly type: 'mode_update' }
  | { readonly modelId: string; readonly modelName?: string; readonly type: 'model_update' }
  | { readonly configId?: string; readonly configOptions?: readonly unknown[]; readonly raw: Readonly<Record<string, unknown>>; readonly type: 'config_update'; readonly value?: string | boolean }
  | { readonly commands: readonly AcpExternalCommandOption[]; readonly type: 'available_commands' }
  | { readonly title?: string; readonly type: 'session_info'; readonly updatedAt?: string }
  | { readonly description?: string; readonly severity: string; readonly title: string; readonly type: 'notice' }
  | { readonly elicitationId: string; readonly type: 'elicitation_complete' }
  | { readonly events: readonly AcpBridgeStreamEvent[]; readonly type: 'session_replay' }
  | { readonly raw: Readonly<Record<string, unknown>>; readonly text?: string; readonly type: 'continuation' }
  | {
    readonly cachedReadTokens?: number; readonly cachedWriteTokens?: number; readonly contextSize?: number
    readonly contextUsed?: number; readonly cost?: AcpUsageCost; readonly costUsd?: number
    readonly inputTokens?: number; readonly outputTokens?: number; readonly thoughtTokens?: number
    readonly totalTokens?: number; readonly type: 'usage'
  }
  | { readonly message: string; readonly type: 'error' }

export interface CustomAcpAgentConfig {
  readonly args?: readonly string[]; readonly command: string; readonly description?: string
  readonly env?: Readonly<Record<string, string>>; readonly id: string; readonly name: string; readonly provider?: AcpExternalAgentProvider
}

export interface DiscoverExternalAcpAgentsOptions {
  readonly binaryExists?: (filePath: string) => boolean
  readonly configPath?: string
  readonly env?: Readonly<Record<string, string | undefined>>
  readonly homeDir?: string
  readonly readConfigText?: (filePath: string) => string | undefined
  readonly resolveBinary?: (name: string, extraDirs: readonly string[]) => string | undefined
}

const VALID_PROVIDERS: ReadonlySet<string> = new Set(['xerxes', 'claude-code', 'antigravity', 'codex', 'acp'])
const CLAUDE_INSTALL_HINT = 'Install Claude Code (claude) or @zed-industries/claude-agent-acp'
const ANTIGRAVITY_INSTALL_HINT = 'Install Antigravity CLI (agy) so `agy acp` is on PATH, or set XERXES_ANTIGRAVITY_ACP_CMD'
const CODEX_INSTALL_HINT = 'Install @agentclientprotocol/codex-acp (`codex-acp`) or @openai/codex (`codex`), or set XERXES_CODEX_ACP_CMD'

// Bounded stat-gated caches to avoid redundant sync file reads & frontmatter parses.
const MAX_TEXT_CACHE = 128
const MAX_SKILL_CACHE = 512
interface StatCachedText { readonly ino: number; readonly mtimeMs: number; readonly size: number; readonly text: string }
interface StatCachedSkill { readonly entry: RuntimeDiscoveredEntry | null; readonly ino: number; readonly mtimeMs: number; readonly size: number }
const textFileCache = new Map<string, StatCachedText>()
const skillEntryCache = new Map<string, StatCachedSkill>()

function setBounded<K, V>(map: Map<K, V>, key: K, val: V, max: number): void {
  if (map.size >= max && !map.has(key)) { const first = map.keys().next().value; if (first !== undefined) map.delete(first) }
  map.set(key, val)
}

function readStatCachedText(filePath: string, maxBytes?: number): string | undefined {
  try {
    const st = statSync(filePath)
    if (!st.isFile() || (maxBytes !== undefined && st.size > maxBytes)) { textFileCache.delete(filePath); return undefined }
    const hit = textFileCache.get(filePath)
    if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size && hit.ino === st.ino) return hit.text
    const text = readFileSync(filePath, 'utf8')
    setBounded(textFileCache, filePath, { ino: st.ino, mtimeMs: st.mtimeMs, size: st.size, text }, MAX_TEXT_CACHE)
    return text
  } catch { textFileCache.delete(filePath); return undefined }
}

/** Split a shell-like command override (`agy acp --flag`) into command + args. */
export function splitCommandString(commandLine: string): readonly string[] {
  const tokens: string[] = []
  let current = '', quote: '"' | "'" | null = null, escaped = false
  for (const ch of commandLine.trim()) {
    if (escaped) { current += ch; escaped = false; continue }
    if (ch === '\\' && quote !== "'") { escaped = true; continue }
    if (quote) { if (ch === quote) quote = null; else current += ch; continue }
    if (ch === '"' || ch === "'") { quote = ch; continue }
    if (/\s/.test(ch)) { if (current.length) { tokens.push(current); current = '' } continue }
    current += ch
  }
  if (current.length) tokens.push(current)
  return tokens
}

function defaultBinaryExists(filePath: string): boolean {
  try { accessSync(filePath, process.platform === 'win32' ? fsConstants.F_OK : fsConstants.X_OK); return true }
  catch { return false }
}

/** Resolve a command name or explicit path against PATH and standard install locations. */
export function resolveExecutablePath(
  command: string,
  options: { readonly binaryExists?: (filePath: string) => boolean; readonly env?: Readonly<Record<string, string | undefined>>; readonly extraDirs?: readonly string[] } = {},
): string | undefined {
  const trimmed = command.trim()
  if (!trimmed) return undefined
  const exists = options.binaryExists ?? defaultBinaryExists
  const env = options.env ?? process.env
  const home = env.HOME?.trim() || homedir()
  const expanded = trimmed.startsWith('~/') || trimmed.startsWith('~\\') ? resolve(home, trimmed.slice(2)) : trimmed
  if (isAbsolute(expanded) || expanded.includes('/') || expanded.includes('\\')) return exists(expanded) ? expanded : undefined
  const pathDirs = (env.PATH ?? '').split(delimiter).map(e => e.trim()).filter(Boolean)
  const searchDirs = [...new Set([...pathDirs, ...(options.extraDirs ?? [])])]
  const exts = process.platform === 'win32' ? ['', '.exe', '.cmd', '.bat'] : ['']
  for (const dir of searchDirs) {
    for (const ext of exts) {
      const candidate = join(dir, `${expanded}${ext}`)
      if (exists(candidate)) return candidate
    }
  }
  return undefined
}

/** Parse and validate custom agent declarations from `~/.xerxes/acp-agents.json`. */
export function parseCustomAcpAgentsConfig(rawJson: string): readonly CustomAcpAgentConfig[] {
  let parsed: unknown
  try { parsed = JSON.parse(rawJson) as unknown } catch { return [] }
  const entries = Array.isArray(parsed) ? parsed : isAcpRecord(parsed) && Array.isArray(parsed.agents) ? parsed.agents : []
  const out: CustomAcpAgentConfig[] = []
  const seen = new Set<string>()
  for (const item of entries) {
    if (!isAcpRecord(item)) continue
    const id = typeof item.id === 'string' ? item.id.trim() : ''
    const name = typeof item.name === 'string' ? item.name.trim() : ''
    const command = typeof item.command === 'string' ? item.command.trim() : ''
    if (!id || !name || !command || id === 'xerxes' || seen.has(id)) continue
    const args = Array.isArray(item.args) ? stringArray(item.args) : undefined
    const envMap = readStringMap(item.env)
    const rawProv = typeof item.provider === 'string' ? item.provider.trim().toLowerCase() : ''
    const provider: AcpExternalAgentProvider = VALID_PROVIDERS.has(rawProv) ? rawProv as AcpExternalAgentProvider : 'acp'
    const description = typeof item.description === 'string' && item.description.trim() ? item.description.trim() : undefined
    seen.add(id)
    out.push({
      id, name, command, provider,
      ...(args?.length ? { args } : {}), ...(envMap ? { env: envMap } : {}), ...(description ? { description } : {}),
    })
  }
  return out
}

/** Discover available agent runtimes (Xerxes, Claude Code, Antigravity, Codex, and custom ACP agents). */
export function discoverExternalAcpAgents(options: DiscoverExternalAcpAgentsOptions = {}): readonly AcpExternalAgentInfo[] {
  const env = options.env ?? process.env
  const home = options.homeDir ?? (env.HOME?.trim() || homedir())
  const bunBin = join(env.BUN_INSTALL?.trim() || join(home, '.bun'), 'bin')
  const claudeExtraDirs = [join(home, '.local', 'bin'), join(home, '.claude', 'local'), bunBin, '/opt/homebrew/bin', '/usr/local/bin']
  const antigravityExtraDirs = [join(home, '.local', 'bin'), join(home, '.gemini', 'antigravity', 'bin'), bunBin, '/opt/homebrew/bin', '/usr/local/bin']

  // Per-call directory/file memoizer avoids repeated accessSync calls on missing dirs when using default FS.
  const useDefaultFs = !options.binaryExists && !options.resolveBinary
  const dirExists = useDefaultFs ? new Map<string, boolean>() : undefined
  const fileExists = useDefaultFs ? new Map<string, boolean>() : undefined
  const cachedExists = useDefaultFs ? (filePath: string): boolean => {
    const hit = fileExists!.get(filePath)
    if (hit !== undefined) return hit
    const res = defaultBinaryExists(filePath)
    fileExists!.set(filePath, res)
    return res
  } : options.binaryExists
  const filterDirs = (dirs: readonly string[]): readonly string[] => !dirExists ? dirs : dirs.filter(d => {
    let ok = dirExists.get(d)
    if (ok === undefined) { try { ok = statSync(d).isDirectory() } catch { ok = false }; dirExists.set(d, ok) }
    return ok
  })
  const resolveBin = (name: string, extraDirs: readonly string[]): string | undefined =>
    options.resolveBinary
      ? options.resolveBinary(name, extraDirs)
      : resolveExecutablePath(name, { ...(cachedExists ? { binaryExists: cachedExists } : {}), env, extraDirs: filterDirs(extraDirs) })

  const agents: AcpExternalAgentInfo[] = [
    { id: 'xerxes', name: 'Xerxes', provider: 'xerxes', transport: 'native', available: true, description: 'Native Bun multi-agent runtime & Swarm' },
    discoverClaudeCodeAgent(env, claudeExtraDirs, resolveBin),
    discoverAntigravityAgent(env, antigravityExtraDirs, resolveBin),
    discoverCodexAgent(env, home, claudeExtraDirs, resolveBin),
  ]

  const configPath = options.configPath ?? join(resolveXerxesHome(env, home), 'acp-agents.json')
  const rawConfig = readOptionalText(configPath, options.readConfigText)
  if (rawConfig) {
    for (const cfg of parseCustomAcpAgentsConfig(rawConfig)) {
      const binaryPath = resolveBin(cfg.command, claudeExtraDirs)
      const info: AcpExternalAgentInfo = {
        id: cfg.id, name: cfg.name, provider: cfg.provider ?? 'acp', transport: 'acp',
        available: Boolean(binaryPath), command: binaryPath ?? cfg.command, args: cfg.args ?? [],
        ...(cfg.env && Object.keys(cfg.env).length ? { env: cfg.env } : {}),
        ...(binaryPath ? { binaryPath } : { installHint: `Ensure "${cfg.command}" is installed and executable on PATH.` }),
        description: cfg.description ?? `Custom stdio ACP agent (${cfg.command})`,
      }
      const idx = agents.findIndex(item => item.id === cfg.id)
      if (idx >= 0) agents[idx] = info; else agents.push(info)
    }
  }
  return agents
}

function discoverEnvOverride(
  id: string, name: string, provider: AcpExternalAgentProvider, envKey: string, overrideRaw: string,
  installHint: string, description: string, extraDirs: readonly string[],
  resolveBin: (name: string, extraDirs: readonly string[]) => string | undefined,
): AcpExternalAgentInfo {
  const tokens = splitCommandString(overrideRaw)
  const cmd = tokens[0] ?? ''
  const binaryPath = cmd ? resolveBin(cmd, extraDirs) : undefined
  return {
    id, name, provider, transport: 'acp', available: Boolean(binaryPath),
    ...(binaryPath ? { command: binaryPath, binaryPath } : cmd ? { command: cmd } : {}),
    args: tokens.slice(1),
    ...(binaryPath ? {} : { installHint: `${envKey} binary "${cmd || overrideRaw}" was not found. ${installHint}` }),
    description,
  }
}

function discoverClaudeCodeAgent(
  env: Readonly<Record<string, string | undefined>>, extraDirs: readonly string[],
  resolveBin: (name: string, extraDirs: readonly string[]) => string | undefined,
): AcpExternalAgentInfo {
  const overrideRaw = env.XERXES_CLAUDE_ACP_CMD?.trim()
  if (overrideRaw) {
    return discoverEnvOverride('claude-code', 'Claude Code', 'claude-code', 'XERXES_CLAUDE_ACP_CMD', overrideRaw,
      CLAUDE_INSTALL_HINT, 'Claude Code via configured ACP bridge (XERXES_CLAUDE_ACP_CMD)', extraDirs, resolveBin)
  }
  for (const acpBin of ['claude-agent-acp', 'claude-code-acp']) {
    const found = resolveBin(acpBin, extraDirs)
    if (found) return { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'acp', available: true, command: found, args: [], binaryPath: found, description: `Claude Code via native ACP stdio bridge (${acpBin})`, usageSource: 'claude-code' }
  }
  const claudeBin = resolveBin('claude', extraDirs)
  if (claudeBin) {
    return { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'claude-stream-json', available: true, command: claudeBin, args: ['-p', '--output-format', 'stream-json', '--verbose'], binaryPath: claudeBin, description: 'Claude Code CLI via stream-json bidirectional runner', usageSource: 'claude-code' }
  }
  return { id: 'claude-code', name: 'Claude Code', provider: 'claude-code', transport: 'acp', available: false, installHint: CLAUDE_INSTALL_HINT, description: 'Anthropic Claude Code (ACP or stream-json)' }
}

function discoverAntigravityAgent(
  env: Readonly<Record<string, string | undefined>>, extraDirs: readonly string[],
  resolveBin: (name: string, extraDirs: readonly string[]) => string | undefined,
): AcpExternalAgentInfo {
  const overrideRaw = env.XERXES_ANTIGRAVITY_ACP_CMD?.trim()
  if (overrideRaw) {
    return discoverEnvOverride('antigravity', 'Antigravity', 'antigravity', 'XERXES_ANTIGRAVITY_ACP_CMD', overrideRaw,
      ANTIGRAVITY_INSTALL_HINT, 'Google Antigravity via configured ACP command (XERXES_ANTIGRAVITY_ACP_CMD)', extraDirs, resolveBin)
  }
  const directAcp = resolveBin('antigravity-acp', extraDirs)
  const agyBin = resolveBin('agy', extraDirs)
  if (directAcp) {
    return {
      id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true,
      command: directAcp, args: [], binaryPath: directAcp,
      ...(agyBin ? { agyCliPath: agyBin, usageSource: 'antigravity' as const } : {}),
      description: 'Google Antigravity via native ACP stdio server (antigravity-acp)',
    }
  }
  if (agyBin) {
    return { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true, command: agyBin, args: ['acp'], binaryPath: agyBin, description: 'Google Antigravity CLI via `agy acp` stdio bridge', usageSource: 'antigravity' }
  }
  const antigravityBin = resolveBin('antigravity', extraDirs)
  if (antigravityBin) {
    return { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: true, command: antigravityBin, args: ['acp'], binaryPath: antigravityBin, description: 'Google Antigravity CLI via `antigravity acp` stdio bridge' }
  }
  return { id: 'antigravity', name: 'Antigravity', provider: 'antigravity', transport: 'acp', available: false, installHint: ANTIGRAVITY_INSTALL_HINT, description: 'Google Antigravity ACP agent' }
}

function discoverCodexAgent(
  env: Readonly<Record<string, string | undefined>>, home: string, extraDirs: readonly string[],
  resolveBin: (name: string, extraDirs: readonly string[]) => string | undefined,
): AcpExternalAgentInfo {
  const overrideRaw = env.XERXES_CODEX_ACP_CMD?.trim()
  if (overrideRaw) {
    return discoverEnvOverride('codex', 'Codex', 'codex', 'XERXES_CODEX_ACP_CMD', overrideRaw,
      CODEX_INSTALL_HINT, 'OpenAI Codex via configured ACP command (XERXES_CODEX_ACP_CMD)', extraDirs, resolveBin)
  }
  const foundCli = resolveBin('codex', extraDirs)
  // Finder can inherit Homebrew PATH without ~/.local/bin; prefer standalone Codex there.
  const userBin = join(home, '.local', 'bin')
  const guiSystemCli = process.platform === 'darwin' && isAbsolute(home)
    && (foundCli === '/opt/homebrew/bin/codex' || foundCli === '/usr/local/bin/codex')
    && !(env.PATH ?? '').split(delimiter).includes(userBin)
  const codexBin = guiSystemCli ? resolveBin(join(userBin, 'codex'), []) ?? foundCli : foundCli
  const adapterEnv = !env.CODEX_PATH && codexBin && isAbsolute(codexBin)
    && (process.platform !== 'win32' || /\.exe$/i.test(codexBin)) ? { env: { CODEX_PATH: codexBin } } : {}

  for (const acpBin of ['codex-acp', 'codex-agent-acp']) {
    const found = resolveBin(acpBin, extraDirs)
    if (found) return { id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', available: true, command: found, args: [], binaryPath: found, ...adapterEnv, description: `OpenAI Codex via native ACP stdio bridge (${acpBin})`, usageSource: 'codex' }
  }
  const dataDir = process.platform === 'darwin' ? join(home, 'Library', 'Application Support', 'Zed')
    : process.platform === 'linux' ? join(env.XDG_DATA_HOME || join(home, '.local', 'share'), 'zed') : undefined
  if (dataDir && isAbsolute(dataDir)) {
    const script = join(dataDir, 'external_agents', 'registry', 'npx', 'codex-acp', 'node_modules', '@agentclientprotocol', 'codex-acp', 'dist', 'index.js')
    const adapter = resolveBin(script, [])
    const bun = adapter && (basename(process.execPath) === 'bun' ? process.execPath : resolveBin('bun', extraDirs))
    if (adapter && bun) return { id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', available: true, command: bun, binaryPath: bun, args: [adapter], ...adapterEnv, description: 'Codex ACP adapter installed by Zed', usageSource: 'codex' }
  }
  if (codexBin) {
    return { id: 'codex', name: 'Codex', provider: 'codex', transport: 'codex-exec-json', available: true, command: codexBin, args: ['exec', '--json'], binaryPath: codexBin, description: 'OpenAI Codex CLI via `codex exec --json` streaming runner', usageSource: 'codex' }
  }
  return { id: 'codex', name: 'Codex', provider: 'codex', transport: 'acp', available: false, installHint: CODEX_INSTALL_HINT, description: 'OpenAI Codex via ACP or `codex exec --json`' }
}

function resolveXerxesHome(env: Readonly<Record<string, string | undefined>>, home: string): string {
  const override = env.XERXES_HOME?.trim()
  if (override === '~') return home
  if (override?.startsWith('~/') || override?.startsWith('~\\')) return resolve(home, override.slice(2))
  if (override) return resolve(override)
  return env === process.env ? xerxesHome() : join(home, '.xerxes')
}

function readOptionalText(filePath: string, customReader?: (path: string) => string | undefined): string | undefined {
  if (customReader) { try { return customReader(filePath) } catch { return undefined } }
  return readStatCachedText(filePath)
}

export interface AcpToolMetaSnapshot {
  readonly contentBlocks?: readonly AcpContentBlock[]; readonly diff?: AcpBridgeDiff
  readonly diffs?: readonly AcpBridgeDiff[]; readonly kind?: string; readonly locations?: readonly AcpBridgeLocation[]
  readonly settledOutput?: string; readonly settledRawInput?: unknown; readonly title?: string
}

const wireDiffsOf = (
  diffs: readonly { readonly newText?: string; readonly oldText?: string; readonly path: string }[] | undefined,
  single: { readonly newText?: string; readonly oldText?: string; readonly path: string } | undefined,
): readonly AcpBridgeDiff[] | undefined => {
  const src = diffs?.length ? diffs : single ? [single] : []
  return src.length ? src.map(d => ({ path: d.path, ...(d.oldText !== undefined ? { old_text: d.oldText } : {}), ...(d.newText !== undefined ? { new_text: d.newText } : {}) })) : undefined
}

const mergeToolMeta = (prev: AcpToolMetaSnapshot | undefined, inc: AcpToolMetaSnapshot, keepSettled = false): AcpToolMetaSnapshot => {
  const diffs = inc.diffs ?? prev?.diffs
  const diff = inc.diff ?? diffs?.[0] ?? prev?.diff
  const contentBlocks = inc.contentBlocks ?? prev?.contentBlocks
  const locations = inc.locations ?? prev?.locations
  const kind = inc.kind ?? prev?.kind
  const title = inc.title ?? prev?.title
  return {
    ...(diff ? { diff } : {}), ...(diffs ? { diffs } : {}), ...(contentBlocks ? { contentBlocks } : {}),
    ...(locations ? { locations } : {}), ...(kind ? { kind } : {}), ...(title ? { title } : {}),
    ...(keepSettled && prev?.settledOutput !== undefined ? { settledOutput: prev.settledOutput } : {}),
    ...(keepSettled && prev?.settledRawInput !== undefined ? { settledRawInput: prev.settledRawInput } : {}),
  }
}

const stringifyRaw = (v: unknown): string => (typeof v === 'string' ? v : safeJsonStringify(v))

const NON_TERMINAL_STATUSES = new Set(['pending', 'in_progress', 'running', 'queued', 'waiting'])
const TERMINAL_STATUSES = new Set(['completed', 'failed', 'error', 'cancelled', 'canceled', 'rejected', 'denied'])

/** Convert an {@link AcpClientEvent} into a unified {@link AcpBridgeStreamEvent}. */
export function bridgeEventFromAcpClientEvent(
  event: AcpClientEvent,
  toolNamesById: Map<string, string>,
  toolMetaById?: Map<string, AcpToolMetaSnapshot>,
  settledToolCallIds?: Set<string>,
): AcpBridgeStreamEvent | undefined {
  switch (event.type) {
    case 'text_delta':
      return { type: 'text_delta', text: event.text, ...(event.contentBlocks?.length ? { contentBlocks: event.contentBlocks } : {}), ...(event.meta ? { meta: event.meta } : {}) }
    case 'user_message_chunk':
      return { type: 'user_message_chunk', text: event.text, ...(event.contentBlocks?.length ? { contentBlocks: event.contentBlocks } : {}) }
    case 'thought_delta': return { type: 'thought_delta', text: event.text }
    case 'tool_call': {
      toolNamesById.set(event.toolCallId, event.name)
      const diffs = wireDiffsOf(event.diffs, event.diff), diff = diffs?.[0]
      const contentBlocks = event.contentBlocks?.length ? event.contentBlocks : undefined
      const locations = event.locations?.length ? event.locations : undefined
      if (toolMetaById && (diff || diffs || contentBlocks || locations || event.kind || event.title)) {
        toolMetaById.set(event.toolCallId, mergeToolMeta(toolMetaById.get(event.toolCallId), {
          ...(diff ? { diff } : {}), ...(diffs ? { diffs } : {}), ...(contentBlocks ? { contentBlocks } : {}),
          ...(locations ? { locations } : {}), ...(event.kind ? { kind: event.kind } : {}), ...(event.title ? { title: event.title } : {}),
        }))
      }
      return {
        type: 'tool_call', toolCallId: event.toolCallId, name: event.name,
        argumentsText: event.rawInput === undefined ? '' : stringifyRaw(event.rawInput),
        ...(event.rawInput !== undefined ? { rawInput: event.rawInput } : {}),
        ...(event.title ? { title: event.title } : {}), ...(event.kind ? { kind: event.kind } : {}),
        ...(event.status ? { status: event.status } : {}), ...(event.content !== undefined ? { content: event.content } : {}),
        ...(diff ? { diff } : {}), ...(diffs ? { diffs } : {}),
        ...(contentBlocks ? { contentBlocks } : {}), ...(locations ? { locations } : {}),
        ...(event.meta ? { meta: event.meta } : {}),
      }
    }
    case 'tool_call_update': {
      const name = event.name ?? toolNamesById.get(event.toolCallId) ?? 'tool'
      if (event.name) toolNamesById.set(event.toolCallId, event.name)
      const diffs = wireDiffsOf(event.diffs, event.diff), diff = diffs?.[0]
      const contentBlocks = event.contentBlocks?.length ? event.contentBlocks : undefined
      const locations = event.locations?.length ? event.locations : undefined
      const prevMeta = toolMetaById?.get(event.toolCallId)
      const incMeta: AcpToolMetaSnapshot = {
        ...(diff ? { diff } : {}), ...(diffs ? { diffs } : {}), ...(contentBlocks ? { contentBlocks } : {}),
        ...(locations ? { locations } : {}), ...(event.kind ? { kind: event.kind } : {}), ...(event.title ? { title: event.title } : {}),
      }
      if (toolMetaById && (diff || diffs || contentBlocks || locations || event.kind || event.title)) {
        toolMetaById.set(event.toolCallId, mergeToolMeta(prevMeta, incMeta, true))
      }
      const st = event.status?.trim().toLowerCase() ?? ''
      const settled = TERMINAL_STATUSES.has(st) || (!NON_TERMINAL_STATUSES.has(st) && (event.isError === true || event.rawOutput !== undefined || event.content !== undefined))
      const updateOutput = event.content !== undefined ? event.content : event.rawOutput !== undefined ? stringifyRaw(event.rawOutput) : undefined
      const resolvedOutput = updateOutput ?? ''
      const resolved = mergeToolMeta(toolMetaById?.get(event.toolCallId), incMeta)

      const buildUpdate = (): AcpBridgeStreamEvent => ({
        type: 'tool_update', toolCallId: event.toolCallId, name,
        ...(resolved.title ? { title: resolved.title } : {}), ...(resolved.kind ? { kind: resolved.kind } : {}),
        ...(event.status ? { status: event.status } : {}),
        ...(event.rawInput !== undefined ? { rawInput: event.rawInput, argumentsText: stringifyRaw(event.rawInput) } : {}),
        ...(updateOutput !== undefined ? { output: updateOutput } : {}),
        ...(resolved.diff ? { diff: resolved.diff } : {}), ...(resolved.diffs ? { diffs: resolved.diffs } : {}),
        ...(resolved.contentBlocks ? { contentBlocks: resolved.contentBlocks } : {}),
        ...(resolved.locations ? { locations: resolved.locations } : {}),
        ...(event.meta ? { meta: event.meta } : {}),
      })

      const shouldEmitLate = (): boolean => {
        if (event.content === undefined && event.rawOutput === undefined && !diff && !diffs?.length && !contentBlocks?.length && !locations?.length && event.rawInput === undefined && !event.title) return false
        const hasNewOutput = resolvedOutput.length > 0 && resolvedOutput !== (prevMeta?.settledOutput ?? '')
        const hasNewInput = event.rawInput !== undefined && safeJsonStringify(event.rawInput) !== safeJsonStringify(prevMeta?.settledRawInput ?? null)
        const changed = hasNewOutput || hasNewInput
          || (Boolean(diffs?.length) && safeJsonStringify(diffs) !== safeJsonStringify(prevMeta?.diffs ?? null))
          || (Boolean(contentBlocks?.length) && safeJsonStringify(contentBlocks) !== safeJsonStringify(prevMeta?.contentBlocks ?? null))
          || (Boolean(locations?.length) && safeJsonStringify(locations) !== safeJsonStringify(prevMeta?.locations ?? null))
          || (Boolean(event.title) && event.title !== prevMeta?.title)
        if (!changed) return false
        if (toolMetaById) {
          toolMetaById.set(event.toolCallId, {
            ...(toolMetaById.get(event.toolCallId) ?? {}),
            ...(hasNewOutput ? { settledOutput: resolvedOutput } : {}),
            ...(hasNewInput ? { settledRawInput: event.rawInput } : {}),
          })
        }
        return true
      }

      if (!settled) return settledToolCallIds?.has(event.toolCallId) ? (shouldEmitLate() ? buildUpdate() : undefined) : buildUpdate()
      if (settledToolCallIds) {
        if (settledToolCallIds.has(event.toolCallId)) return shouldEmitLate() ? buildUpdate() : undefined
        settledToolCallIds.add(event.toolCallId)
      }
      if (toolMetaById) {
        toolMetaById.set(event.toolCallId, { ...resolved, settledOutput: resolvedOutput, ...(event.rawInput !== undefined ? { settledRawInput: event.rawInput } : {}) })
      }
      return {
        type: 'tool_result', toolCallId: event.toolCallId, name, output: resolvedOutput,
        ...(resolved.title ? { title: resolved.title } : {}), ...(resolved.kind ? { kind: resolved.kind } : {}),
        ...(event.rawOutput !== undefined ? { rawOutput: event.rawOutput } : {}),
        ...(event.isError ? { isError: true } : {}), ...(event.permissionDenied ? { permissionDenied: true } : {}),
        ...(resolved.diff ? { diff: resolved.diff } : {}), ...(resolved.diffs ? { diffs: resolved.diffs } : {}),
        ...(resolved.contentBlocks ? { contentBlocks: resolved.contentBlocks } : {}),
        ...(resolved.locations ? { locations: resolved.locations } : {}),
        ...(event.meta ? { meta: event.meta } : {}),
      }
    }
    case 'plan': return { type: 'plan', entries: event.entries }
    case 'focus': return { type: 'focus', focus: event.focus }
    case 'mode_update': return { type: 'mode_update', modeId: event.modeId, ...(event.modeName ? { modeName: event.modeName } : {}) }
    case 'model_update': return { type: 'model_update', modelId: event.modelId, ...(event.modelName ? { modelName: event.modelName } : {}) }
    case 'config_update':
      return { type: 'config_update', ...(event.configOptions ? { configOptions: event.configOptions } : {}), ...(event.configId ? { configId: event.configId } : {}), ...(event.value !== undefined ? { value: event.value } : {}), raw: event.rawUpdate }
    case 'usage_update':
      return {
        type: 'usage',
        ...(event.contextUsed !== undefined ? { contextUsed: event.contextUsed } : {}), ...(event.contextSize !== undefined ? { contextSize: event.contextSize } : {}),
        ...(event.inputTokens !== undefined ? { inputTokens: event.inputTokens } : {}), ...(event.outputTokens !== undefined ? { outputTokens: event.outputTokens } : {}),
        ...(event.cachedReadTokens !== undefined ? { cachedReadTokens: event.cachedReadTokens } : {}), ...(event.cachedWriteTokens !== undefined ? { cachedWriteTokens: event.cachedWriteTokens } : {}),
        ...(event.thoughtTokens !== undefined ? { thoughtTokens: event.thoughtTokens } : {}), ...(event.totalTokens !== undefined ? { totalTokens: event.totalTokens } : {}),
        ...(event.cost ? { cost: event.cost } : {}), ...(event.costUsd !== undefined ? { costUsd: event.costUsd } : {}),
      }
    case 'session_info': return { type: 'session_info', ...(event.title ? { title: event.title } : {}), ...(event.updatedAt ? { updatedAt: event.updatedAt } : {}) }
    case 'available_commands': return { type: 'available_commands', commands: event.commands }
    case 'notice': return { type: 'notice', severity: event.severity, title: event.title, ...(event.description ? { description: event.description } : {}) }
    case 'elicitation_complete': return { type: 'elicitation_complete', elicitationId: event.elicitationId }
    case 'continuation': return { type: 'continuation', ...(event.text ? { text: event.text } : {}), raw: event.rawUpdate }
    case 'error': return { type: 'error', message: event.message }
    case 'stderr': case 'exit': return undefined
  }
}

// ── One-shot NDJSON CLI runners (Claude Code stream-json & Codex exec-json) ──

export interface ClaudeStreamJsonProcess {
  readonly exited: Promise<number | null>; readonly kill: () => void; readonly pid?: number
  readonly stderr?: ReadableStream<Uint8Array> | null; readonly stdout: ReadableStream<Uint8Array>
}

export type ClaudeStreamJsonSpawner = (
  binaryPath: string,
  args: readonly string[],
  options: { readonly cwd: string; readonly env?: Readonly<Record<string, string | undefined>>; readonly input: string },
) => ClaudeStreamJsonProcess

export interface ClaudeStreamJsonRunnerOptions {
  readonly binaryPath: string; readonly cwd: string; readonly env?: Readonly<Record<string, string | undefined>>
  readonly model?: string; readonly permissionMode?: string; readonly resumeSessionId?: string; readonly spawn?: ClaudeStreamJsonSpawner
}
export interface ClaudeStreamJsonPromptParams { readonly onEvent: (event: AcpBridgeStreamEvent) => void; readonly permissionMode?: string; readonly signal?: AbortSignal; readonly text: string }
export interface ClaudeStreamJsonPromptResult { readonly cancelled: boolean; readonly externalSessionId?: string; readonly stopReason: string }

abstract class BaseCliNdjsonRunner {
  protected readonly binaryPath: string
  protected readonly cwd: string
  protected readonly env: Readonly<Record<string, string | undefined>> | undefined
  protected readonly defaultPermissionMode: string | undefined
  protected readonly spawner: ClaudeStreamJsonSpawner
  protected externalSessionId: string | undefined
  protected selectedModel: string | undefined
  private activeProcess: ClaudeStreamJsonProcess | undefined
  private activeReader: ReadableStreamDefaultReader<Uint8Array> | undefined
  private activeCancelled = false

  constructor(options: ClaudeStreamJsonRunnerOptions) {
    this.binaryPath = options.binaryPath
    this.cwd = options.cwd
    this.env = options.env
    this.defaultPermissionMode = options.permissionMode
    this.externalSessionId = options.resumeSessionId?.trim() || undefined
    this.selectedModel = options.model?.trim() || undefined
    this.spawner = options.spawn ?? spawnBunClaudeStreamProcess
  }

  get sessionId(): string | undefined { return this.externalSessionId }
  get pid(): number | undefined { return this.activeProcess?.pid }
  getModel(): string | undefined { return this.selectedModel }
  setModel(modelId?: string): void { this.selectedModel = modelId?.trim() || undefined }

  cancel(): boolean {
    if (!this.activeProcess) return false
    this.activeCancelled = true
    try { this.activeProcess.kill() } catch { /* ignore */ }
    if (this.activeReader) void this.activeReader.cancel().catch(() => undefined)
    return true
  }

  async dispose(): Promise<void> {
    this.cancel()
    if (this.activeProcess) await this.activeProcess.exited.catch(() => null)
  }

  protected async execNdjsonTurn(
    args: readonly string[],
    input: string,
    signal: AbortSignal | undefined,
    onLine: (line: string) => void,
  ): Promise<{ readonly cancelled: boolean; readonly exitCode: number | null; readonly stderrText: string }> {
    this.activeCancelled = false
    const proc = this.spawner(this.binaryPath, args, { cwd: this.cwd, ...(this.env ? { env: this.env } : {}), input })
    this.activeProcess = proc
    const onAbort = () => {
      this.activeCancelled = true
      try { proc.kill() } catch { /* ignore */ }
      if (this.activeReader) void this.activeReader.cancel().catch(() => undefined)
    }
    signal?.addEventListener('abort', onAbort, { once: true })
    const stderrChunks: string[] = []
    const stderrTask = proc.stderr ? drainStreamText(proc.stderr, stderrChunks) : Promise.resolve()
    try {
      await readStreamLines(proc.stdout, onLine, { onReader: r => { this.activeReader = r } })
    } catch (err) {
      if (!this.activeCancelled && !signal?.aborted) throw err
    } finally {
      await stderrTask.catch(() => undefined)
      signal?.removeEventListener('abort', onAbort)
    }
    const exitCode = await proc.exited.catch(() => null)
    if (this.activeProcess === proc) this.activeProcess = undefined
    return { cancelled: this.activeCancelled || signal?.aborted === true, exitCode, stderrText: stderrChunks.join('').trim() }
  }
}

interface ClaudeStreamParseState {
  emittedAnyText: boolean; emittedDeltaInCurrentAssistant: boolean; emittedThinkingInCurrentAssistant: boolean
  hadErrorEvent: boolean; lastErrorMessage: string | undefined
  readonly seenToolCallIds: Set<string>; readonly toolNamesById: Map<string, string>
}

/** Streaming driver for the official Anthropic `claude` CLI (`stream-json`). */
export class ClaudeStreamJsonRunner extends BaseCliNdjsonRunner {
  async prompt(params: ClaudeStreamJsonPromptParams): Promise<ClaudeStreamJsonPromptResult> {
    const cancelledResult = (): ClaudeStreamJsonPromptResult => ({ cancelled: true, ...(this.externalSessionId ? { externalSessionId: this.externalSessionId } : {}), stopReason: 'cancelled' })
    if (params.signal?.aborted) return cancelledResult()

    const args = ['-p', '--output-format', 'stream-json', '--verbose', '--include-partial-messages']
    if (this.externalSessionId) args.push('--resume', this.externalSessionId)
    if (this.selectedModel) args.push('--model', this.selectedModel)
    const mappedMode = mapXerxesPermissionModeToClaude(params.permissionMode ?? this.defaultPermissionMode)
    if (mappedMode) args.push('--permission-mode', mappedMode)

    const state: ClaudeStreamParseState = {
      emittedAnyText: false, emittedDeltaInCurrentAssistant: false, emittedThinkingInCurrentAssistant: false,
      seenToolCallIds: new Set(), toolNamesById: new Map(), hadErrorEvent: false, lastErrorMessage: undefined,
    }
    const { cancelled, exitCode, stderrText } = await this.execNdjsonTurn(args, params.text, params.signal, line => this.handleNdjsonLine(line, state, params.onEvent))
    if (cancelled) return cancelledResult()
    if (exitCode !== 0 && exitCode !== null) {
      const detail = state.lastErrorMessage || stderrText || `claude exited with code ${exitCode}`
      if (!state.hadErrorEvent) params.onEvent({ type: 'error', message: detail })
      throw new Error(`Claude Code CLI failed (exit ${exitCode}): ${detail}`)
    }
    return { cancelled: false, ...(this.externalSessionId ? { externalSessionId: this.externalSessionId } : {}), stopReason: state.hadErrorEvent ? 'error' : 'end_turn' }
  }

  private handleNdjsonLine(line: string, state: ClaudeStreamParseState, emit: (event: AcpBridgeStreamEvent) => void): void {
    let parsed: unknown
    try { parsed = JSON.parse(line) as unknown } catch { return }
    if (!isAcpRecord(parsed)) return
    const type = typeof parsed.type === 'string' ? parsed.type : ''
    const subtype = typeof parsed.subtype === 'string' ? parsed.subtype : ''
    const frameSessionId = typeof parsed.session_id === 'string' ? parsed.session_id.trim() || undefined : undefined
    const frameModel = typeof parsed.model === 'string' ? parsed.model.trim() || undefined : undefined

    if (type === 'system' && subtype === 'init') {
      const sid = frameSessionId ?? this.externalSessionId ?? ''
      if (frameSessionId) this.externalSessionId = frameSessionId
      if (sid || frameModel) emit({ type: 'session_init', externalSessionId: sid, ...(frameModel ? { model: frameModel } : {}) })
      const initCommands = parseClaudeInitCommands(parsed)
      if (initCommands.length) emit({ type: 'available_commands', commands: initCommands })
    } else if (frameSessionId && frameSessionId !== this.externalSessionId) {
      this.externalSessionId = frameSessionId
      emit({ type: 'session_init', externalSessionId: frameSessionId, ...(frameModel ? { model: frameModel } : {}) })
    }

    if (type === 'stream_event' && isAcpRecord(parsed.event)) { this.handleStreamDeltaEvent(parsed.event, state, emit); return }
    if (type === 'content_block_delta') { this.handleStreamDeltaEvent(parsed, state, emit); return }
    if (type === 'thinking') {
      const text = typeof parsed.thinking === 'string' ? parsed.thinking : typeof parsed.text === 'string' ? parsed.text : ''
      if (text) { state.emittedThinkingInCurrentAssistant = true; emit({ type: 'thought_delta', text }) }
      return
    }
    if (type === 'assistant') {
      const msg = asRecord(parsed.message) ?? parsed
      for (const block of Array.isArray(msg.content) ? msg.content : []) {
        if (!isAcpRecord(block)) continue
        if (block.type === 'thinking') {
          const t = typeof block.thinking === 'string' ? block.thinking : typeof block.text === 'string' ? block.text : ''
          if (t && !state.emittedThinkingInCurrentAssistant) emit({ type: 'thought_delta', text: t })
        } else if (block.type === 'text' && typeof block.text === 'string' && block.text && !state.emittedDeltaInCurrentAssistant) {
          state.emittedAnyText = true; emit({ type: 'text_delta', text: block.text })
        } else if (block.type === 'tool_use') this.emitClaudeToolUse(block, state, emit)
      }
      state.emittedDeltaInCurrentAssistant = false; state.emittedThinkingInCurrentAssistant = false
      return
    }
    if (type === 'tool_use') { this.emitClaudeToolUse(parsed, state, emit); return }
    if (type === 'user') {
      const msg = asRecord(parsed.message) ?? parsed
      for (const block of Array.isArray(msg.content) ? msg.content : []) if (isAcpRecord(block) && block.type === 'tool_result') this.emitClaudeToolResult(block, state, emit)
      return
    }
    if (type === 'tool_result') { this.emitClaudeToolResult(parsed, state, emit); return }
    if (type === 'result') {
      const u = asRecord(parsed.usage)
      const inputTokens = typeof u?.input_tokens === 'number' ? u.input_tokens : undefined
      const outputTokens = typeof u?.output_tokens === 'number' ? u.output_tokens : undefined
      const costUsd = typeof parsed.total_cost_usd === 'number' ? parsed.total_cost_usd : undefined
      if (inputTokens !== undefined || outputTokens !== undefined || costUsd !== undefined) {
        emit({ type: 'usage', ...(inputTokens !== undefined ? { inputTokens } : {}), ...(outputTokens !== undefined ? { outputTokens } : {}), ...(costUsd !== undefined ? { costUsd } : {}) })
      }
      if (parsed.is_error === true || subtype === 'error' || subtype === 'error_during_execution') {
        const msg = (typeof parsed.result === 'string' && parsed.result.trim()) || (typeof parsed.error === 'string' && parsed.error.trim()) || 'Claude Code reported an error.'
        state.hadErrorEvent = true; state.lastErrorMessage = msg; emit({ type: 'error', message: msg })
      } else if (!state.emittedAnyText && typeof parsed.result === 'string' && parsed.result) {
        state.emittedAnyText = true; emit({ type: 'text_delta', text: parsed.result })
      }
    }
  }

  private handleStreamDeltaEvent(ev: Readonly<Record<string, unknown>>, state: ClaudeStreamParseState, emit: (event: AcpBridgeStreamEvent) => void): void {
    if (ev.type !== 'content_block_delta') return
    const delta = asRecord(ev.delta)
    if (!delta) return
    if (delta.type === 'text_delta' && typeof delta.text === 'string' && delta.text) {
      state.emittedAnyText = true; state.emittedDeltaInCurrentAssistant = true; emit({ type: 'text_delta', text: delta.text })
    } else if (delta.type === 'thinking_delta') {
      const thinking = typeof delta.thinking === 'string' ? delta.thinking : typeof delta.text === 'string' ? delta.text : ''
      if (thinking) { state.emittedThinkingInCurrentAssistant = true; emit({ type: 'thought_delta', text: thinking }) }
    }
  }

  private emitClaudeToolUse(block: Readonly<Record<string, unknown>>, state: ClaudeStreamParseState, emit: (event: AcpBridgeStreamEvent) => void): void {
    const toolCallId = typeof block.id === 'string' && block.id.trim() ? block.id.trim() : crypto.randomUUID()
    if (state.seenToolCallIds.has(toolCallId)) return
    state.seenToolCallIds.add(toolCallId)
    const name = typeof block.name === 'string' && block.name.trim() ? block.name.trim() : 'tool'
    state.toolNamesById.set(toolCallId, name)
    emit({ type: 'tool_call', toolCallId, name, argumentsText: block.input === undefined ? '' : stringifyRaw(block.input) })
  }

  private emitClaudeToolResult(block: Readonly<Record<string, unknown>>, state: ClaudeStreamParseState, emit: (event: AcpBridgeStreamEvent) => void): void {
    const toolCallId = (typeof block.tool_use_id === 'string' && block.tool_use_id.trim()) || (typeof block.id === 'string' && block.id.trim()) || 'tool'
    const name = (typeof block.name === 'string' && block.name.trim() ? block.name.trim() : undefined) ?? state.toolNamesById.get(toolCallId) ?? 'tool'
    emit({ type: 'tool_result', toolCallId, name, output: flattenClaudeToolResultContent(block.content), ...(block.is_error === true ? { isError: true } : {}) })
  }
}

function mapXerxesPermissionModeToClaude(mode: string | undefined): string | undefined {
  switch (mode?.trim().toLowerCase()) {
    case 'accept-all': case 'bypasspermissions': return 'bypassPermissions'
    case 'plan': return 'plan'
    case 'auto': case 'acceptedits': return 'acceptEdits'
    case 'manual': return 'manual'
    default: return undefined
  }
}

function flattenClaudeToolResultContent(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) return content.map(i => (typeof i === 'string' ? i : isAcpRecord(i) && typeof i.text === 'string' ? i.text : safeJsonStringify(i))).filter(Boolean).join('\n')
  return content === undefined || content === null ? '' : safeJsonStringify(content)
}

/** Read default model and reasoning effort from `$CODEX_HOME/config.toml` (strictly read-only). */
export function readCodexConfigDefaults(options: {
  readonly env?: Readonly<Record<string, string | undefined>>; readonly homeDir?: string; readonly readText?: (path: string) => string | undefined
} = {}): { readonly model?: string; readonly thoughtLevel?: string } {
  const env = options.env ?? process.env
  const home = options.homeDir ?? (env.HOME?.trim() || homedir())
  const codexHome = env.CODEX_HOME?.trim() ? resolve(env.CODEX_HOME.trim()) : join(home, '.codex')
  const raw = readOptionalText(join(codexHome, 'config.toml'), options.readText)
  if (!raw) return {}
  let model: string | undefined, thoughtLevel: string | undefined
  for (const line of raw.split('\n')) {
    const t = line.trim()
    if (!t || t.startsWith('#')) continue
    if (t.startsWith('[')) break
    const mm = /^model\s*=\s*["']([^"']+)["']/.exec(t)
    if (mm?.[1]) { model = mm[1].trim(); continue }
    const me = /^model_reasoning_effort\s*=\s*["']([^"']+)["']/.exec(t)
    if (me?.[1]) thoughtLevel = me[1].trim()
  }
  return { ...(model ? { model } : {}), ...(thoughtLevel ? { thoughtLevel } : {}) }
}

export interface CodexExecJsonRunnerOptions extends ClaudeStreamJsonRunnerOptions { readonly mode?: string; readonly thoughtLevel?: string }
export interface CodexExecJsonPromptParams extends ClaudeStreamJsonPromptParams { readonly images?: readonly TurnImage[] }
export type CodexExecJsonPromptResult = ClaudeStreamJsonPromptResult

interface CodexStreamParseState {
  completed: boolean; hadErrorEvent: boolean; lastErrorMessage: string | undefined
  readonly emittedTextByItemId: Map<string, string>; readonly emittedThoughtByItemId: Map<string, string>
  readonly seenToolCallIds: Set<string>; readonly settledToolCallIds: Set<string>
}

/** Streaming runner for official OpenAI Codex CLI (`codex exec --json` and `codex exec resume`). */
export class CodexExecJsonRunner extends BaseCliNdjsonRunner {
  private selectedThoughtLevel: string | undefined
  private selectedMode: string

  constructor(options: CodexExecJsonRunnerOptions) {
    super(options)
    this.selectedThoughtLevel = options.thoughtLevel?.trim() || undefined
    this.selectedMode = normalizeCodexMode(options.mode ?? options.permissionMode)
  }

  getThoughtLevel(): string | undefined { return this.selectedThoughtLevel }
  setThoughtLevel(level?: string): void { this.selectedThoughtLevel = level?.trim() || undefined }
  getMode(): string { return this.selectedMode }
  setMode(modeId?: string): void { this.selectedMode = normalizeCodexMode(modeId) }

  async prompt(params: CodexExecJsonPromptParams): Promise<CodexExecJsonPromptResult> {
    if (!params.images?.length || params.signal?.aborted) return this.runExec(params, [])
    const images = validateTurnImages(params.images.map(({ data, mediaType }) => ({ data, media_type: mediaType })))
    const dir = await mkdtemp(join(tmpdir(), 'xerxes-codex-'))
    try {
      const paths: string[] = []
      for (const image of images) {
        const path = join(dir, `image-${paths.length}.${image.mediaType.slice('image/'.length)}`)
        await writeFile(path, Buffer.from(image.data, 'base64'), { flag: 'wx', mode: 0o600 })
        paths.push(path)
      }
      return await this.runExec(params, paths)
    } finally { await rm(dir, { recursive: true, force: true }) }
  }

  private async runExec(params: CodexExecJsonPromptParams, imagePaths: readonly string[]): Promise<CodexExecJsonPromptResult> {
    const cancelledResult = (): CodexExecJsonPromptResult => ({ cancelled: true, ...(this.externalSessionId ? { externalSessionId: this.externalSessionId } : {}), stopReason: 'cancelled' })
    if (params.signal?.aborted) return cancelledResult()

    const mode = this.selectedMode || normalizeCodexMode(params.permissionMode ?? this.defaultPermissionMode)
    const resuming = Boolean(this.externalSessionId)
    const args: string[] = ['exec', ...(resuming ? ['resume'] : [])]
    for (const p of imagePaths) args.push('--image', p)
    args.push('--json', '--skip-git-repo-check')
    if (!resuming) args.push('-C', this.cwd)
    if (this.selectedModel) args.push('--model', this.selectedModel)
    if (this.selectedThoughtLevel) args.push('-c', `model_reasoning_effort="${this.selectedThoughtLevel.replace(/"/g, '')}"`)
    if (mode === 'turbo') args.push('--dangerously-bypass-approvals-and-sandbox')
    else if (mode === 'manual') args.push(...(resuming ? ['-c', 'sandbox_mode="read-only"', '-c', 'approval_policy="never"'] : ['--sandbox', 'read-only', '-c', 'approval_policy="never"']))
    else args.push('-c', 'sandbox_mode="workspace-write"', '-c', 'approval_policy="never"')
    if (resuming && this.externalSessionId) args.push(this.externalSessionId)
    args.push('-')

    const state: CodexStreamParseState = {
      completed: false, hadErrorEvent: false, lastErrorMessage: undefined,
      emittedTextByItemId: new Map(), emittedThoughtByItemId: new Map(), seenToolCallIds: new Set(), settledToolCallIds: new Set(),
    }
    const { cancelled, exitCode, stderrText } = await this.execNdjsonTurn(args, params.text, params.signal, line => this.handleNdjsonLine(line, state, params.onEvent))
    if (cancelled) return cancelledResult()
    if (exitCode !== 0 || (!state.completed && !state.hadErrorEvent)) {
      const detail = state.lastErrorMessage || stderrText || 'Codex exited without completing the turn.'
      if (!state.hadErrorEvent) params.onEvent({ type: 'error', message: detail })
      throw new Error(`Codex CLI failed (exit ${exitCode ?? 'unknown'}): ${detail}`)
    }
    return { cancelled: false, ...(this.externalSessionId ? { externalSessionId: this.externalSessionId } : {}), stopReason: state.hadErrorEvent ? 'error' : 'end_turn' }
  }

  private handleNdjsonLine(line: string, state: CodexStreamParseState, emit: (event: AcpBridgeStreamEvent) => void): void {
    let parsed: unknown
    try { parsed = JSON.parse(line) as unknown } catch { return }
    if (!isAcpRecord(parsed)) return
    const type = typeof parsed.type === 'string' ? parsed.type : ''

    if (type === 'thread.started') {
      const threadId = typeof parsed.thread_id === 'string' ? parsed.thread_id.trim() : ''
      if (threadId) {
        this.externalSessionId = threadId
        emit({ type: 'session_init', externalSessionId: threadId, ...(this.selectedModel ? { model: this.selectedModel } : {}) })
      }
      return
    }
    if (type === 'item.started' || type === 'item.updated' || type === 'item.completed') {
      const item = asRecord(parsed.item)
      if (!item) return
      const itemType = typeof item.type === 'string' ? item.type : ''
      const itemId = typeof item.id === 'string' && item.id.trim() ? item.id.trim() : `${itemType || 'item'}-${state.seenToolCallIds.size}`
      const isCompleted = type === 'item.completed'

      if (itemType === 'agent_message' || itemType === 'reasoning') {
        const full = itemType === 'agent_message'
          ? (typeof item.text === 'string' ? item.text : '')
          : typeof item.text === 'string' ? item.text
            : Array.isArray(item.summary) ? item.summary.map(s => (typeof s === 'string' ? s : isAcpRecord(s) && typeof s.text === 'string' ? s.text : '')).filter(Boolean).join('\n') : ''
        const map = itemType === 'agent_message' ? state.emittedTextByItemId : state.emittedThoughtByItemId
        const prev = map.get(itemId) ?? ''
        const delta = full.startsWith(prev) ? full.slice(prev.length) : full
        if (delta) { map.set(itemId, full); emit({ type: itemType === 'agent_message' ? 'text_delta' : 'thought_delta', text: delta }) }
        return
      }
      if (itemType === 'command_execution') {
        const command = typeof item.command === 'string' ? item.command : ''
        const output = typeof item.aggregated_output === 'string' ? item.aggregated_output : ''
        const exitCode = typeof item.exit_code === 'number' ? item.exit_code : undefined
        const status = typeof item.status === 'string' ? item.status : ''
        const title = command || 'Run command'
        if (!state.seenToolCallIds.has(itemId)) {
          state.seenToolCallIds.add(itemId)
          emit({ type: 'tool_call', toolCallId: itemId, name: 'Bash', title, kind: 'execute', argumentsText: safeJsonStringify({ command }), rawInput: { command } })
        } else if (!isCompleted && output) {
          emit({ type: 'tool_update', toolCallId: itemId, name: 'Bash', title, kind: 'execute', output })
        }
        if ((isCompleted || status === 'completed' || status === 'failed') && !state.settledToolCallIds.has(itemId)) {
          state.settledToolCallIds.add(itemId)
          const isError = status === 'failed' || (exitCode !== undefined && exitCode !== 0)
          emit({ type: 'tool_result', toolCallId: itemId, name: 'Bash', title, kind: 'execute', output: output || (exitCode !== undefined ? `exit code ${exitCode}` : 'Done'), ...(isError ? { isError: true } : {}) })
        }
        return
      }
      if (itemType === 'file_change') {
        const changes = Array.isArray(item.changes) ? item.changes.filter(isAcpRecord) : []
        const paths = changes.map(c => (typeof c.path === 'string' ? c.path : '')).filter(Boolean)
        const locations = paths.map(path => ({ path })), title = paths.length ? paths.join(', ') : 'File change'
        if (!state.seenToolCallIds.has(itemId)) {
          state.seenToolCallIds.add(itemId)
          emit({ type: 'tool_call', toolCallId: itemId, name: 'FileEdit', title, kind: 'edit', argumentsText: safeJsonStringify({ changes }), rawInput: { changes }, ...(locations.length ? { locations } : {}) })
        }
        if (isCompleted && !state.settledToolCallIds.has(itemId)) {
          state.settledToolCallIds.add(itemId)
          emit({
            type: 'tool_result', toolCallId: itemId, name: 'FileEdit', title, kind: 'edit',
            output: changes.map(c => `${String(c.kind ?? 'update')} ${String(c.path ?? '')}`).join('\n') || 'Applied',
            ...(locations.length ? { locations } : {}), ...(item.status === 'failed' ? { isError: true } : {}),
          })
        }
        return
      }
      if (itemType === 'mcp_tool_call') {
        const fullName = `${typeof item.server === 'string' ? item.server : 'mcp'}.${typeof item.tool === 'string' ? item.tool : 'tool'}`
        if (!state.seenToolCallIds.has(itemId)) {
          state.seenToolCallIds.add(itemId)
          emit({ type: 'tool_call', toolCallId: itemId, name: fullName, title: fullName, argumentsText: item.arguments === undefined ? '' : safeJsonStringify(item.arguments), ...(item.arguments !== undefined ? { rawInput: item.arguments } : {}) })
        }
        if (isCompleted && !state.settledToolCallIds.has(itemId)) {
          state.settledToolCallIds.add(itemId)
          const errObj = asRecord(item.error)
          const errMsg = typeof errObj?.message === 'string' ? errObj.message : typeof item.error === 'string' ? item.error : ''
          emit({ type: 'tool_result', toolCallId: itemId, name: fullName, title: fullName, output: errMsg || (item.result === undefined ? '' : safeJsonStringify(item.result)), ...(errMsg ? { isError: true } : {}) })
        }
        return
      }
      if (itemType === 'web_search') {
        const query = typeof item.query === 'string' ? item.query : '', title = query || 'Web search'
        if (!state.seenToolCallIds.has(itemId)) {
          state.seenToolCallIds.add(itemId)
          emit({ type: 'tool_call', toolCallId: itemId, name: 'WebSearch', title, kind: 'search', argumentsText: safeJsonStringify({ query }), rawInput: { query } })
        }
        if (isCompleted && !state.settledToolCallIds.has(itemId)) {
          state.settledToolCallIds.add(itemId)
          emit({ type: 'tool_result', toolCallId: itemId, name: 'WebSearch', title, kind: 'search', output: query ? `Searched: ${query}` : 'Completed web search' })
        }
        return
      }
      if (itemType === 'todo_list' && Array.isArray(item.items)) {
        const entries: AcpPlanEntry[] = []
        for (const e of item.items) {
          if (!isAcpRecord(e)) continue
          const content = typeof e.text === 'string' ? e.text.trim() : ''
          if (content) entries.push({ content, status: e.completed === true ? 'completed' : 'pending' })
        }
        emit({ type: 'plan', entries })
        return
      }
      if (itemType === 'error') {
        const msg = typeof item.message === 'string' ? item.message.trim() : 'Codex item failed.'
        state.hadErrorEvent = true; state.lastErrorMessage = msg; emit({ type: 'error', message: msg })
      }
      return
    }
    if (type === 'turn.completed') {
      state.completed = true
      const u = asRecord(parsed.usage)
      if (u) {
        const inputTokens = typeof u.input_tokens === 'number' ? u.input_tokens : undefined
        const cachedReadTokens = typeof u.cached_input_tokens === 'number' ? u.cached_input_tokens : undefined
        const outputTokens = typeof u.output_tokens === 'number' ? u.output_tokens : undefined
        if (inputTokens !== undefined || cachedReadTokens !== undefined || outputTokens !== undefined) {
          emit({ type: 'usage', ...(inputTokens !== undefined ? { inputTokens } : {}), ...(cachedReadTokens !== undefined ? { cachedReadTokens } : {}), ...(outputTokens !== undefined ? { outputTokens } : {}) })
        }
      }
      return
    }
    if (type === 'turn.failed' || type === 'error') {
      const errRec = asRecord(parsed.error)
      const msg = (typeof errRec?.message === 'string' && errRec.message.trim()) || (typeof parsed.message === 'string' && parsed.message.trim()) || 'Codex reported an error.'
      state.hadErrorEvent = true; state.lastErrorMessage = msg; emit({ type: 'error', message: msg })
    }
  }
}

function normalizeCodexMode(mode: string | undefined): 'auto' | 'manual' | 'turbo' {
  const c = (mode ?? '').trim().toLowerCase()
  if (c === 'turbo' || c === 'accept-all' || c === 'bypass' || c === 'bypasspermissions') return 'turbo'
  if (c === 'manual' || c === 'plan' || c === 'read-only' || c === 'readonly') return 'manual'
  return 'auto'
}

function spawnBunClaudeStreamProcess(
  binaryPath: string, args: readonly string[],
  options: { readonly cwd: string; readonly env?: Readonly<Record<string, string | undefined>>; readonly input: string },
): ClaudeStreamJsonProcess {
  const child = Bun.spawn([binaryPath, ...args], { cwd: options.cwd, env: mergeEnv(options.env), stdin: 'pipe', stdout: 'pipe', stderr: 'pipe' })
  if (child.stdin && typeof child.stdin !== 'number') { child.stdin.write(options.input); void child.stdin.end?.() }
  return {
    pid: child.pid, stdout: child.stdout, stderr: child.stderr,
    exited: child.exited.then(c => (typeof c === 'number' ? c : null)),
    kill: () => { try { child.kill() } catch { /* ignore */ } },
  }
}

export const formatAcpError = (error: unknown): string => errorMessage(error)

// ── Automatic ACP Runtime Feature & Skill Discovery ───────────────────────

const ANTIGRAVITY_BUILTIN_COMMANDS: ReadonlySet<string> = new Set([
  'goal', 'compact', 'schedule', 'browser', 'plan', 'grill-me', 'teamwork', 'learn', 'boost', 'swarm',
])
const MAX_SKILL_FRONTMATTER_BYTES = 262_144

export interface RuntimeDiscoveredEntry {
  readonly description?: string; readonly dirName?: string; readonly disableSlashCommand?: boolean
  readonly kind: 'command' | 'skill'; readonly name: string; readonly path: string; readonly source: string
}
export interface DiscoverRuntimeSkillEntriesOptions {
  readonly cwd: string; readonly env?: Readonly<Record<string, string | undefined>>; readonly homeDir?: string; readonly provider: AcpExternalAgentProvider
}
export interface ClassifyAcpRuntimeFeaturesInput {
  readonly agentName: string; readonly cwd: string; readonly env?: Readonly<Record<string, string | undefined>>
  readonly homeDir?: string; readonly includeFilesystemUnlisted?: boolean
  readonly provider: AcpExternalAgentProvider; readonly rawCommands?: readonly AcpAvailableCommand[]
}
export interface ClassifiedAcpRuntimeFeatures {
  readonly available_commands: readonly AcpExternalCommandOption[]; readonly discovered_skills: readonly AcpDiscoveredSkill[]
}

/** Parse YAML frontmatter (`name`, `description`, `disable-slash-command`) from a markdown skill/command file. */
export function parseMarkdownSkillFrontmatter(markdown: string): { readonly description?: string; readonly disableSlashCommand?: boolean; readonly name?: string } {
  const normalized = markdown.replace(/\r\n/g, '\n')
  const match = /^---\n([\s\S]*?)\n---(?:\n|$)/.exec(normalized)
  if (!match) {
    const fallback = extractLeadingMarkdownDescription(normalized)
    return fallback ? { description: fallback } : {}
  }
  const lines = match[1]!.split('\n')
  let name: string | undefined, description: string | undefined, disableSlashCommand = false
  for (let i = 0; i < lines.length; i += 1) {
    const field = /^([A-Za-z0-9_-]+)\s*:\s*(.*)$/.exec(lines[i]!)
    if (!field) continue
    const key = field[1]!.toLowerCase(), rawVal = field[2]!.trim()
    let value: string
    if (rawVal === '>' || rawVal === '>-' || rawVal === '|' || rawVal === '|-') {
      const blockLines: string[] = []
      while (i + 1 < lines.length) {
        const next = lines[i + 1]!
        if (next.trim() === '') { blockLines.push(''); i += 1; continue }
        if (/^[ \t]+/.test(next)) { blockLines.push(next.trim()); i += 1; continue }
        break
      }
      value = rawVal.startsWith('>') ? blockLines.filter(Boolean).join(' ').replace(/\s+/g, ' ').trim() : blockLines.join('\n').trim()
    } else {
      value = stripYamlQuotes(rawVal)
    }
    if (key === 'name' && value) name = value
    else if (key === 'description' && value) description = value
    else if ((key === 'disable-slash-command' || key === 'disable_slash_command') && value.toLowerCase() === 'true') disableSlashCommand = true
  }
  if (!description) description = extractLeadingMarkdownDescription(normalized.slice(match[0].length))
  return { ...(name ? { name } : {}), ...(description ? { description } : {}), ...(disableSlashCommand ? { disableSlashCommand: true } : {}) }
}

/** Inspect ONLY the external runtime's own workspace/user skill directories (never Xerxes skills). */
export function discoverRuntimeSkillEntries(options: DiscoverRuntimeSkillEntriesOptions): readonly RuntimeDiscoveredEntry[] {
  const env = options.env ?? process.env
  const home = options.homeDir ?? (env.HOME?.trim() || homedir())
  const cwd = resolve(options.cwd)
  if (options.provider === 'antigravity') {
    return [
      ...scanSkillMdDirectory(join(cwd, '.agents', 'skills'), 'Workspace'),
      ...scanSkillMdDirectory(join(home, '.gemini', 'antigravity', 'skills'), 'Antigravity'),
      ...scanSkillMdDirectory(join(home, '.gemini', 'config', 'skills'), 'Antigravity'),
      ...scanSkillMdDirectory(join(home, '.gemini', 'antigravity', 'builtin', 'skills'), 'Antigravity'),
    ]
  }
  if (options.provider === 'claude-code') {
    return [
      ...scanSkillMdDirectory(join(cwd, '.claude', 'skills'), 'Workspace'),
      ...scanMarkdownCommandsDirectory(join(cwd, '.claude', 'commands'), 'Workspace'),
      ...scanSkillMdDirectory(join(home, '.claude', 'skills'), 'Claude Code'),
      ...scanMarkdownCommandsDirectory(join(home, '.claude', 'commands'), 'Claude Code'),
    ]
  }
  return []
}

/** Classify and enrich an external ACP runtime's advertised slash commands and skills. */
export function classifyAcpRuntimeFeatures(input: ClassifyAcpRuntimeFeaturesInput): ClassifiedAcpRuntimeFeatures {
  const defaultSource = input.provider === 'antigravity' ? 'Antigravity' : input.provider === 'claude-code' ? 'Claude Code' : input.agentName.trim() || 'ACP'
  const fsEntries = discoverRuntimeSkillEntries({
    provider: input.provider, cwd: input.cwd, ...(input.env ? { env: input.env } : {}), ...(input.homeDir ? { homeDir: input.homeDir } : {}),
  })
  const byExact = new Map<string, RuntimeDiscoveredEntry>(), byNorm = new Map<string, RuntimeDiscoveredEntry>()
  const indexKey = (k: string, entry: RuntimeDiscoveredEntry) => {
    const low = k.toLowerCase(), norm = low.trim().replaceAll('_', '-')
    if (!byExact.has(low)) byExact.set(low, entry)
    if (norm && !byNorm.has(norm)) byNorm.set(norm, entry)
  }
  for (const entry of fsEntries) { indexKey(entry.name, entry); if (entry.dirName) indexKey(entry.dirName, entry) }

  const availableCommands: AcpExternalCommandOption[] = [], discoveredSkills: AcpDiscoveredSkill[] = []
  const seenCommands = new Set<string>(), seenSkills = new Set<string>()
  const addSkill = (lower: string, name: string, source: string, description?: string, path?: string) => {
    if (seenSkills.has(lower)) return
    seenSkills.add(lower)
    discoveredSkills.push({ name, ...(description ? { description } : {}), source, ...(path ? { path } : {}), slash_command: `/${name}` })
  }

  for (const raw of input.rawCommands ?? []) {
    const name = raw.name.trim().replace(/^\/+/, ''), lower = name.toLowerCase()
    if (!name || seenCommands.has(lower)) continue
    seenCommands.add(lower)
    if (input.provider === 'antigravity' && ANTIGRAVITY_BUILTIN_COMMANDS.has(lower)) {
      availableCommands.push({ name, ...(raw.description ? { description: raw.description } : {}), ...(raw.input_hint ? { input_hint: raw.input_hint } : {}), kind: 'command', source: raw.source ?? 'Antigravity' })
      continue
    }
    const matched = byExact.get(lower) ?? byNorm.get(lower.trim().replaceAll('_', '-'))
    const kind: 'command' | 'skill' = matched ? matched.kind : raw.kind === 'skill' ? 'skill' : 'command'
    const description = raw.description || matched?.description
    const source = raw.source ?? matched?.source ?? defaultSource
    availableCommands.push({ name, ...(description ? { description } : {}), ...(raw.input_hint ? { input_hint: raw.input_hint } : {}), kind, source })
    if (kind === 'skill') addSkill(lower, name, source, description, matched?.path)
  }

  if (input.includeFilesystemUnlisted) {
    for (const entry of fsEntries) {
      if (entry.disableSlashCommand) continue
      const lower = entry.name.toLowerCase()
      if (input.provider !== 'antigravity') {
        if (seenCommands.has(lower)) continue
        seenCommands.add(lower)
        availableCommands.push({ name: entry.name, ...(entry.description ? { description: entry.description } : {}), kind: entry.kind, source: entry.source })
      }
      if (entry.kind === 'skill') addSkill(lower, entry.name, entry.source, entry.description, entry.path)
    }
  }
  return { available_commands: availableCommands, discovered_skills: discoveredSkills }
}

function parseClaudeInitCommands(record: Readonly<Record<string, unknown>>): AcpAvailableCommand[] {
  const rawSlash = Array.isArray(record.slash_commands) ? record.slash_commands : Array.isArray(record.slashCommands) ? record.slashCommands : []
  const rawSkills = Array.isArray(record.skills) ? record.skills : []
  const skillNames = new Set<string>(), seen = new Set<string>(), commands: AcpAvailableCommand[] = []
  const pushList = (items: readonly unknown[], isSkillList: boolean) => {
    for (const item of items) {
      const rawName = typeof item === 'string' ? item : isAcpRecord(item) && typeof item.name === 'string' ? item.name : ''
      const name = rawName.trim().replace(/^\/+/, ''), lower = name.toLowerCase()
      if (!name) continue
      if (isSkillList) skillNames.add(lower)
      if (seen.has(lower)) continue
      seen.add(lower)
      const description = isAcpRecord(item) && typeof item.description === 'string' && item.description.trim() ? item.description.trim() : undefined
      commands.push({ name, ...(description ? { description } : {}), kind: isSkillList || skillNames.has(lower) ? 'skill' : 'command', source: 'Claude Code' })
    }
  }
  pushList(rawSkills, true)
  pushList(rawSlash, false)
  return commands
}

function readCachedSkillEntry(
  filePath: string,
  cacheKey: string,
  build: (raw: string) => RuntimeDiscoveredEntry | null,
): RuntimeDiscoveredEntry | null {
  try {
    const st = statSync(filePath)
    if (!st.isFile() || st.size > MAX_SKILL_FRONTMATTER_BYTES) { skillEntryCache.delete(cacheKey); return null }
    const hit = skillEntryCache.get(cacheKey)
    if (hit && hit.mtimeMs === st.mtimeMs && hit.size === st.size && hit.ino === st.ino) return hit.entry
    const entry = build(readFileSync(filePath, 'utf8'))
    setBounded(skillEntryCache, cacheKey, { ino: st.ino, mtimeMs: st.mtimeMs, size: st.size, entry }, MAX_SKILL_CACHE)
    return entry
  } catch { skillEntryCache.delete(cacheKey); return null }
}

function scanSkillMdDirectory(rootDir: string, source: string): RuntimeDiscoveredEntry[] {
  let dirents: Dirent[]
  try { dirents = readdirSync(rootDir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) }
  catch { return [] }
  const results: RuntimeDiscoveredEntry[] = []
  for (const d of dirents) {
    const name = String(d.name)
    if (!name || name.startsWith('.') || name === 'node_modules') continue
    const dirPath = join(rootDir, name)
    if (!d.isDirectory()) {
      if (!d.isSymbolicLink()) continue
      try { if (!statSync(dirPath).isDirectory()) continue } catch { continue }
    }
    const skillPath = join(dirPath, 'SKILL.md')
    const entry = readCachedSkillEntry(skillPath, `skill:${source}:${name}:${skillPath}`, raw => {
      const meta = parseMarkdownSkillFrontmatter(raw)
      const cleanName = (meta.name ?? name).trim().replace(/^\/+/, '')
      if (!cleanName) return null
      return {
        name: cleanName, dirName: name, kind: 'skill', source, path: skillPath,
        ...(meta.description ? { description: meta.description } : {}),
        ...(meta.disableSlashCommand ? { disableSlashCommand: true } : {}),
      }
    })
    if (entry) results.push(entry)
  }
  return results
}

function scanMarkdownCommandsDirectory(rootDir: string, source: string, prefix = '', depth = 0): RuntimeDiscoveredEntry[] {
  if (depth > 2) return []
  let dirents: Dirent[]
  try { dirents = readdirSync(rootDir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0)) }
  catch { return [] }
  const results: RuntimeDiscoveredEntry[] = []
  for (const d of dirents) {
    const entryName = String(d.name)
    if (!entryName || entryName.startsWith('.') || entryName === 'node_modules') continue
    const fullPath = join(rootDir, entryName)
    let isDir = d.isDirectory(), isFile = d.isFile()
    if (d.isSymbolicLink()) {
      try { const st = statSync(fullPath); isDir = st.isDirectory(); isFile = st.isFile() } catch { continue }
    }
    if (isDir) {
      results.push(...scanMarkdownCommandsDirectory(fullPath, source, prefix ? `${prefix}:${entryName}` : entryName, depth + 1))
      continue
    }
    if (!isFile || !entryName.toLowerCase().endsWith('.md')) continue
    const fallbackName = prefix ? `${prefix}:${basename(entryName, entryName.slice(-3))}` : basename(entryName, entryName.slice(-3))
    const entry = readCachedSkillEntry(fullPath, `cmd:${source}:${fallbackName}:${fullPath}`, raw => {
      const meta = parseMarkdownSkillFrontmatter(raw)
      const cleanName = (meta.name ?? fallbackName).trim().replace(/^\/+/, '')
      if (!cleanName) return null
      return {
        name: cleanName, kind: 'command', source, path: fullPath,
        ...(meta.description ? { description: meta.description } : {}),
        ...(meta.disableSlashCommand ? { disableSlashCommand: true } : {}),
      }
    })
    if (entry) results.push(entry)
  }
  return results
}

function stripYamlQuotes(value: string): string {
  return ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) && value.length >= 2
    ? value.slice(1, -1).trim() : value.trim()
}

function extractLeadingMarkdownDescription(markdown: string): string | undefined {
  for (const rawLine of markdown.split('\n')) {
    const line = rawLine.trim()
    if (!line || line === '---') continue
    if (line.startsWith('#')) { const h = line.replace(/^#+\s*/, '').trim(); if (h) return h.slice(0, 240); continue }
    return line.slice(0, 240)
  }
  return undefined
}

// ── ACP Elicitation -> Question Mapping ───────────────────────────────────

export interface AcpElicitationQuestionSpec {
  readonly required?: boolean
  readonly allowFreeform: boolean; readonly choiceMap: readonly AcpElicitationOption[]
  readonly fieldType: AcpElicitationFieldType; readonly id: string; readonly multiSelect: boolean
  readonly options: readonly string[]; readonly otherFieldKey?: string; readonly placeholder?: string; readonly question: string
}

/** Convert an ACP `elicitation/create` form request into Xerxes `question_request` specs. */
export function elicitationToQuestionItems(request: AcpElicitationRequest): readonly AcpElicitationQuestionSpec[] {
  if (request.mode === 'url' || !request.fields.length) return []
  const byKey = new Map(request.fields.map(f => [f.key, f]))
  const consumed = new Set<string>()
  const specs: AcpElicitationQuestionSpec[] = []
  for (const field of request.fields) {
    if (consumed.has(field.key)) continue
    const choiceMap = extractFieldChoices(field)
    const multiSelect = field.type === 'array'
    const other = choiceMap.length || multiSelect ? byKey.get(`${field.key}_other`) : undefined
    const hasOther = other !== undefined && other.type === 'string' && !other.oneOf?.length && !other.enum?.length
    if (hasOther && other) consumed.add(other.key)
    const allowFreeform = hasOther ? true : !(choiceMap.length > 0 || field.type === 'boolean')
    const fallbackQ = request.fields.length === 1 && request.message.trim() ? request.message.trim() : field.key
    const question = field.title?.trim() || field.description?.trim() || fallbackQ
    const placeholder = hasOther ? other?.title?.trim() || 'Other'
      : field.type === 'integer' ? field.description?.trim() || 'Enter an integer'
        : field.type === 'number' ? field.description?.trim() || 'Enter a number'
          : !choiceMap.length && field.description?.trim() ? field.description.trim() : undefined
    specs.push({
      id: field.key, question, required: field.required, options: choiceMap.map(c => c.title), choiceMap, fieldType: field.type, allowFreeform, multiSelect,
      ...(hasOther && other ? { otherFieldKey: other.key } : {}), ...(placeholder ? { placeholder } : {}),
    })
  }
  return specs
}

/** Translate Xerxes `question_response` answers back into an ACP `elicitation/create` response. */
export function buildElicitationResponseFromAnswers(
  specs: readonly AcpElicitationQuestionSpec[],
  answers: Readonly<Record<string, string | readonly string[]>>,
): AcpElicitationResponse {
  if (!specs.length) return { action: 'cancel' }
  let skips = 0, answered = 0
  for (const spec of specs) {
    const raw = answers[spec.id]
    if (raw === undefined) continue
    if (isSkippedElicitationAnswer(spec, raw)) skips += 1
    else if (Array.isArray(raw) ? raw.some(i => String(i).trim().length > 0) : String(raw).trim().length > 0) answered += 1
  }
  if (answered === 0) return { action: skips > 0 ? 'decline' : 'cancel' }

  const content: Record<string, unknown> = {}
  for (const spec of specs) {
    const raw = answers[spec.id]
    if (raw === undefined || isSkippedElicitationAnswer(spec, raw)) continue
    if (spec.fieldType === 'boolean') {
      const t = firstAnswerText(raw).toLowerCase()
      if (t === 'yes' || t === 'true' || t === '1') content[spec.id] = true
      else if (t === 'no' || t === 'false' || t === '0') content[spec.id] = false
      continue
    }
    if (spec.fieldType === 'number' || spec.fieldType === 'integer') {
      const t = firstAnswerText(raw)
      if (!t) continue
      const n = Number(t)
      if (Number.isFinite(n)) content[spec.id] = spec.fieldType === 'integer' ? Math.trunc(n) : n
      continue
    }
    if (spec.multiSelect) {
      const tokens = parseMultiSelectTokens(spec, raw)
      if (!tokens.length) continue
      if (spec.choiceMap.length) {
        const matchedConsts: string[] = [], seen = new Set<string>(), unmatched: string[] = []
        for (const tok of tokens) {
          const m = matchChoiceConst(spec.choiceMap, tok)
          if (m !== undefined) { if (!seen.has(m)) { seen.add(m); matchedConsts.push(m) } }
          else unmatched.push(tok)
        }
        if (matchedConsts.length) content[spec.id] = matchedConsts
        if (unmatched.length) {
          if (spec.otherFieldKey) content[spec.otherFieldKey] = unmatched.join(', ')
          else if (spec.allowFreeform) content[spec.id] = [...matchedConsts, ...unmatched]
        }
      } else content[spec.id] = tokens
      continue
    }
    const text = Array.isArray(raw) ? raw.map(i => String(i).trim()).filter(Boolean).join(', ') : String(raw).trim()
    if (!text) continue
    if (spec.choiceMap.length) {
      const m = matchChoiceConst(spec.choiceMap, text)
      if (m !== undefined) content[spec.id] = m
      else if (spec.otherFieldKey) content[spec.otherFieldKey] = text
      else if (spec.allowFreeform) content[spec.id] = text
    } else content[spec.id] = text
  }
  return Object.keys(content).length ? { action: 'accept', content } : { action: 'cancel' }
}

/** Human-readable summary of a resolved ACP elicitation for tool-result display. */
export function formatElicitationAnswersSummary(specs: readonly AcpElicitationQuestionSpec[], response: AcpElicitationResponse): string {
  if (response.action === 'decline') return 'User skipped.'
  if (response.action === 'cancel') return 'Cancelled.'
  const content = response.content ?? {}, lines: string[] = []
  for (const spec of specs) {
    const primary = content[spec.id], other = spec.otherFieldKey ? content[spec.otherFieldKey] : undefined
    const parts: string[] = []
    if (Array.isArray(primary)) {
      for (const e of primary) { const k = String(e); parts.push(spec.choiceMap.find(c => c.const === k)?.title ?? k) }
    } else if (typeof primary === 'boolean') parts.push(primary ? 'Yes' : 'No')
    else if (primary !== undefined && primary !== null && String(primary).trim() !== '') {
      const k = String(primary); parts.push(spec.choiceMap.find(c => c.const === k)?.title ?? k)
    }
    if (typeof other === 'string' && other.trim()) parts.push(other.trim())
    if (parts.length) lines.push(`${spec.question} -> ${parts.join(', ')}`)
  }
  return lines.join('\n')
}

function extractFieldChoices(field: AcpElicitationField): readonly AcpElicitationOption[] {
  if (field.type === 'boolean') return [{ const: 'true', title: 'Yes' }, { const: 'false', title: 'No' }]
  if (field.type === 'array') {
    if (field.items?.anyOf?.length) return field.items.anyOf
    if (field.items?.oneOf?.length) return field.items.oneOf
    return field.items?.enum?.length ? field.items.enum.map(v => ({ const: v, title: v })) : []
  }
  if (field.oneOf?.length) return field.oneOf
  return field.enum?.length ? field.enum.map((v, i) => ({ const: v, title: field.enumNames?.[i] ?? v })) : []
}

function matchChoiceConst(choices: readonly AcpElicitationOption[], token: string): string | undefined {
  const lower = token.trim().toLowerCase()
  return (choices.find(c => c.title === token) ?? choices.find(c => c.title.trim().toLowerCase() === lower) ?? choices.find(c => c.const === token))?.const
}

function parseMultiSelectTokens(spec: AcpElicitationQuestionSpec, raw: string | readonly string[]): string[] {
  if (Array.isArray(raw)) return raw.map(i => String(i).trim()).filter(Boolean)
  const trimmed = String(raw).trim()
  if (!trimmed) return []
  if (spec.choiceMap.length && matchChoiceConst(spec.choiceMap, trimmed) !== undefined) return [trimmed]
  if (trimmed.includes('\n')) return trimmed.split('\n').map(i => i.trim()).filter(Boolean)
  if (trimmed.includes(',') && spec.choiceMap.length) {
    const parts = trimmed.split(',').map(i => i.trim()).filter(Boolean)
    if (parts.length >= 2 && parts.every(p => matchChoiceConst(spec.choiceMap, p) !== undefined)) return parts
  }
  return [trimmed]
}

function isSkippedElicitationAnswer(spec: AcpElicitationQuestionSpec, raw: string | readonly string[]): boolean {
  if (spec.choiceMap.some(c => /^skipped$/i.test(c.title.trim()) || /^skipped$/i.test(c.const.trim()))) return false
  return Array.isArray(raw) ? raw.length === 1 && /^skipped$/i.test(String(raw[0] ?? '').trim()) : /^skipped$/i.test(String(raw).trim())
}

const firstAnswerText = (raw: string | readonly string[]): string => String(Array.isArray(raw) ? (raw[0] ?? '') : raw).trim()
