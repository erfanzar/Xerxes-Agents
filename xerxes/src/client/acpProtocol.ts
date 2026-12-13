// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

/** Browser-pure ACP wire parsers & predicates (`types: []` safe). */

import { arr, compactObj, isPlainObject, mapFiltered, oneOf, rec, str, trimStr } from './wireSchema.js'
import type {
  AcpAgentProvider, AcpAgentTransport, AcpAuthMethodInfo, AcpAvailableCommand, AcpCatalogResult,
  AcpConfigOption, AcpConfigSelectOption, AcpDiscoveredSkill, AcpExternalAgentInfo, AcpExternalOption,
  AcpLoginPhase, AcpLoginStatus, AcpRuntimeCapabilities, AcpSessionBinding,
} from './wireTypes.js'

const ACP_PROVIDERS = new Set<string>(['xerxes', 'claude-code', 'antigravity', 'codex', 'acp'])
const ACP_TRANSPORTS = new Set<string>(['native', 'acp', 'claude-stream-json', 'codex-exec-json'])
const ACP_LOGIN_PHASES = new Set<string>(['starting', 'awaiting_code', 'waiting_browser', 'verifying', 'done', 'error', 'cancelled'])
const XERXES_NATIVE_ONLY_SKILLS = new Set(['immortals', 'immortals-swarm', 'xerxes-goal', 'xerxes-superagent', 'xerxes-hub'])

export const isCompanionAgent = (id: string): boolean => id === 'antigravity' || id === 'claude-code' || id === 'codex'
export const isExternalAcpBinding = (binding: AcpSessionBinding | null | undefined): binding is AcpSessionBinding =>
  Boolean(binding?.connected && binding.transport !== 'native' && binding.agent_id !== 'xerxes')

export function isXerxesNativeOnlySkill(name: string, source?: string): boolean {
  const clean = name.trim().toLowerCase()
  return Boolean(clean) && (XERXES_NATIVE_ONLY_SKILLS.has(clean) || clean.startsWith('immortals-') || Boolean(source && /xerxes[-_\s]?bundled/i.test(source)))
}

const strArray = (v: unknown): readonly string[] | undefined => {
  if (!Array.isArray(v)) return undefined
  const out = v.filter((i): i is string => typeof i === 'string' && i.trim().length > 0)
  return out.length > 0 ? out : undefined
}
const strRecord = (v: unknown): Readonly<Record<string, string>> | undefined => {
  if (!isPlainObject(v)) return undefined
  const out: Record<string, string> = {}
  let n = 0
  for (const [k, val] of Object.entries(v)) if (typeof val === 'string') { out[k] = val; n += 1 }
  return n > 0 ? out : undefined
}

export function parseAcpLoginStatus(value: unknown): AcpLoginStatus {
  if (!isPlainObject(value)) return { ok: false, login_id: '', phase: 'error', needs_code: false, error: 'Invalid login response' }
  const phase = oneOf<AcpLoginPhase>(value.phase, ACP_LOGIN_PHASES, value.ok === false ? 'error' : 'starting')
  return {
    ok: value.ok !== false && phase !== 'error', login_id: trimStr(value.login_id) ?? '', phase, needs_code: value.needs_code === true,
    ...compactObj({ authorization_url: trimStr(value.authorization_url), error: trimStr(value.error) }),
  }
}

export function parseAcpExternalAgent(value: unknown): AcpExternalAgentInfo | null {
  if (!isPlainObject(value)) return null
  const id = trimStr(value.id)
  if (!id) return null
  return {
    id, name: trimStr(value.name) ?? id,
    provider: oneOf<AcpAgentProvider>(value.provider, ACP_PROVIDERS, 'acp'),
    transport: oneOf<AcpAgentTransport>(value.transport, ACP_TRANSPORTS, 'acp'),
    available: value.available === true, description: str(value.description) ?? '',
    ...compactObj({
      command: trimStr(value.command), args: strArray(value.args),
      binaryPath: trimStr(value.binaryPath) ?? trimStr(value.binary_path),
      version: trimStr(value.version), installHint: trimStr(value.installHint) ?? trimStr(value.install_hint),
    }),
  }
}

export const parseAcpExternalAgents = (value: unknown): readonly AcpExternalAgentInfo[] => mapFiltered(value, i => parseAcpExternalAgent(i) ?? undefined)

const parseAcpOptions = (value: unknown): readonly AcpExternalOption[] | undefined => Array.isArray(value)
  ? mapFiltered<AcpExternalOption>(value, v => {
      if (!isPlainObject(v)) return undefined
      const id = trimStr(v.id) ?? trimStr(v.value)
      return id ? { id, name: trimStr(v.name) ?? trimStr(v.label) ?? id, ...compactObj({ description: trimStr(v.description) }) } : undefined
    })
  : undefined

export function parseAcpConfigOptions(value: unknown): readonly AcpConfigOption[] | undefined {
  if (!Array.isArray(value)) return undefined
  return mapFiltered<AcpConfigOption>(value, raw => {
    if (!isPlainObject(raw)) return undefined
    const id = trimStr(raw.id)
    if (!id) return undefined
    const options: AcpConfigSelectOption[] = []
    const pushOpt = (o: Record<string, unknown>, group?: string): void => {
      const val = trimStr(o.value) ?? trimStr(o.id)
      if (val) options.push({ value: val, name: trimStr(o.name) ?? val, ...compactObj({ description: trimStr(o.description), group: group ?? trimStr(o.group) }) })
    }
    for (const entry of arr(raw.options)) {
      if (!isPlainObject(entry)) continue
      if (Array.isArray(entry.options)) {
        const g = trimStr(entry.name) ?? trimStr(entry.group)
        for (const n of entry.options) if (isPlainObject(n)) pushOpt(n, g)
      } else pushOpt(entry)
    }
    const rawCur = raw.current_value ?? raw.currentValue
    return {
      id, name: trimStr(raw.name) ?? id, type: trimStr(raw.type) ?? 'select',
      current_value: typeof rawCur === 'boolean' || typeof rawCur === 'string' ? rawCur : '', options,
      ...compactObj({ description: trimStr(raw.description), category: trimStr(raw.category) }),
    }
  })
}

export function parseAcpAuthMethods(value: unknown): readonly AcpAuthMethodInfo[] {
  return mapFiltered<AcpAuthMethodInfo>(value, raw => {
    if (!isPlainObject(raw)) return undefined
    const id = trimStr(raw.id)
    if (!id) return undefined
    const meta = raw._meta ?? raw.meta
    return {
      id, name: trimStr(raw.name) ?? id,
      ...compactObj({ description: trimStr(raw.description), type: trimStr(raw.type), args: strArray(raw.args), env: strRecord(raw.env), meta: isPlainObject(meta) ? meta : undefined }),
    }
  })
}

export function parseAcpRuntimeCapabilities(value: unknown): AcpRuntimeCapabilities | undefined {
  if (!isPlainObject(value)) return undefined
  const p = rec(value.prompt), s = rec(value.session), m = rec(value.mcp)
  return {
    prompt: { image: p.image === true, audio: p.audio === true, embedded_context: (p.embedded_context ?? p.embeddedContext) === true },
    session: { load: s.load === true, resume: s.resume === true, list: s.list === true, fork: s.fork === true, close: s.close === true, additional_directories: (s.additional_directories ?? s.additionalDirectories) === true },
    mcp: { http: m.http === true, sse: m.sse === true },
    auth_methods: parseAcpAuthMethods(value.auth_methods ?? value.authMethods),
    ...compactObj({ meta: isPlainObject(value.meta) ? value.meta : undefined }),
  }
}

export const parseAcpAvailableCommands = (value: unknown): readonly AcpAvailableCommand[] | undefined => Array.isArray(value)
  ? mapFiltered<AcpAvailableCommand>(value, raw => {
      if (!isPlainObject(raw)) return undefined
      const name = trimStr(raw.name)
      if (!name) return undefined
      const hint = isPlainObject(raw.input) ? trimStr(raw.input.hint) : undefined
      const kind: 'command' | 'skill' | undefined = raw.kind === 'command' || raw.kind === 'skill' ? raw.kind : undefined
      return { name, ...compactObj({ description: trimStr(raw.description), input_hint: trimStr(raw.input_hint) ?? hint, kind, source: trimStr(raw.source) }) }
    })
  : undefined

export const parseAcpDiscoveredSkills = (value: unknown): readonly AcpDiscoveredSkill[] | undefined => Array.isArray(value)
  ? mapFiltered<AcpDiscoveredSkill>(value, raw => {
      if (!isPlainObject(raw)) return undefined
      const name = trimStr(raw.name)
      return name ? { name, ...compactObj({ description: trimStr(raw.description), source: trimStr(raw.source), path: trimStr(raw.path), slash_command: trimStr(raw.slash_command) ?? trimStr(raw.slashCommand) }) } : undefined
    })
  : undefined

export function parseAcpSessionBinding(value: unknown): AcpSessionBinding | null {
  if (!isPlainObject(value)) return null
  const agentId = trimStr(value.agent_id) ?? trimStr(value.agentId)
  if (!agentId) return null
  return {
    session_id: trimStr(value.session_id) ?? trimStr(value.sessionId) ?? '', agent_id: agentId,
    name: trimStr(value.name) ?? agentId,
    provider: oneOf<AcpAgentProvider>(value.provider, ACP_PROVIDERS, 'acp'),
    transport: oneOf<AcpAgentTransport>(value.transport, ACP_TRANSPORTS, 'acp'),
    cwd: str(value.cwd) ?? '', connected: value.connected === true,
    ...compactObj({
      external_session_id: trimStr(value.external_session_id) ?? trimStr(value.externalSessionId),
      command: trimStr(value.command), error: trimStr(value.error),
      agent_version: trimStr(value.agent_version) ?? trimStr(value.agentVersion),
      agent_title: trimStr(value.agent_title) ?? trimStr(value.agentTitle),
      capabilities: parseAcpRuntimeCapabilities(value.capabilities),
      current_model: trimStr(value.current_model) ?? trimStr(value.currentModel),
      current_model_name: trimStr(value.current_model_name) ?? trimStr(value.currentModelName),
      current_model_unavailable: value.current_model_unavailable === true ? (true as const) : undefined,
      models: parseAcpOptions(value.models),
      current_mode: trimStr(value.current_mode) ?? trimStr(value.currentMode),
      current_mode_name: trimStr(value.current_mode_name) ?? trimStr(value.currentModeName),
      modes: parseAcpOptions(value.modes),
      model_config_id: trimStr(value.model_config_id) ?? trimStr(value.modelConfigId),
      mode_config_id: trimStr(value.mode_config_id) ?? trimStr(value.modeConfigId),
      config_options: parseAcpConfigOptions(value.config_options ?? value.configOptions),
      thought_level: trimStr(value.thought_level) ?? trimStr(value.thoughtLevel),
      thought_levels: parseAcpOptions(value.thought_levels ?? value.thoughtLevels),
      thought_level_config_id: trimStr(value.thought_level_config_id) ?? trimStr(value.thoughtLevelConfigId),
      available_commands: parseAcpAvailableCommands(value.available_commands ?? value.availableCommands),
      discovered_skills: parseAcpDiscoveredSkills(value.discovered_skills ?? value.discoveredSkills),
      additional_directories: strArray(value.additional_directories ?? value.additionalDirectories),
      sandbox: typeof value.sandbox === 'boolean' ? value.sandbox : undefined,
      agent_override: trimStr(value.agent_override) ?? trimStr(value.agentOverride),
      mcp_server_names: strArray(value.mcp_server_names ?? value.mcpServerNames),
    }),
  }
}

export function parseAcpCatalogResult(value: unknown): AcpCatalogResult {
  const r = rec(value)
  const binding = r.binding === null ? null : parseAcpSessionBinding(r.binding)
  return {
    ok: r.ok !== false, connected: r.connected === true || Boolean(binding?.connected),
    commands: parseAcpAvailableCommands(r.commands) ?? binding?.available_commands ?? [],
    skills: parseAcpDiscoveredSkills(r.skills) ?? binding?.discovered_skills ?? [],
    config_options: parseAcpConfigOptions(r.config_options ?? r.configOptions) ?? binding?.config_options ?? [],
    ...compactObj({ binding: r.binding === undefined ? undefined : binding, capabilities: parseAcpRuntimeCapabilities(r.capabilities) ?? binding?.capabilities }),
  }
}
