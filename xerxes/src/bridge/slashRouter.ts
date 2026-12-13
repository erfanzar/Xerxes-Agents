// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { COMMAND_REGISTRY, resolveCommand, type CommandDefinition } from './commands.js'
import { calcCost, resolveProvider, type ProviderName } from '../llms/providerRegistry.js'
import { fallbackReasoningLevels, REASONING_OFF, selectableEfforts } from '../llms/reasoningLevels.js'
import { skillMatchesPlatform, type Skill, type SkillRegistry } from '../extensions/skills.js'
import type { CostTracker } from '../runtime/costTracker.js'
import type { AgentState } from '../streaming/events.js'

const SAMPLING_PARAMS = new Set([
  'temperature', 'top_p', 'top_k', 'max_tokens', 'frequency_penalty', 'presence_penalty', 'repetition_penalty', 'min_p',
  'thinking', 'reasoning_effort', 'thinking_budget',
])
const SORTED_SAMPLING_PARAMS = [...SAMPLING_PARAMS].sort()
const SENSITIVE_CONFIG_NAME = /api[_-]?key|token|secret|password/iu
const BOOLEAN_SAMPLING_VALUES = new Map<string, boolean>([
  ['1', true], ['0', false], ['true', true], ['false', false], ['on', true], ['off', false], ['yes', true], ['no', false],
])
const NUMERIC_SAMPLING_SPECS: Readonly<Record<string, { readonly integer?: boolean; readonly min?: number; readonly max?: number; readonly exclusiveMin?: boolean }>> = {
  thinking_budget: { integer: true, min: 0 }, max_tokens: { integer: true, min: 1 }, top_k: { integer: true, min: 0 },
  temperature: { min: 0, max: 2 }, top_p: { min: 0, max: 1, exclusiveMin: true }, min_p: { min: 0, max: 1 },
  frequency_penalty: { min: -2, max: 2 }, presence_penalty: { min: -2, max: 2 }, repetition_penalty: { min: 0, exclusiveMin: true },
}
const PERMISSION_MODES = ['auto', 'accept-all', 'manual'] as const
const SKILL_NAME = /^[A-Za-z0-9_-]+$/
const SWARM_CONTROL_SUBCOMMANDS = new Set(['board', 'status', 'channels', 'stop', 'kill'])
const ROUTED_COMMANDS = new Set([
  'agents', 'clear', 'commands', 'compact', 'config', 'context', 'cost', 'debug', 'exit', 'help', 'history',
  'immortals', 'model', 'permissions', 'plan', 'provider', 'reasoning', 'sampling', 'skill', 'skill-create', 'skills',
  'swarm', 'tools', 'usage', 'verbose', 'yolo',
])

export type BridgeSlashConfig = Record<string, unknown>
export type BridgeSlashStatus = 'handled' | 'invalid' | 'unavailable' | 'unknown'
export interface ParsedBridgeSlashCommand { readonly args: string; readonly command?: CommandDefinition; readonly name: string; readonly raw: string }
export interface InvalidBridgeSlashCommand { readonly error: string; readonly raw: string }
export interface BridgeSlashResult { readonly command: string; readonly output: string; readonly status: BridgeSlashStatus }
export interface BridgeSlashModelCatalog {
  list(input: { readonly apiKey: string; readonly baseUrl: string; readonly currentModel: string }): Promise<readonly string[]> | readonly string[]
  switchModel(model: string): Promise<void> | void
}
export interface BridgeProviderProfile {
  readonly api_key: string; readonly base_url: string; readonly model: string; readonly name: string
  readonly provider: string; readonly sampling: Readonly<Record<string, unknown>>; readonly active?: boolean
}
export interface BridgeSlashProviderPort {
  active(): Promise<BridgeProviderProfile | undefined> | BridgeProviderProfile | undefined
  list(): Promise<readonly BridgeProviderProfile[]> | readonly BridgeProviderProfile[]
  saveSampling(name: string, sampling: Readonly<Record<string, unknown>>): Promise<BridgeProviderProfile | undefined> | BridgeProviderProfile | undefined
  select(name: string): Promise<BridgeProviderProfile | undefined> | BridgeProviderProfile | undefined
}
export interface BridgeSlashCompactionResult { readonly compacted: boolean; readonly error?: string; readonly keptCount?: number; readonly reason?: string; readonly summarizedCount?: number }
export interface BridgeSlashTool { readonly description: string; readonly name: string; readonly safe?: boolean }
export interface BridgeSlashAgent { readonly description: string; readonly name: string; readonly source?: string }
export interface BridgeSlashSkillsPort {
  discover?(): Promise<void> | void
  invoke(input: { readonly args: string; readonly name: string; readonly skill: Skill }): Promise<string | void> | string | void
  readonly registry: Pick<SkillRegistry, 'all' | 'get' | 'search'>
  startCreate?(name: string): Promise<string | void> | string | void
}
export interface BridgeSlashRouterHost {
  compact?(state: AgentState): Promise<BridgeSlashCompactionResult> | BridgeSlashCompactionResult
  configChanged?(config: Readonly<BridgeSlashConfig>): Promise<void> | void
  readonly costTracker?: Pick<CostTracker, 'summary'>
  exit?(): Promise<void> | void
  agents?(): Promise<readonly BridgeSlashAgent[]> | readonly BridgeSlashAgent[]
  readonly models?: BridgeSlashModelCatalog
  plan?(objective: string): Promise<string> | string
  readonly providers?: BridgeSlashProviderPort
  reasoningLevels?(): readonly string[] | undefined
  readonly skills?: BridgeSlashSkillsPort
  swarm?(args: string): Promise<string> | string
  tools?(): Promise<readonly BridgeSlashTool[]> | readonly BridgeSlashTool[]
}
export interface BridgeSlashRouterOptions {
  readonly config: BridgeSlashConfig; readonly cwd: string; readonly host?: BridgeSlashRouterHost
  readonly platform?: NodeJS.Platform; readonly state: AgentState
}

export function parseBridgeSlashCommand(raw: string): ParsedBridgeSlashCommand | InvalidBridgeSlashCommand {
  if (typeof raw !== 'string') throw new TypeError('slash command must be a string')
  const input = raw.trim()
  if (!input.startsWith('/')) return { raw, error: 'Slash commands must start with `/`.' }
  const body = input.slice(1).trim()
  if (!body) return { raw, error: 'Slash command name is required.' }
  const sep = body.search(/\s/u)
  const rawToken = sep < 0 ? body : body.slice(0, sep)
  const token = (rawToken.split('@', 1)[0] ?? '').trim().toLowerCase()
  if (!token) return { raw, error: 'Slash command name is required.' }
  const normalized = token === 'h' ? 'help' : token
  const command = resolveCommand(`/${normalized}`)
  return { raw, args: sep < 0 ? '' : body.slice(sep).trim(), name: command?.name ?? normalized, ...(command === undefined ? {} : { command }) }
}

type SlashHandler = (parsed: ParsedBridgeSlashCommand) => Promise<BridgeSlashResult> | BridgeSlashResult

export class BridgeSlashRouter {
  private readonly config: BridgeSlashConfig
  private readonly cwd: string
  private readonly host: BridgeSlashRouterHost
  private readonly platform: NodeJS.Platform | undefined
  private readonly state: AgentState
  private readonly handlers: Readonly<Record<string, SlashHandler>>

  constructor(options: BridgeSlashRouterOptions) {
    if (!options.cwd.trim()) throw new TypeError('cwd must be a non-empty string')
    this.config = options.config; this.cwd = options.cwd; this.host = options.host ?? {}
    this.platform = options.platform; this.state = options.state
    const help: SlashHandler = p => res(p.name, helpText(), 'handled')
    const toggle: SlashHandler = p => this.toggle(p.name as 'debug' | 'verbose')
    const ctx: SlashHandler = p => this.context(p)
    const think: SlashHandler = p => this.thinking(p)
    const sw: SlashHandler = p => this.swarm(p)
    this.handlers = {
      help, commands: help, model: p => this.model(p), provider: p => this.provider(p),
      cost: p => this.host.costTracker ? res(p.name, this.host.costTracker.summary(), 'handled') : unavail(p.name, 'Cost reporting requires a session cost tracker.'),
      history: p => res(p.name, `${this.state.messages.length} messages, ${this.state.turnCount} turns`, 'handled'),
      verbose: toggle, debug: toggle, thinking: think, reasoning: think,
      sampling: p => this.sampling(p), compact: p => this.compact(p), skills: p => this.skills(p),
      skill: p => this.invokeSkill(p, p.args), 'skill-create': p => this.skillCreate(p),
      clear: p => this.clear(p), context: ctx, usage: ctx, config: p => res(p.name, configText(this.config), 'handled'),
      permissions: p => this.permissions(p), yolo: p => this.yolo(p), tools: p => this.tools(p),
      plan: p => this.plan(p), agents: p => this.agents(p), immortals: sw, swarm: sw, exit: p => this.exit(p),
    }
  }

  async dispatch(raw: string): Promise<BridgeSlashResult> {
    const parsed = parseBridgeSlashCommand(raw)
    if ('error' in parsed) return res('', parsed.error, 'invalid')
    const handler = Object.hasOwn(this.handlers, parsed.name) ? this.handlers[parsed.name] : undefined
    return handler ? handler(parsed) : this.unknownOrSkill(parsed)
  }

  private async model(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const requested = p.args.trim(), models = this.host.models
    if (requested) {
      if (!models) return unavail(p.name, 'Model switching requires a configured model host.')
      const prev = cfgStr(this.config, 'model')
      await models.switchModel(requested)
      return this.commitConfig(p.name, c => { c.model = requested }, `Model set to: ${requested}`, prev ? async () => { await models.switchModel(prev) } : undefined)
    }
    const current = cfgStr(this.config, 'model') || '(none)'
    if (!models) return res(p.name, `Current model: ${current}`, 'handled')
    const available = await models.list({
      currentModel: current === '(none)' ? '' : current,
      baseUrl: cfgStr(this.config, 'base_url') || cfgStr(this.config, 'custom_base_url'),
      apiKey: cfgStr(this.config, 'api_key'),
    })
    if (!available.length) return res(p.name, `Current model: ${current}\nNo models returned by the configured model host.`, 'handled')
    return res(p.name, [`Current model: ${current}`, '', `Available models (${available.length}):`, ...available.map(n => `  ${n}${n === current ? ' (active)' : ''}`), '', 'Use /model <name> to switch'].join('\n'), 'handled')
  }

  private async provider(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const providers = this.host.providers
    if (!providers) return unavail(p.name, 'Provider profile management requires a configured provider host.')
    const requested = p.args.trim()
    if (requested) {
      const prev = await providers.active(), profile = await providers.select(requested)
      if (!profile) return res(p.name, `Could not switch to '${requested}'.`, 'unknown')
      return this.commitConfig(p.name, c => applyProfile(c, profile), `Switched to '${profile.name}'  (model: ${profile.model})`,
        prev && prev.name !== profile.name ? async () => { await providers.select(prev.name) } : undefined)
    }
    const profiles = await providers.list()
    if (!profiles.length) return res(p.name, 'No provider profiles configured.\nConfigure a provider profile before selecting one.', 'handled')
    const activeName = (await providers.active())?.name ?? profiles.find(pr => pr.active)?.name ?? ''
    return res(p.name, ['Provider profiles:', ...profiles.map(pr => `  ${pr.name === activeName ? '*' : ' '} ${pr.name.padEnd(20)}  ${pr.model}  (${pr.base_url})`), '', '* = active. Pass a profile name to switch: /provider NAME'].join('\n'), 'handled')
  }

  private toggle(name: 'debug' | 'verbose'): Promise<BridgeSlashResult> {
    const next = !Boolean(this.config[name])
    return this.commitConfig(name, c => { c[name] = next }, `${name.slice(0, 1).toUpperCase()}${name.slice(1)}: ${next}`)
  }

  private async thinking(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const target = p.args.trim().toLowerCase(), levels = thinkingLevels(this.config, this.host)
    if (!target) return res(p.name, `Thinking: ${cfgStr(this.config, 'reasoning_effort') || REASONING_OFF}  (levels: ${levels.join(' | ')})`, 'handled')
    if (!isThinkingLevel(levels, target)) return res(p.name, `Unknown thinking level: ${target}. Use ${levels.join('|')}.`, 'invalid')
    const err = await this.updateConfig(c => { c.reasoning_effort = target; c.thinking = target !== 'off' })
    if (err !== undefined) return res(p.name, err, 'unavailable')
    const profile = await this.host.providers?.active()
    if (profile !== undefined) {
      const saved = await this.host.providers?.saveSampling(profile.name, {
        thinking: target !== 'off', reasoning_effort: target === 'off' ? null : target,
        thinking_budget: target === 'off' ? 0 : this.config.thinking_budget ?? 0,
      })
      if (saved === undefined) return res(p.name, `Thinking effort set to: ${target}\nCould not persist the active profile.`, 'unavailable')
    }
    return res(p.name, `Thinking effort set to: ${target}`, 'handled')
  }

  private async sampling(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const input = p.args.trim()
    if (!input) {
      return res(p.name, [
        'Sampling parameters (current session):',
        ...SORTED_SAMPLING_PARAMS.map(param => `  ${param}: ${this.config[param] === undefined ? '(default)' : String(this.config[param])}`),
        '', 'Usage: /sampling <param> <value>', '       /sampling reset', '       /sampling save  (persist to active profile)',
      ].join('\n'), 'handled')
    }
    const [sub, ...rest] = input.split(/\s+/u), name = (sub ?? '').toLowerCase()
    if (name === 'reset') return this.commitConfig(p.name, c => { for (const param of SAMPLING_PARAMS) delete c[param] }, 'Sampling parameters reset to defaults.')
    if (name === 'save') {
      const providers = this.host.providers
      if (!providers) return unavail(p.name, 'Saving sampling requires a configured provider host.')
      const profile = await providers.active()
      if (!profile) return res(p.name, 'No active profile. Run /provider first.', 'unavailable')
      const sampling: Record<string, unknown> = {}
      for (const param of SAMPLING_PARAMS) if (this.config[param] !== undefined) sampling[param] = this.config[param]
      const saved = await providers.saveSampling(profile.name, sampling)
      return saved === undefined ? res(p.name, `Could not save sampling parameters to '${profile.name}'.`, 'unavailable') : res(p.name, `Sampling parameters saved to profile '${profile.name}'.`, 'handled')
    }
    const value = rest.join(' '), valid = SORTED_SAMPLING_PARAMS.join(', ')
    if (!value) return res(p.name, `Usage: /sampling <param> <value>\nValid params: ${valid}`, 'invalid')
    if (!SAMPLING_PARAMS.has(name)) return res(p.name, `Unknown param: ${name}\nValid: ${valid}`, 'invalid')
    const parsedValue = parseSamplingValue(name, value, thinkingLevels(this.config, this.host))
    if (parsedValue === undefined) return res(p.name, `Invalid value: ${value}`, 'invalid')
    return this.commitConfig(p.name, c => { c[name] = parsedValue }, `${name} = ${parsedValue}`)
  }

  private async compact(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (!this.host.compact) return unavail(p.name, 'Conversation compaction requires a configured session host.')
    if (this.state.messages.length < 4) return res(p.name, 'Nothing to compact (fewer than 4 messages).', 'handled')
    if (!cfgStr(this.config, 'model')) return res(p.name, 'No model configured. Run /provider first.', 'handled')
    const before = this.state.messages.length, c = await this.host.compact(this.state)
    if (!c.compacted) return res(p.name, `Compaction skipped: ${c.reason ?? 'nothing_to_compact'}${c.error ? ` (${c.error})` : ''}.`, 'handled')
    const kept = c.keptCount ?? this.state.messages.length, summarized = c.summarizedCount ?? Math.max(0, before - kept)
    return res(p.name, `Compacted ${before} messages -> ${this.state.messages.length} messages.\nSummarized ${summarized} older messages, kept ${kept} live messages.`, 'handled')
  }

  private async skills(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (!this.host.skills) return unavail(p.name, 'Skill discovery requires a configured skills host.')
    await this.host.skills.discover?.()
    const all = this.host.skills.registry.all()
    if (!all.length) return res(p.name, 'No skills found. Create one with /skill-create.', 'handled')
    return res(p.name, [`Skills (${all.length}):`, ...all.map(s => `  ${s.metadata.name}${s.metadata.tags.length ? ` [${s.metadata.tags.join(', ')}]` : ''} — ${s.metadata.description || 'No description'}`), '', 'Use /skill <name> to invoke a skill'].join('\n'), 'handled')
  }

  private async skillCreate(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const name = p.args.trim()
    if (!name) return res(p.name, 'Usage: /skill-create <name>', 'invalid')
    if (!SKILL_NAME.test(name)) return res(p.name, `Invalid skill name '${name}'. Use only letters, numbers, hyphens, and underscores.`, 'invalid')
    if (!this.host.skills?.startCreate) return unavail(p.name, 'Skill creation requires a configured native skill-authoring flow.')
    return res(p.name, (await this.host.skills.startCreate(name)) || `Creating skill '${name}'.`, 'handled')
  }

  private clear(p: ParsedBridgeSlashCommand): BridgeSlashResult {
    const s = this.state
    s.messages.length = 0; s.thinkingContent.length = 0; s.toolExecutions.length = 0
    s.turnCount = 0; s.totalApiCalls = 0; s.totalCacheCreationTokens = 0; s.totalCacheReadTokens = 0
    s.totalInputTokens = 0; s.totalOutputTokens = 0; s.usageComplete = true
    return res(p.name, 'Conversation cleared.', 'handled')
  }

  private context(p: ParsedBridgeSlashCommand): BridgeSlashResult {
    const model = cfgStr(this.config, 'model'), s = this.state
    const cost = calcCost(model, s.totalInputTokens, s.totalOutputTokens) ?? 0
    return res(p.name, [
      `CWD: ${this.cwd}`, `Model: ${model}`, `Provider: ${resolveProvider(model, this.config)}`,
      `Turns: ${s.turnCount}`, `Messages: ${s.messages.length}`,
      `Tokens: ${s.totalInputTokens} in / ${s.totalOutputTokens} out`, `Cost: $${cost.toFixed(4)}`,
    ].join('\n'), 'handled')
  }

  private permissions(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const idx = PERMISSION_MODES.indexOf((cfgStr(this.config, 'permission_mode') || 'accept-all') as (typeof PERMISSION_MODES)[number])
    const next = PERMISSION_MODES[idx < 0 ? 0 : (idx + 1) % PERMISSION_MODES.length] ?? 'auto'
    return this.commitConfig(p.name, c => { c.permission_mode = next }, `Permission mode: ${next}`)
  }

  private yolo(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const next = (cfgStr(this.config, 'permission_mode') || 'accept-all') === 'accept-all' ? 'auto' : 'accept-all'
    return this.commitConfig(p.name, c => { c.permission_mode = next }, `YOLO mode ${next === 'accept-all' ? 'ON (accept-all)' : 'OFF (auto)'}`)
  }

  private async tools(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (!this.host.tools) return unavail(p.name, 'Tool listing requires a configured execution registry host.')
    const entries = await this.host.tools()
    return res(p.name, [...entries.map(e => `  ${e.name}${e.safe ? ' [safe]' : ''} -- ${e.description.slice(0, 60)}`), `  (${entries.length} total)`].join('\n'), 'handled')
  }

  private async plan(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const obj = p.args.trim()
    if (!obj) return res(p.name, 'Usage: /plan <objective>\n\nExample: /plan refactor the auth module into separate files', 'invalid')
    return this.host.plan ? res(p.name, await this.host.plan(obj), 'handled') : unavail(p.name, 'Planning requires a configured native plan host.')
  }

  private async agents(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (!this.host.agents) return unavail(p.name, 'Agent listing requires a configured agent host.')
    const entries = await this.host.agents()
    return entries.length
      ? res(p.name, [`Agent types (${entries.length}):`, ...entries.map(a => `  ${a.name}${a.source && a.source !== 'built-in' ? ` [${a.source}]` : ''} — ${a.description}`)].join('\n'), 'handled')
      : res(p.name, 'No agent types registered.', 'handled')
  }

  private async swarm(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    const args = p.args.trim()
    if (this.host.swarm) return res(p.name, await this.host.swarm(args), 'handled')
    const lower = args.toLowerCase()
    if (args && !SWARM_CONTROL_SUBCOMMANDS.has(lower) && !lower.startsWith('kill ')) {
      const skillName = this.host.skills?.registry.get('immortals-coordinator') ? 'immortals-coordinator'
        : this.host.skills?.registry.get('swarm-coordinator') ? 'swarm-coordinator' : undefined
      if (skillName) return this.invokeSkill(p, `${skillName}:${args}`)
    }
    return unavail(p.name, 'Immortals coordination requires a configured Immortals host.')
  }

  private async exit(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (!this.host.exit) return unavail(p.name, 'Exit requires a host-owned shutdown handler.')
    await this.host.exit()
    return res(p.name, 'Exit requested.', 'handled')
  }

  private async unknownOrSkill(p: ParsedBridgeSlashCommand): Promise<BridgeSlashResult> {
    if (p.command) return unavail(p.name, `/${p.name} needs a host-owned implementation that is not configured here.`)
    if (!this.host.skills?.registry.get(p.name)) return res(p.name, `Unknown command: /${p.name} (type /help)`, 'unknown')
    return this.invokeSkill(p, `${p.name}${p.args ? `:${p.args}` : ''}`)
  }

  private async invokeSkill(p: ParsedBridgeSlashCommand, raw: string): Promise<BridgeSlashResult> {
    const skills = this.host.skills
    if (!skills) return unavail(p.name, 'Skill invocation requires a configured skills host.')
    const input = raw.trim(), sep = input.indexOf(':'), name = (sep < 0 ? input : input.slice(0, sep)).trim()
    if (!name) return res(p.name, 'Usage: /skill <name>[:<args>]\nUse /skills to list available skills.', 'invalid')
    const skill = skills.registry.get(name)
    if (!skill) {
      const sug = skills.registry.search(name).slice(0, 5).map(m => m.metadata.name)
      return res(p.name, sug.length ? `Skill '${name}' not found. Did you mean: ${sug.join(', ')}` : `Skill '${name}' not found. Use /skills to list available skills.`, 'unknown')
    }
    if (this.platform !== undefined && !skillMatchesPlatform(skill, this.platform)) {
      return res(p.name, `Skill '${name}' is not compatible with this platform (${this.platform}).`, 'unavailable')
    }
    return res(p.name, (await skills.invoke({ name, args: sep < 0 ? '' : input.slice(sep + 1).trim(), skill })) || `Running skill '${name}'...`, 'handled')
  }

  private async commitConfig(command: string, mutator: (c: BridgeSlashConfig) => void, ok: string, revert?: () => Promise<void> | void): Promise<BridgeSlashResult> {
    const err = await this.updateConfig(mutator, revert)
    return err === undefined ? res(command, ok, 'handled') : res(command, err, 'unavailable')
  }

  private async updateConfig(mutator: (c: BridgeSlashConfig) => void, revert?: () => Promise<void> | void): Promise<string | undefined> {
    const previous = { ...this.config }
    mutator(this.config)
    if (!this.host.configChanged) return undefined
    try { await this.host.configChanged(Object.freeze({ ...this.config })); return undefined }
    catch (error) {
      for (const k of Object.keys(this.config)) delete this.config[k]
      Object.assign(this.config, previous)
      let msg = `Could not apply configuration: ${error instanceof Error ? error.message : String(error)}`
      if (revert) { try { await revert() } catch (e) { msg += ` Host state could not be restored: ${e instanceof Error ? e.message : String(e)}` } }
      return msg
    }
  }
}

function thinkingLevels(config: BridgeSlashConfig, host: BridgeSlashRouterHost | undefined): readonly string[] {
  const supplied = host?.reasoningLevels?.()
  if (supplied?.length) return supplied
  const model = cfgStr(config, 'model')
  let provider: ProviderName | undefined
  if (model) { try { provider = resolveProvider(model, config) } catch { provider = undefined } }
  return selectableEfforts(fallbackReasoningLevels(provider))
}

const isThinkingLevel = (levels: readonly string[], v: string): boolean =>
  levels.length ? levels.some(l => l.toLowerCase() === v.toLowerCase()) : /^[a-z][a-z0-9_-]{0,31}$/i.test(v.trim())

const helpText = (): string => ['Commands:', ...COMMAND_REGISTRY.filter(c => ROUTED_COMMANDS.has(c.name)).map(c =>
  `  /${c.name}${c.argsHint ? ` ${c.argsHint}` : ''}  ${c.description}`)].join('\n')

function applyProfile(config: BridgeSlashConfig, profile: BridgeProviderProfile): void {
  config.model = profile.model; config.provider = profile.provider; config.base_url = profile.base_url
  if (profile.api_key) config.api_key = profile.api_key; else delete config.api_key
  for (const param of SAMPLING_PARAMS) delete config[param]
  delete config.service_tier
  for (const [k, v] of Object.entries(profile.sampling)) if (v !== null && v !== undefined) config[k] = v
}

function configText(config: BridgeSlashConfig): string {
  const entries = Object.entries(config).filter(([n]) => !n.startsWith('_')).sort(([a], [b]) => a.localeCompare(b))
  return entries.length ? entries.map(([n, v]) => `  ${n}: ${SENSITIVE_CONFIG_NAME.test(n) ? (String(v ?? '') ? '********' : '(not set)') : String(v)}`).join('\n') : '(empty config)'
}

function parseSamplingValue(parameter: string, raw: string, levels: readonly string[]): unknown {
  if (parameter === 'reasoning_effort') { const lv = raw.trim().toLowerCase(); return isThinkingLevel(levels, lv) ? lv : undefined }
  if (parameter === 'thinking') return BOOLEAN_SAMPLING_VALUES.get(raw.trim().toLowerCase())
  const spec = NUMERIC_SAMPLING_SPECS[parameter]
  if (!spec || (spec.integer && !/^[+-]?\d+$/u.test(raw))) return undefined
  const value = Number(raw)
  if (!Number.isFinite(value) || (spec.integer && !Number.isSafeInteger(value))) return undefined
  if (spec.min !== undefined && (spec.exclusiveMin ? value <= spec.min : value < spec.min)) return undefined
  if (spec.max !== undefined && value > spec.max) return undefined
  return value
}

const cfgStr = (c: BridgeSlashConfig, k: string): string => (typeof c[k] === 'string' ? c[k] : '')
const res = (command: string, output: string, status: BridgeSlashStatus): BridgeSlashResult => Object.freeze({ command, output, status })
const unavail = (command: string, output: string): BridgeSlashResult => res(command, output, 'unavailable')
