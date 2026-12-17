// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { isIP } from 'node:net'
import { version } from '../../package.json' with { type: 'json' }
import { BridgeSlashRouter, type BridgeProviderProfile, type BridgeSlashRouterHost } from './slashRouter.js'
import { BridgeSession, type BridgeSessionSnapshot } from './session.js'
import { WireEventEmitter, serializeWireFrame, type BridgeWireFrame, type WireEventNameStyle } from './wireEvents.js'
import type { ProviderProfile, SaveProfileInput } from './profiles.js'
import { estimateContextTokens } from '../context/windowUsage.js'
import { calcCost, resolveProvider } from '../llms/providerRegistry.js'
import { CostTracker } from '../runtime/costTracker.js'
import { normalizeInteractionMode } from '../runtime/interactionModes.js'
import { createAgentState, type AgentState, type StreamEvent } from '../streaming/events.js'
import { thinkingBlocksField, type ChatMessage, type ContentPart, type MessageContent } from '../types/messages.js'
import type { JsonObject, ToolCall } from '../types/toolCalls.js'

type Awaitable<Value> = Value | Promise<Value>
export interface LegacyBridgeEvent { readonly data: Record<string, unknown>; readonly event: string }
export interface BridgeServerOutput { writeLegacy(event: LegacyBridgeEvent): void; writeWire(frame: BridgeWireFrame): void }
export interface BridgeLineWriter { write(line: string): void }
export interface BridgeServerRequest { readonly id?: number | string; readonly method: string; readonly params: Record<string, unknown> }
export interface BridgeDispatchResult { readonly accepted: boolean; readonly error?: string }
export interface BridgeProfileStore {
  active(): Awaitable<ProviderProfile | undefined>; delete(name: string): Awaitable<boolean>
  list(): Awaitable<readonly (ProviderProfile & { readonly active?: boolean })[]>; save(input: SaveProfileInput): Awaitable<ProviderProfile>
  setActive(name: string): Awaitable<boolean>; updateActiveModel?(model: string): Awaitable<ProviderProfile | undefined>
  updateSampling?(name: string, updates: Record<string, unknown>): Awaitable<ProviderProfile | undefined>
}
export interface BridgeModelDiscoveryPort { fetchModels(input: { readonly apiKey: string; readonly baseUrl: string; readonly provider: string }): Awaitable<readonly string[]> }
export interface BridgeRuntimeTool { readonly description: string; readonly name: string; readonly safe?: boolean }
export interface BridgeRuntimeAgent { readonly description: string; readonly name: string; readonly source?: string }
export interface BridgeRuntimeInfo { readonly agents?: readonly BridgeRuntimeAgent[]; readonly skills?: readonly string[]; readonly tools?: readonly BridgeRuntimeTool[] }
export interface BridgeRuntimeInitializeInput { readonly config: Readonly<Record<string, unknown>>; readonly session: BridgeSessionSnapshot }
export interface BridgeRuntimeTurnInput { readonly config: Readonly<Record<string, unknown>>; readonly session: BridgeSessionSnapshot; readonly state: AgentState; readonly text: string }
export interface BridgeRuntimePort {
  cancel?(): Awaitable<void>; cancelAll?(): Awaitable<number>; configure?(config: Readonly<Record<string, unknown>>): Awaitable<void>
  initialize?(input: BridgeRuntimeInitializeInput): Awaitable<BridgeRuntimeInfo>
  respondPermission?(input: { readonly requestId: string; readonly response: string }): Awaitable<boolean>
  respondQuestion?(input: { readonly answers: Readonly<Record<string, string>>; readonly requestId: string }): Awaitable<boolean>
  shutdown?(): Awaitable<void>; steer?(content: string): Awaitable<boolean>
  streamTurn(input: BridgeRuntimeTurnInput, signal: AbortSignal): AsyncIterable<StreamEvent>
}
export interface BridgeServerOptions {
  readonly contextLimit?: (model: string) => number; readonly idFactory?: () => string; readonly modelDiscovery?: BridgeModelDiscoveryPort
  readonly output: BridgeServerOutput; readonly profileStore: BridgeProfileStore; readonly runtime: BridgeRuntimePort
  readonly session: BridgeSession; readonly slashHost?: BridgeSlashRouterHost
  readonly wireEventNameStyle?: WireEventNameStyle; readonly wireMode?: boolean
}

type MethodHandler = (params: Record<string, unknown>) => Awaitable<BridgeDispatchResult>

export class BridgeServer {
  private activeAbortController: AbortController | undefined
  private activeTurn: Promise<void> | undefined
  private readonly contextLimit: (model: string) => number
  private config: Record<string, unknown> = {}
  private initialized = false
  private runtimeInfo: BridgeRuntimeInfo = {}
  private running = true
  private state: AgentState
  private readonly wire: WireEventEmitter
  private readonly serverCostTracker = new CostTracker()
  private readonly methods: Readonly<Record<string, MethodHandler>>

  constructor(private readonly options: BridgeServerOptions) {
    this.contextLimit = options.contextLimit ?? (() => 0)
    this.state = stateFromSnapshot(options.session.snapshot)
    this.wire = new WireEventEmitter({
      eventNameStyle: options.wireEventNameStyle ?? 'kimi',
      idFactory: options.idFactory ?? (() => crypto.randomUUID()),
      sink: { emit: frame => options.output.writeWire(frame) },
    })
    const init: MethodHandler = p => this.initialize(p), query: MethodHandler = p => this.startQuery(p)
    this.methods = {
      init, initialize: init, query, prompt: query,
      permission_response: p => this.respondInteraction(p, Boolean(this.options.runtime.respondPermission),
        requestId => this.options.runtime.respondPermission!({ requestId, response: txt(p.response) || (p.granted === true ? 'approve' : 'reject') }), 'Permission'),
      question_response: p => this.respondInteraction(p, Boolean(this.options.runtime.respondQuestion),
        requestId => this.options.runtime.respondQuestion!({ requestId, answers: stringAnswers(p.answers, txt(p.answer)) }), 'Question'),
      steer: p => this.steer(p),
      set_plan_mode: p => {
        const enabled = boolVal(p.enabled, boolVal(p.plan_mode, false))
        return this.applyMode(normalizeInteractionMode(p.mode ?? (enabled ? this.config.mode : 'code'), enabled))
      },
      set_mode: p => this.applyMode(normalizeInteractionMode(p.mode, false)),
      cancel: () => this.cancel(), cancel_all: () => this.cancelAll(), slash: p => this.slash(p),
      provider_list: () => this.providerList(), fetch_models: p => this.fetchModels(p),
      provider_save: p => this.providerSave(p), provider_select: p => this.providerSelect(p), provider_delete: p => this.providerDelete(p),
      replay: () => {
        if (this.options.wireMode) this.wire.emitNotification({
          id: this.nextId(), category: 'session', type: 'replay_unavailable', severity: 'warning',
          title: 'Replay unavailable', body: 'This Bun bridge does not persist provider-specific wire replay records.',
        })
        return { accepted: true }
      },
      shutdown: () => this.shutdown(),
    }
  }

  get configuration(): Readonly<Record<string, unknown>> { return Object.freeze({ ...this.config }) }
  get isInitialized(): boolean { return this.initialized }
  get isQueryRunning(): boolean { return this.activeTurn !== undefined }
  get session(): BridgeSessionSnapshot { return this.options.session.snapshot }
  reportTransportError(message: string): void { this.emitError(message) }

  async handleLine(line: string): Promise<BridgeDispatchResult> {
    try { return await this.dispatch(parseBridgeRequestLine(line)) } catch (error) { return this.reject(errMsg(error)) }
  }

  async dispatch(request: BridgeServerRequest): Promise<BridgeDispatchResult> {
    if (!this.running && request.method !== 'shutdown') return this.reject('Bridge is shut down.')
    const handler = Object.hasOwn(this.methods, request.method) ? this.methods[request.method] : undefined
    return handler ? handler(request.params) : this.reject(`Unknown method: ${request.method}`)
  }

  async waitForIdle(): Promise<void> {
    while (this.activeTurn !== undefined) { const active = this.activeTurn; await active; if (this.activeTurn === active) return }
  }

  private async initialize(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    if (this.activeTurn) return this.reject('A query is already running. Wait or send cancel.')
    const resumeId = txt(params.resume_session_id)
    let resumed = false
    if (resumeId) { resumed = (await this.options.session.resume(resumeId)).status === 'resumed'; this.state = stateFromSnapshot(this.options.session.snapshot) }
    const suppliedModel = txt(params.model), suppliedBaseUrl = txt(params.base_url), suppliedApiKey = txt(params.api_key)
    const profile = !suppliedModel && !suppliedBaseUrl ? await this.options.profileStore.active() : undefined
    const reqMode = txt(params.mode)
    const mode = reqMode || typeof params.plan_mode === 'boolean'
      ? normalizeInteractionMode(reqMode, boolVal(params.plan_mode, false))
      : this.options.session.snapshot.interactionMode

    const nextConfig: Record<string, unknown> = {
      permission_mode: txt(params.permission_mode) || 'accept-all', verbose: boolVal(params.verbose, false),
      thinking: boolVal(params.thinking, true), debug: boolVal(params.debug, false),
      mode, plan_mode: mode === 'plan', model: suppliedModel || profile?.model || '',
    }
    const baseUrl = suppliedBaseUrl || profile?.base_url || '', apiKey = suppliedApiKey || profile?.api_key || ''
    const provider = profile?.provider || txt(params.provider)
    if (baseUrl) nextConfig.base_url = baseUrl
    if (apiKey) nextConfig.api_key = apiKey
    if (provider) nextConfig.provider = provider
    Object.assign(nextConfig, profile?.sampling)
    await this.autoSelectSoleModel(nextConfig, suppliedBaseUrl, suppliedApiKey, suppliedModel)

    for (const k of Object.keys(this.config)) delete this.config[k]
    Object.assign(this.config, nextConfig)
    const projectDir = txt(params.project_dir)
    if (projectDir) this.options.session.update({ cwd: projectDir })
    this.options.session.update({ interactionMode: mode, model: txt(this.config.model), planMode: mode === 'plan' })
    this.state = stateFromSnapshot(this.options.session.snapshot)
    this.state.metadata = { ...this.options.session.snapshot.metadata }
    await this.options.runtime.configure?.(this.configuration)
    this.runtimeInfo = await this.options.runtime.initialize?.({ config: this.configuration, session: this.options.session.snapshot }) ?? {}
    this.initialized = true

    if (this.options.wireMode) {
      this.emitWireInitDone()
      if (resumed && this.state.messages.length) {
        for (const r of this.options.session.historyReplayRecords()) {
          this.wire.emitNotification({ id: this.nextId(), category: r.category, type: r.type, severity: r.severity, title: '', body: r.body })
        }
      }
    }
    const model = txt(this.config.model)
    this.emitLegacy('ready', {
      model, provider: resolveProvider(model, this.config), tools: this.runtimeInfo.tools?.length ?? 0,
      permission_mode: txt(this.config.permission_mode), has_profile: Boolean(model),
      skills: [...(this.runtimeInfo.skills ?? [])].sort(), agents: (this.runtimeInfo.agents ?? []).map(a => a.name),
    })
    return { accepted: true }
  }

  private startQuery(params: Record<string, unknown>): BridgeDispatchResult {
    if (!this.initialized) return this.reject("Not initialized. Send 'init' first.")
    if (this.activeTurn) return this.reject('A query is already running. Wait or send cancel.')
    const text = queryText(params.text ?? params.user_input)
    if (!text) return this.reject('Empty query.')
    const controller = new AbortController()
    const task = this.runQuery(text, params, controller)
      .catch(error => this.emitError(`${errName(error)}: ${errMsg(error)}`))
      .finally(() => { if (this.activeTurn === task) { this.activeTurn = undefined; this.activeAbortController = undefined } })
    this.activeAbortController = controller; this.activeTurn = task
    return { accepted: true }
  }

  private async runQuery(text: string, params: Record<string, unknown>, controller: AbortController): Promise<void> {
    const mode = normalizeInteractionMode(params.mode ?? this.config.mode, boolVal(params.plan_mode, boolVal(this.config.plan_mode, false)))
    this.config.mode = mode; this.config.plan_mode = mode === 'plan'
    await this.options.runtime.configure?.(this.configuration)
    if (this.options.wireMode) this.wire.emitTurnBegin(text)
    try {
      for await (const event of this.options.runtime.streamTurn({ config: this.configuration, session: this.options.session.snapshot, state: this.state, text }, controller.signal)) {
        this.emitStreamEvent(event)
      }
    } catch (error) {
      if (!controller.signal.aborted) this.emitError(`${errName(error)}: ${errMsg(error)}`)
    } finally {
      this.synchronizeSession()
      try { await this.options.session.save() } catch (error) { this.emitError(`Could not save session: ${errMsg(error)}`) }
      if (this.options.wireMode) { this.wire.emitTurnEnd(); this.emitWireStatus() }
      this.emitLegacy('query_done', {}); this.emitLegacy('state', this.statePayload())
    }
  }

  private emitStreamEvent(event: StreamEvent): void {
    const wire = Boolean(this.options.wireMode)
    switch (event.type) {
      case 'text': if (wire) this.wire.emitText(event.text); this.emitLegacy('text_chunk', { text: event.text }); return
      case 'thinking': if (wire) this.wire.emitThink(event.text); this.emitLegacy('thinking_chunk', { text: event.text }); return
      case 'provider_retry':
        if (wire) this.wire.emitNotification({
          id: 'provider-connection', category: 'provider_connection', type: event.final ? 'failed' : 'retrying',
          severity: event.final ? 'error' : 'warning', title: 'Provider connection',
          body: event.final ? `${event.error}\nUse /retry-connection to retry the last prompt.`
            : event.maxAttempts === 0 ? 'Retrying connection…' : `${event.error}\nRetrying provider connection in ${event.delay}ms (${event.attempt}/${event.maxAttempts}).`,
        })
        this.emitLegacy('provider_retry', { error: event.error, attempt: event.attempt, max_attempts: event.maxAttempts, delay: event.delay, final: event.final }); return
      case 'tool_start': {
        const id = wire ? this.wire.emitToolStart(event.call.id, event.call.function.name, event.call.function.arguments) : event.call.id
        this.emitLegacy('tool_start', { name: event.call.function.name, inputs: event.call.function.arguments, tool_call_id: id }); return
      }
      case 'permission_request':
        if (wire) this.wire.emitRequest(event.request.requestId, 'approval_request', {
          id: event.request.requestId, tool_call_id: event.request.toolCall.id || this.wire.activeToolCallId,
          action: event.request.toolCall.function.name, description: event.request.description,
        })
        this.emitLegacy('permission_request', { id: event.request.requestId, tool_name: event.request.toolCall.function.name, description: event.request.description, inputs: event.request.inputs }); return
      case 'tool_end':
        if (wire) this.wire.emitToolResult({ toolCallId: event.result.toolCallId, returnValue: event.result.result, permitted: event.result.permitted, durationMs: event.result.durationMs })
        this.emitLegacy('tool_end', { name: event.result.name, result: event.result.result, permitted: event.result.permitted, tool_call_id: event.result.toolCallId, duration_ms: event.result.durationMs }); return
      case 'turn_done':
        this.serverCostTracker.recordTurn(event.model, event.usage.inputTokens, event.usage.outputTokens, '', {
          ...(event.usage.cacheReadTokens === undefined ? {} : { cacheReadTokens: event.usage.cacheReadTokens }),
          ...(event.usage.cacheCreationTokens === undefined ? {} : { cacheCreationTokens: event.usage.cacheCreationTokens }),
          ...(event.usage.serviceTier === undefined ? {} : { serviceTier: event.usage.serviceTier }),
          sessionId: this.options.session.snapshot.sessionId,
        })
        this.emitLegacy('turn_done', { input_tokens: event.usage.inputTokens, output_tokens: event.usage.outputTokens, tool_calls_count: event.toolCallsCount, model: event.model }); return
      case 'usage_update': this.emitUsageStatus(event); return
      case 'skill_suggestion':
        this.emitLegacy('skill_suggested', { skill_name: event.skillName, version: event.version, source_path: event.sourcePath, tool_count: event.toolCount, unique_tools: [...event.uniqueTools] })
        if (wire) this.wire.emitNotification({ id: this.nextId(), category: 'skills', type: 'skill_suggested', severity: 'info', title: 'Skill suggested', body: event.skillName, payload: { version: event.version, source_path: event.sourcePath } })
    }
  }

  private async respondInteraction(
    params: Record<string, unknown>, hasPort: boolean, call: (requestId: string) => Awaitable<boolean>, label: string,
  ): Promise<BridgeDispatchResult> {
    if (!hasPort) return this.reject(`${label} responses require a configured runtime interaction port.`)
    const requestId = txt(params.request_id) || txt(params.id)
    if (!requestId) return this.reject('request_id is required')
    return await call(requestId) ? { accepted: true } : this.reject(`${label} response did not match an active request.`)
  }

  private async steer(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    const content = txt(params.user_input) || txt(params.content) || txt(params.text)
    if (!content) return this.reject('Steering text is required.')
    if (!this.options.runtime.steer) return this.reject('Steering requires a configured runtime port.')
    if (!await this.options.runtime.steer(content)) return this.reject('No active query accepted the steering input.')
    if (this.options.wireMode) this.wire.emitEvent('steer_input', { content })
    return { accepted: true }
  }

  private async applyMode(mode: string): Promise<BridgeDispatchResult> {
    this.config.mode = mode; this.config.plan_mode = mode === 'plan'
    await this.options.runtime.configure?.(this.configuration)
    this.synchronizeSession(); await this.options.session.save()
    if (this.options.wireMode) this.emitWireStatus()
    return { accepted: true }
  }

  private async cancel(): Promise<BridgeDispatchResult> {
    if (!this.activeTurn) return { accepted: false, error: 'No query is running.' }
    this.activeAbortController?.abort(new Error('Turn cancelled'))
    await this.options.runtime.cancel?.(); await this.options.runtime.cancelAll?.()
    return { accepted: true }
  }

  private async cancelAll(): Promise<BridgeDispatchResult> {
    this.activeAbortController?.abort(new Error('Turn cancelled'))
    await this.options.runtime.cancel?.()
    const cancelled = await this.options.runtime.cancelAll?.() ?? (this.activeTurn ? 1 : 0)
    if (cancelled) this.emitLegacy('slash_result', { output: `Cancelled ${cancelled} running sub-agent(s).` })
    return { accepted: true }
  }

  private async slash(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    if (this.activeTurn) return this.reject('A query is already running. Wait or send cancel.')
    const command = txt(params.command)
    if (!command.startsWith('/')) return this.reject(`Not a slash command: ${command}`)
    const r = await new BridgeSlashRouter({ config: this.config, cwd: this.options.session.snapshot.cwd, host: this.slashHost(), state: this.state }).dispatch(command)
    if (r.output) this.emitLegacy('slash_result', { output: r.output })
    this.synchronizeSession()
    if (this.options.wireMode && (r.command === 'thinking' || r.command === 'reasoning' || r.command === 'plan')) this.emitWireStatus()
    return r.status === 'handled' ? { accepted: true } : { accepted: false, error: r.output }
  }

  private async providerList(): Promise<BridgeDispatchResult> {
    this.emitLegacy('provider_list', { profiles: (await this.options.profileStore.list()).map(profilePayload) })
    return { accepted: true }
  }

  private async fetchModels(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    const baseUrl = txt(params.base_url)
    if (!baseUrl) return this.reject('base_url is required for fetch_models')
    const err = validateBridgeModelFetchUrl(baseUrl)
    if (err) return this.reject(`fetch_models blocked: ${err}`)
    if (!this.options.modelDiscovery) return this.reject('Model discovery is not configured for this bridge.')
    try {
      const models = await this.options.modelDiscovery.fetchModels({
        baseUrl, apiKey: txt(params.api_key), provider: txt(params.provider) || resolveProvider(txt(this.config.model), this.config),
      })
      this.emitLegacy('models_list', { models: [...models], base_url: baseUrl })
      return { accepted: true }
    } catch (error) { return this.reject(`Failed to fetch models: ${errMsg(error)}`) }
  }

  private async providerSave(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    const [name, baseUrl, apiKey, model, provider] = [txt(params.name), txt(params.base_url), txt(params.api_key), txt(params.model), txt(params.provider)]
    if (!name || !baseUrl || !model) return this.reject('name, base_url, and model are required')
    try {
      const profile = await this.options.profileStore.save({ name, baseUrl, apiKey, model, ...(provider ? { provider } : {}), setActive: true })
      await this.applyProfile(profile)
      this.emitLegacy('provider_saved', { profile: profilePayload(profile), message: `Profile '${name}' saved and activated. Model: ${model}` })
      return { accepted: true }
    } catch (error) { return this.reject(`Could not save provider profile: ${errMsg(error)}`) }
  }

  private async providerSelect(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    const name = txt(params.name)
    if (!name) return this.reject('Profile name is required')
    try {
      if (!await this.options.profileStore.setActive(name)) return this.reject(`Profile '${name}' not found`)
      const profile = await this.options.profileStore.active()
      if (!profile) return this.reject(`Profile '${name}' could not be loaded`)
      await this.applyProfile(profile)
      this.emitLegacy('provider_saved', { profile: profilePayload(profile), message: `Switched to profile '${name}'. Model: ${profile.model}` })
      return { accepted: true }
    } catch (error) { return this.reject(`Could not select provider profile: ${errMsg(error)}`) }
  }

  private async providerDelete(params: Record<string, unknown>): Promise<BridgeDispatchResult> {
    const name = txt(params.name)
    if (!name) return this.reject('Profile name is required')
    if (!await this.options.profileStore.delete(name)) return this.reject(`Profile '${name}' not found`)
    this.emitLegacy('slash_result', { output: `Profile '${name}' deleted.` })
    return { accepted: true }
  }

  private async shutdown(): Promise<BridgeDispatchResult> {
    this.running = false; await this.options.runtime.cancel?.(); await this.options.runtime.shutdown?.()
    return { accepted: true }
  }

  private async applyProfile(profile: ProviderProfile): Promise<void> {
    this.config.model = profile.model; this.config.base_url = profile.base_url
    if (profile.provider) this.config.provider = profile.provider; else delete this.config.provider
    if (profile.api_key) this.config.api_key = profile.api_key; else delete this.config.api_key
    Object.assign(this.config, profile.sampling)
    await this.commitModelChange(profile.model)
  }

  private async commitModelChange(model: string): Promise<void> {
    await this.options.runtime.configure?.(this.configuration)
    this.options.session.update({ model })
    this.emitLegacy('model_changed', { model, provider: resolveProvider(model, this.config) })
    if (this.options.wireMode && this.initialized) { this.emitWireInitDone(); this.emitWireStatus() }
  }

  private slashHost(): BridgeSlashRouterHost {
    const s = this.options.slashHost ?? {}
    return {
      ...s,
      configChanged: async c => { await this.options.runtime.configure?.(c); await s.configChanged?.(c) },
      costTracker: s.costTracker ?? this.serverCostTracker,
      models: s.models ?? {
        list: async i => {
          const d = this.options.modelDiscovery
          if (!d || !i.baseUrl || validateBridgeModelFetchUrl(i.baseUrl) !== undefined) return []
          return d.fetchModels({ baseUrl: i.baseUrl, apiKey: i.apiKey, provider: resolveProvider(i.currentModel, this.config) })
        },
        switchModel: async model => {
          const v = model.trim()
          if (!v) throw new TypeError('model must not be empty')
          this.config.model = v; await this.options.profileStore.updateActiveModel?.(v); await this.commitModelChange(v)
        },
      },
      providers: s.providers ?? {
        active: () => this.options.profileStore.active(),
        list: () => this.options.profileStore.list(),
        saveSampling: async (n, sampling) => this.options.profileStore.updateSampling?.(n, { ...sampling }),
        select: async n => {
          if (!await this.options.profileStore.setActive(n)) return undefined
          const p = await this.options.profileStore.active()
          if (p) await this.applyProfile(p)
          return p
        },
      },
      tools: s.tools ?? (() => [...(this.runtimeInfo.tools ?? [])]),
      agents: s.agents ?? (() => [...(this.runtimeInfo.agents ?? [])]),
    }
  }

  private synchronizeSession(): void {
    const s = this.state
    this.options.session.update({
      interactionMode: txt(this.config.mode) || 'code', messages: s.messages.map(rawMessage), metadata: { ...s.metadata },
      model: txt(this.config.model), planMode: boolVal(this.config.plan_mode, false),
      thinkingContent: [...s.thinkingContent], toolExecutions: s.toolExecutions.map(r => ({ ...r })),
      totalInputTokens: s.totalInputTokens, totalOutputTokens: s.totalOutputTokens, turnCount: s.turnCount,
    })
  }

  private emitWireInitDone(): void {
    const snap = this.options.session.snapshot, model = txt(this.config.model)
    this.wire.emitInitDone({
      model, session_id: snap.sessionId, cwd: snap.cwd, git_branch: '', head_hash: '',
      context_limit: this.contextLimit(model), agent_name: snap.agentId,
      skills: [...(this.runtimeInfo.skills ?? [])].sort(), skill_descriptions: {}, mode: txt(this.config.mode) || 'code', version,
    })
  }

  private emitWireStatus(): void {
    this.wire.emitStatus({
      context_tokens: this.contextTokens(), max_context: this.contextLimit(txt(this.config.model)), mcp_status: {},
      plan_mode: boolVal(this.config.plan_mode, false), mode: txt(this.config.mode) || 'code', reasoning_effort: txt(this.config.reasoning_effort) || 'off',
    })
  }

  private emitUsageStatus(event: Extract<StreamEvent, { type: 'usage_update' }>): void {
    const s = this.state
    const payload = {
      model: event.model, usage: event.cumulative,
      total_input_tokens: s.totalInputTokens, total_output_tokens: s.totalOutputTokens,
      input_tokens: s.totalInputTokens, output_tokens: s.totalOutputTokens, total_tokens: s.totalInputTokens + s.totalOutputTokens,
      context_tokens: event.usage.inputTokens + (event.usage.cacheReadTokens ?? 0) + event.usage.outputTokens,
      max_context: this.contextLimit(event.model),
      ...(s.totalCacheReadTokens ? { cache_read_tokens: s.totalCacheReadTokens } : {}),
      ...(s.totalCacheCreationTokens ? { cache_creation_tokens: s.totalCacheCreationTokens } : {}),
    }
    if (this.options.wireMode) this.wire.emitStatus(payload); else this.emitLegacy('usage_state', payload)
  }

  private statePayload(): Record<string, unknown> {
    const model = txt(this.config.model), limit = this.contextLimit(model), used = this.contextTokens(), s = this.state
    return {
      turn_count: s.turnCount, total_input_tokens: s.totalInputTokens, total_output_tokens: s.totalOutputTokens,
      message_count: s.messages.length, tool_execution_count: s.toolExecutions.length, context_limit: limit,
      ...(limit > 0 ? { remaining_context: Math.max(0, limit - used) } : {}), used_context: used,
      cost_usd: calcCost(model, s.totalInputTokens, s.totalOutputTokens) ?? 0, reasoning_effort: txt(this.config.reasoning_effort) || 'off',
    }
  }

  private contextTokens(): number { return estimateContextTokens(this.state.messages.map(rawMessage), { model: txt(this.config.model) }) }

  private async autoSelectSoleModel(config: Record<string, unknown>, baseUrl: string, apiKey: string, suppliedModel: string): Promise<void> {
    if (!baseUrl || suppliedModel || !this.options.modelDiscovery || validateBridgeModelFetchUrl(baseUrl) !== undefined) return
    try {
      const models = await this.options.modelDiscovery.fetchModels({ baseUrl, apiKey, provider: txt(config.provider) || 'custom' })
      const sole = models.length === 1 ? models[0]?.trim() : undefined
      if (!sole) return
      config.model = sole; await this.options.profileStore.updateActiveModel?.(sole)
    } catch { /* best-effort startup convenience */ }
  }

  private emitLegacy(event: string, data: Record<string, unknown>): void {
    if (this.options.wireMode) {
      if (event === 'slash_result') this.wire.emitNotification({ id: this.nextId(), category: 'slash', type: 'slash_result', severity: 'info', title: '', body: txt(data.output) })
      return
    }
    this.options.output.writeLegacy({ event, data })
  }

  private emitError(message: string): void {
    if (this.options.wireMode) { this.wire.emitNotification({ id: this.nextId(), category: 'bridge', type: 'error', severity: 'error', title: 'Bridge error', body: message }); return }
    this.options.output.writeLegacy({ event: 'error', data: { message } })
  }

  private reject(message: string): BridgeDispatchResult { this.emitError(message); return { accepted: false, error: message } }
  private nextId(): string {
    const value = (this.options.idFactory ?? (() => crypto.randomUUID()))().trim()
    if (!value) throw new TypeError('idFactory must return a non-empty string')
    return value
  }
}

export class NdjsonBridgeOutput implements BridgeServerOutput {
  constructor(private readonly writer: BridgeLineWriter) {}
  writeLegacy(e: LegacyBridgeEvent): void { this.writer.write(`${JSON.stringify({ event: e.event, data: e.data })}\n`) }
  writeWire(f: BridgeWireFrame): void { this.writer.write(`${serializeWireFrame(f)}\n`) }
}

export const MAX_BRIDGE_FRAME_BYTES = 16 * 1024 * 1024

export class BridgeFrameByteLimitError extends Error {
  constructor(readonly limitBytes: number = MAX_BRIDGE_FRAME_BYTES) {
    super(`Bridge NDJSON frame exceeds the ${limitBytes}-byte per-line cap.`)
    this.name = 'BridgeFrameByteLimitError'
  }
}

export async function serveBridgeNdjson(input: AsyncIterable<string | Uint8Array>, server: BridgeServer): Promise<void> {
  const decoder = new TextDecoder()
  let buffer = '', pendingLineBytes = 0, scannedChars = 0
  const failCap = (): never => { const e = new BridgeFrameByteLimitError(); server.reportTransportError(e.message); throw e }
  for await (const chunk of input) {
    const text = typeof chunk === 'string' ? chunk : decoder.decode(chunk, { stream: true })
    buffer += text; pendingLineBytes += Buffer.byteLength(text, 'utf8')
    let nl = buffer.indexOf('\n', Math.max(0, scannedChars - 1))
    while (nl >= 0) {
      const end = nl > 0 && buffer[nl - 1] === '\r' ? nl - 1 : nl, line = buffer.slice(0, end)
      buffer = buffer.slice(nl + 1)
      pendingLineBytes -= Buffer.byteLength(line, 'utf8') + (end === nl ? 1 : 2)
      if (line.trim()) await server.handleLine(line)
      nl = buffer.indexOf('\n')
    }
    scannedChars = buffer.length
    if (pendingLineBytes > MAX_BRIDGE_FRAME_BYTES) failCap()
  }
  const flushed = decoder.decode()
  if (flushed) { buffer += flushed; pendingLineBytes += Buffer.byteLength(flushed, 'utf8') }
  if (pendingLineBytes > MAX_BRIDGE_FRAME_BYTES) failCap()
  if (buffer.trim()) await server.handleLine(buffer)
}

export function parseBridgeRequestLine(line: string): BridgeServerRequest {
  let p: unknown
  try { p = JSON.parse(line) as unknown } catch { throw new TypeError('Invalid JSON') }
  if (!isRecord(p) || typeof p.method !== 'string' || !p.method.trim()) throw new TypeError('Invalid bridge request')
  if (p.jsonrpc !== undefined && p.jsonrpc !== '2.0') throw new TypeError('Invalid JSON-RPC version')
  if (p.id !== undefined && typeof p.id !== 'string' && typeof p.id !== 'number') throw new TypeError('JSON-RPC request id must be a string or number')
  return { method: p.method, params: isRecord(p.params) ? { ...p.params } : {}, ...(typeof p.id === 'string' || typeof p.id === 'number' ? { id: p.id } : {}) }
}

export function validateBridgeModelFetchUrl(baseUrl: string): string | undefined {
  let parsed: URL
  try { parsed = new URL(baseUrl) } catch { return 'Invalid URL format' }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return 'URL scheme must be http or https'
  const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/gu, '')
  if (!host) return 'URL must have a host'
  if (host === 'localhost' || host === '0.0.0.0') return 'Private/localhost addresses are not allowed'
  const v = isIP(host)
  if ((v === 4 && isPrivateIpv4(host)) || (v === 6 && isPrivateIpv6(host))) return 'Private IP addresses are not allowed'
  return undefined
}

function isPrivateIpv4(addr: string): boolean {
  const [a = -1, b = -1] = addr.split('.').map(Number)
  return a === 0 || a === 10 || a === 127 || a >= 224 || (a === 100 && b >= 64 && b <= 127)
    || (a === 169 && b === 254) || (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168)
}
const isPrivateIpv4Bytes = (hi = 0, lo = 0): boolean => isPrivateIpv4(`${hi >> 8}.${hi & 0xff}.${lo >> 8}.${lo & 0xff}`)

function isPrivateIpv6(addr: string): boolean {
  const g = ipv6Groups(addr)
  if (!g) return true
  const [g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0, g5 = 0, g6 = 0, g7 = 0] = g
  if ((g0 | g1 | g2 | g3 | g4 | g5 | g6 | g7) === 0 || (g7 === 1 && (g0 | g1 | g2 | g3 | g4 | g5 | g6) === 0)) return true
  if ((g0 & 0xfe00) === 0xfc00 || (g0 & 0xffc0) === 0xfe80 || (g0 & 0xff00) === 0xff00 || (g0 === 0x2001 && g1 === 0)) return true
  if ((g0 | g1 | g2 | g3 | g4) === 0 && (g5 === 0 || g5 === 0xffff)) return isPrivateIpv4Bytes(g6, g7)
  if (g0 === 0x0064 && g1 === 0xff9b && (g2 | g3 | g4) === 0) return isPrivateIpv4Bytes(g6, g7)
  if (g0 === 0x0064 && g1 === 0xff9b && g2 === 0x0001) return true
  return g0 === 0x2002 ? isPrivateIpv4Bytes(g1, g2) : false
}

function ipv6Groups(address: string): readonly number[] | undefined {
  const halves = address.split('::')
  if (halves.length > 2) return undefined
  const parseHalf = (section: string | undefined): number[] | undefined => {
    const out: number[] = []
    if (!section) return out
    const segs = section.split(':')
    for (const [i, seg] of segs.entries()) {
      if (seg.includes('.')) {
        if (i !== segs.length - 1) return undefined
        const m = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/u.exec(seg)
        const oct = m ? m.slice(1).map(Number) : undefined
        if (!oct || oct.some(o => o > 255)) return undefined
        out.push(((oct[0] ?? 0) << 8) | (oct[1] ?? 0), ((oct[2] ?? 0) << 8) | (oct[3] ?? 0))
      } else if (/^[0-9a-f]{1,4}$/u.test(seg)) out.push(Number.parseInt(seg, 16))
      else return undefined
    }
    return out
  }
  const head = parseHalf(halves[0]), tail = parseHalf(halves[1])
  if (!head || !tail || head.length + tail.length > 8) return undefined
  const count = head.length + tail.length
  return halves.length === 2 ? (count === 8 ? undefined : [...head, ...new Array<number>(8 - count).fill(0), ...tail]) : (count === 8 ? [...head, ...tail] : undefined)
}

function stateFromSnapshot(s: BridgeSessionSnapshot): AgentState {
  const st = createAgentState(s.messages.flatMap(chatMessageFromRaw))
  st.metadata = { ...s.metadata }; st.thinkingContent = s.thinkingContent.filter((e): e is string => typeof e === 'string')
  st.toolExecutions = s.toolExecutions.flatMap(toolExecutionFromRaw)
  st.totalInputTokens = s.totalInputTokens; st.totalOutputTokens = s.totalOutputTokens; st.turnCount = s.turnCount
  return st
}

function chatMessageFromRaw(m: Readonly<Record<string, unknown>>): ChatMessage[] {
  const role = txt(m.role), content = messageContent(m.content)
  if (content === undefined) return []
  if (role === 'system' || role === 'user') return [{ role, content }]
  if (role === 'assistant') {
    const toolCalls = Array.isArray(m.tool_calls) ? m.tool_calls.flatMap(toolCallFromRaw) : []
    return [{ role, content, ...(typeof m.thinking === 'string' ? { thinking: m.thinking } : {}), ...(typeof m.thinking_signature === 'string' ? { thinking_signature: m.thinking_signature } : {}), ...thinkingBlocksField(m.thinking_blocks), ...(toolCalls.length ? { tool_calls: toolCalls } : {}) }]
  }
  const toolCallId = txt(m.tool_call_id)
  return role === 'tool' && typeof content === 'string' && toolCallId
    ? [{ role, content, tool_call_id: toolCallId, ...(typeof m.name === 'string' ? { name: m.name } : {}), ...(m.is_error === true ? { is_error: true } : {}) }] : []
}

function messageContent(v: unknown): MessageContent | undefined {
  if (typeof v === 'string') return v
  if (isRecord(v) && typeof v.text === 'string') return v.text
  if (!Array.isArray(v)) return undefined
  const parts: ContentPart[] = []
  for (const p of v) {
    if (!isRecord(p) || typeof p.type !== 'string') return []
    if (p.type === 'text' && typeof p.text === 'string') parts.push({ type: 'text', text: p.text })
    else if (p.type === 'image_url' && isRecord(p.image_url) && typeof p.image_url.url === 'string') {
      const d = p.image_url.detail
      parts.push({ type: 'image_url', image_url: { url: p.image_url.url, ...(d === 'auto' || d === 'high' || d === 'low' ? { detail: d } : {}) } })
    }
  }
  return parts
}

function toolCallFromRaw(v: unknown): ToolCall[] {
  if (!isRecord(v) || !txt(v.id)) return []
  const fn = isRecord(v.function) ? v.function : undefined, name = txt(fn?.name) || txt(v.name), rawArgs = fn?.arguments ?? v.input
  let args: JsonObject | undefined = isRecord(rawArgs) ? (rawArgs as JsonObject) : undefined
  if (!args && typeof rawArgs === 'string' && rawArgs.trim()) { try { const p: unknown = JSON.parse(rawArgs); if (isRecord(p)) args = p as JsonObject } catch { /* ignore */ } }
  return name && args ? [{ id: txt(v.id), type: 'function', function: { name, arguments: args } }] : []
}

function toolExecutionFromRaw(v: unknown): AgentState['toolExecutions'] {
  if (!isRecord(v)) return []
  const rawDur = v.durationMs ?? v.duration_ms, durationMs = typeof rawDur === 'number' && Number.isFinite(rawDur) ? rawDur : undefined
  const name = txt(v.name ?? v.tool_name), result = v.result ?? v.return_value, toolCallId = txt(v.toolCallId ?? v.tool_call_id), inputs = v.inputs ?? v.arguments
  if (durationMs === undefined || !name || typeof result !== 'string' || !toolCallId || !isRecord(inputs)) return []
  return [{ durationMs, inputs: inputs as JsonObject, name, permitted: typeof v.permitted === 'boolean' ? v.permitted : true, result, toolCallId }]
}

function rawMessage(m: ChatMessage): Record<string, unknown> {
  if (m.role === 'assistant') return { role: m.role, content: m.content, ...(m.thinking ? { thinking: m.thinking } : {}), ...(m.thinking_signature ? { thinking_signature: m.thinking_signature } : {}), ...(m.thinking_blocks?.length ? { thinking_blocks: [...m.thinking_blocks] } : {}), ...(m.tool_calls?.length ? { tool_calls: [...m.tool_calls] } : {}) }
  if (m.role === 'tool') return { role: m.role, content: m.content, tool_call_id: m.tool_call_id, ...(m.name ? { name: m.name } : {}), ...(m.is_error ? { is_error: true } : {}) }
  return { role: m.role, content: m.content }
}

const profilePayload = (p: ProviderProfile & { readonly active?: boolean }): BridgeProviderProfile => ({
  name: p.name, api_key: p.api_key ? '********' : '', base_url: p.base_url, model: p.model, provider: p.provider,
  sampling: { ...p.sampling }, ...(p.active === undefined ? {} : { active: p.active }),
})
const queryText = (v: unknown): string => typeof v === 'string' ? v.trim() : Array.isArray(v) ? v.map(p => (isRecord(p) ? String(p.text ?? '') : String(p))).join('\n').trim() : ''
const stringAnswers = (v: unknown, direct: string): Record<string, string> => isRecord(v)
  ? Object.fromEntries(Object.entries(v).filter((e): e is [string, string] => typeof e[1] === 'string')) : direct ? { answer: direct } : {}
const txt = (v: unknown): string => (typeof v === 'string' ? v.trim() : '')
const boolVal = (v: unknown, fb: boolean): boolean => (typeof v === 'boolean' ? v : fb)
const isRecord = (v: unknown): v is Record<string, unknown> => typeof v === 'object' && v !== null && !Array.isArray(v)
const errMsg = (e: unknown): string => (e instanceof Error ? e.message : String(e))
const errName = (e: unknown): string => (e instanceof Error ? e.name : 'Error')
