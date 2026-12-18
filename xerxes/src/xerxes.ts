// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import type { AgentDefinition } from './agents/definitions.js'
import { AgentOrchestrator, registerDefaultSwitchTriggers, type AgentCapability, type AgentSwitchTrigger } from './agents/orchestrator.js'
import { toolListAdmits } from './agents/toolPatterns.js'
import type { AuditEmitter } from './audit/emitter.js'
import { ConfigurationError } from './core/errors.js'
import { errorMessage } from './core/parse.js'
import { createEscalationFactory } from './daemon/turnEscalation.js'
import { ToolRegistry } from './executors/toolRegistry.js'
import type { HookRunner } from './extensions/hooks.js'
import { createLlmClient, requireConfiguredModel, type LlmClient } from './llms/client.js'
import { ShortTermMemory, type Memory } from './memory/index.js'
import type { AdvisorRequest, CascadingTurnOptions, ResultChecksMode } from './runtime/cascade.js'
import { defaultEscalationMode } from './runtime/escalationPolicy.js'
import { automaticPromptProfile, buildLeanSystemPrompt, leanLoadedToolNames, leanToolSurface, localDay, type LeanPromptSetting } from './runtime/leanPrompt.js'
import { QueryEngine, type QueryEngineConfig, type TurnResult } from './runtime/queryEngine.js'
import type { RunSafety } from './runtime/runSafety.js'
import { SandboxedToolExecutor, SandboxRouter } from './security/sandbox.js'
import type { StreamEvent } from './streaming/events.js'
import { DEFAULT_PERMISSION_MODE, type PermissionBroker, type PermissionMode, type ToolPolicy } from './streaming/permissions.js'
import { ADVISOR_TOOL_NAME } from './tools/advisorTool.js'
import { registerToolSearchTool } from './tools/claudeTools/workflow.js'
import { registerCoreTools, type CoreToolsOptions } from './tools/index.js'
import type { ToolDefinition } from './types/toolCalls.js'

export interface XerxesAgentOptions {
  readonly capabilities?: readonly AgentCapability[]
  readonly fallbackAgentId?: string
  readonly switchTriggers?: readonly AgentSwitchTrigger[]
}

export interface XerxesQueryOptions {
  readonly agentId?: string
  readonly freshSession?: boolean
  readonly config?: Partial<QueryEngineConfig>
  readonly model?: string
  readonly permissionMode?: PermissionMode
  readonly sessionId?: string
  readonly systemPrompt?: string
}

export interface XerxesCascadeOptions {
  readonly checks?: ResultChecksMode
  readonly escalation?: Record<string, unknown>
  readonly consultAdvisor?: (request: AdvisorRequest, signal: AbortSignal) => Promise<string>
}

export interface XerxesOptions {
  readonly agents?: Iterable<AgentDefinition>
  readonly auditEmitter?: AuditEmitter
  readonly coreTools?: CoreToolsOptions | false
  readonly enableMemory?: boolean
  readonly hookRunner?: HookRunner
  readonly llm?: LlmClient
  readonly maxNetworkRetries?: number
  readonly memory?: Memory
  readonly memoryMinChars?: number
  readonly model?: string
  readonly permissionBroker?: PermissionBroker
  readonly permissionMode?: PermissionMode
  readonly policy?: ToolPolicy
  readonly sandboxRouter?: SandboxRouter
  readonly systemPrompt?: string
  readonly toolRegistry?: ToolRegistry
  readonly workspaceRoot?: string
  readonly promptProfile?: LeanPromptSetting
  readonly cascade?: false | XerxesCascadeOptions
  readonly runSafety?: RunSafety
}

interface RegisteredAgent { readonly definition: AgentDefinition; readonly options: XerxesAgentOptions }

const DEFAULT_MEMORY_MIN_CHARS = 32
const engineKey = (agentId: string, sessionId: string | undefined) => `${agentId}:${sessionId ?? 'default'}`
const firstModel = (...values: readonly (string | undefined)[]) => values.map(v => v?.trim() ?? '').find(Boolean)

function toolsForAgent(available: readonly ToolDefinition[], agent: AgentDefinition): ToolDefinition[] {
  const declared = new Set(agent.tools), allowed = agent.allowedTools === null ? undefined : new Set(agent.allowedTools), excluded = new Set(agent.excludeTools)
  return available.filter(t => !excluded.has(t.function.name) && (!allowed || toolListAdmits(allowed, t.function.name)) && (!declared.size || toolListAdmits(declared, t.function.name)))
}

export class Xerxes {
  readonly agentOrchestrator = new AgentOrchestrator()
  readonly auditEmitter: AuditEmitter | undefined
  readonly llm: LlmClient
  readonly memory: Memory | undefined
  readonly sandboxRouter: SandboxRouter | undefined
  readonly toolRegistry: ToolRegistry

  private readonly agents = new Map<string, RegisteredAgent>()
  private readonly defaultModel: string
  private readonly defaultPermissionMode: PermissionMode
  private readonly defaultSystemPrompt: string
  private readonly engines = new Map<string, QueryEngine>()
  private readonly hookRunner: HookRunner | undefined
  private readonly maxNetworkRetries: number | undefined
  private readonly memoryMinChars: number
  private readonly permissionBroker: PermissionBroker | undefined
  private readonly policy: ToolPolicy | undefined
  private readonly workspaceRoot: string | undefined
  private readonly runSafety: RunSafety | undefined
  private readonly promptProfile: LeanPromptSetting | undefined
  private readonly cascadeOptions: false | XerxesCascadeOptions | undefined

  constructor(options: XerxesOptions = {}) {
    const suppliedAgents = options.agents ? [...options.agents] : []
    this.defaultModel = options.model?.trim() ?? ''
    this.llm = options.llm ?? createLlmClient(requireConfiguredModel(firstModel(this.defaultModel, ...suppliedAgents.map(a => a.model))))
    this.toolRegistry = options.toolRegistry ?? new ToolRegistry()
    this.memory = options.memory ?? (options.enableMemory ? new ShortTermMemory({ capacity: 100 }) : undefined)
    this.memoryMinChars = options.memoryMinChars ?? DEFAULT_MEMORY_MIN_CHARS
    this.defaultPermissionMode = options.permissionMode ?? DEFAULT_PERMISSION_MODE
    this.defaultSystemPrompt = options.systemPrompt ?? ''
    this.permissionBroker = options.permissionBroker
    this.policy = options.policy
    this.sandboxRouter = options.sandboxRouter
    this.auditEmitter = options.auditEmitter
    this.hookRunner = options.hookRunner
    this.maxNetworkRetries = options.maxNetworkRetries
    this.workspaceRoot = options.workspaceRoot ?? (options.coreTools ? options.coreTools.workspaceRoot : undefined)
    this.runSafety = options.runSafety
    this.promptProfile = options.promptProfile
    this.cascadeOptions = options.cascade

    if (options.coreTools !== false) {
      const coreOpts = options.coreTools ?? {}, wsRoot = options.workspaceRoot ?? coreOpts.workspaceRoot
      registerCoreTools(this.toolRegistry, {
        ...coreOpts,
        ...(this.memory && coreOpts.memoryTools === undefined ? { memoryTools: { context: { memory: this.memory } } } : {}),
        ...(wsRoot ? { workspaceRoot: wsRoot } : {}),
        ...(coreOpts.generateImageTool === undefined && wsRoot ? { generateImageTool: { resolveApiKey: () => process.env.OPENROUTER_API_KEY?.trim() ?? '', workspaceRoot: wsRoot } } : {}),
      })
    }

    registerDefaultSwitchTriggers(this.agentOrchestrator)
    if (suppliedAgents.length) for (const agent of suppliedAgents) this.registerAgent(agent)
    else this.registerAgent({ name: 'default', description: 'Default Bun-native Xerxes agent', systemPrompt: this.defaultSystemPrompt, model: this.defaultModel, tools: [], allowedTools: null, excludeTools: [], source: 'runtime', maxDepth: 5, isolation: 'shared' })
  }

  get agentDefinitions(): ReadonlyMap<string, AgentDefinition> { return new Map([...this.agents.entries()].map(([id, a]) => [id, a.definition])) }
  get currentAgentId(): string {
    const id = this.agentOrchestrator.currentAgentId
    if (!id) throw new ConfigurationError('agent', 'no agent is registered')
    return id
  }

  registerAgent(definition: AgentDefinition, options: XerxesAgentOptions = {}): string {
    const id = definition.name
    if (!id) throw new ConfigurationError('agent.name', 'must not be empty')
    if (this.agents.has(id)) throw new ConfigurationError('agent.name', `is already registered: ${id}`)
    this.agentOrchestrator.registerAgent({
      id, name: definition.name,
      ...(options.capabilities ? { capabilities: options.capabilities } : {}),
      ...(options.fallbackAgentId ? { fallbackAgentId: options.fallbackAgentId } : {}),
      ...(options.switchTriggers ? { switchTriggers: options.switchTriggers } : {}),
    })
    this.agents.set(id, { definition, options })
    return id
  }

  selectAgent(agentId: string, reason = 'explicit selection'): void {
    this.requireAgent(agentId)
    this.agentOrchestrator.switchAgent(agentId, reason)
  }

  evaluateAgentSwitch(context: Record<string, unknown>): string | undefined {
    const target = this.agentOrchestrator.shouldSwitchAgent(context)
    if (!target) return undefined
    this.selectAgent(target, 'triggered switch')
    return target
  }

  createQueryEngine(options: XerxesQueryOptions = {}): QueryEngine {
    const agentId = options.agentId ?? this.currentAgentId, agent = this.requireAgent(agentId).definition
    const model = requireConfiguredModel(firstModel(options.model, agent.model, options.config?.model, this.defaultModel))
    const lean = (this.promptProfile ?? automaticPromptProfile({ model })) === 'lean'
    // Lean engines load tools on demand, so they need ToolSearchTool even though the SDK registers no workflow tools.
    if (lean && this.toolRegistry.get('ToolSearchTool', agentId) === undefined) registerToolSearchTool(this.toolRegistry)
    const allowedTools = toolsForAgent(this.toolRegistry.definitions(agentId), agent)
    const leanSurface = lean ? leanToolSurface(allowedTools) : undefined
    const tools = leanSurface ? leanSurface.tools : allowedTools
    const rolePrompt = options.systemPrompt ?? (agent.systemPrompt || this.defaultSystemPrompt)
    const systemPrompt = lean
      ? [buildLeanSystemPrompt({ cwd: this.workspaceRoot ?? process.cwd(), model, date: localDay(new Date()), toolNames: tools.map(t => t.function.name), loadableToolNames: leanSurface?.loadableNames ?? [], commandSandbox: this.defaultPermissionMode === 'auto' && this.runSafety?.commandSandbox() !== undefined }), rolePrompt].filter(Boolean).join('\n\n')
      : rolePrompt
    const cascade = this.cascadeFor(model, agentId)
    const baseExecutor = this.sandboxRouter ? new SandboxedToolExecutor(this.toolRegistry, this.sandboxRouter) : this.toolRegistry
    let engine: QueryEngine | undefined
    let roundNames: readonly string[] = tools.map(t => t.function.name)
    const permittedNow = () => toolsForAgent(this.toolRegistry.definitions(agentId), agent)
    const leanDependencies = leanSurface ? {
      // Rebuilt each round so a tool ToolSearchTool loaded is sent with its full schema and stays for the session.
      refreshTools: () => {
        const messages = engine?.state.messages ?? []
        const turn = messages.findLast(m => m.role === 'user' && !m.origin && !m.xerxes_compaction_summary)
        return leanToolSurface(permittedNow(), leanLoadedToolNames(messages), { userRequest: typeof turn?.content === 'string' ? turn.content : '' }).tools
      },
      onRoundTools: (visible: readonly ToolDefinition[] | undefined) => { roundNames = (visible ?? []).map(t => t.function.name) },
      toolSearchScope: () => ({ callable: new Set(permittedNow().map(t => t.function.name)), mode: 'code', loadable: leanToolSurface(permittedNow()).loadableNames }),
    } : {}
    engine = new QueryEngine({
      llm: this.llm,
      toolExecutor: leanSurface ? {
        execute: (call, context, signal) => baseExecutor.execute(call, call.function.name === 'ToolSearchTool' ? { ...context, visibleToolNames: roundNames, loadHidden: true } : context, signal),
      } : baseExecutor,
      ...leanDependencies,
      ...(this.permissionBroker ? { permissionBroker: this.permissionBroker } : {}),
      ...(this.policy ? { policy: this.policy } : {}),
      ...(this.hookRunner ? { hookRunner: this.hookRunner } : {}),
      ...(this.maxNetworkRetries === undefined ? {} : { maxNetworkRetries: this.maxNetworkRetries }),
      ...(this.runSafety ? { runSafety: this.runSafety } : {}),
    }, {
      config: { ...options.config, agentId, model, permissionMode: options.permissionMode ?? options.config?.permissionMode ?? this.defaultPermissionMode, ...(systemPrompt ? { systemPrompt } : {}) },
      ...(options.sessionId ? { sessionId: options.sessionId } : {}), tools, ...(cascade ? { cascade } : {}),
    })
    return engine
  }

  private cascadeFor(model: string, agentId: string): Omit<CascadingTurnOptions, 'onStep'> | undefined {
    if (this.cascadeOptions === false || this.workspaceRoot === undefined) return undefined
    const settings = this.cascadeOptions ?? {}, runtime: Record<string, unknown> = settings.escalation === undefined ? {} : { escalation: settings.escalation }
    const consultAdvisor = settings.consultAdvisor ?? (this.toolRegistry.get(ADVISOR_TOOL_NAME, agentId)
      ? (req: AdvisorRequest, sig: AbortSignal) => this.toolRegistry.execute({ id: `escalation-advisor-${crypto.randomUUID()}`, type: 'function', function: { name: ADVISOR_TOOL_NAME, arguments: { question: req.question, context: req.context, kind: 'answer' } } }, { agentId, metadata: {} }, sig)
      : undefined)
    const escalate = createEscalationFactory<{ readonly id: string; readonly cwd: string }>({
      runtime: () => runtime, env: {}, boundaryMode: () => 'off', advisorAvailable: () => consultAdvisor !== undefined,
      defaultMode: () => defaultEscalationMode({ runtime, env: {}, model, local: () => false }),
    })
    const session = { id: 'sdk', cwd: this.workspaceRoot }, runSafety = this.defaultPermissionMode === 'accept-all' ? undefined : this.runSafety, checks = settings.checks ?? 'warn'
    return {
      projectRoot: this.workspaceRoot,
      hooks: { checks: () => checks, escalate: findings => escalate(session, findings), ...(consultAdvisor ? { consultAdvisor } : {}), ...(runSafety ? { inputFindings: () => runSafety.inputFindings() } : {}) },
    }
  }

  async run(prompt: string, options: XerxesQueryOptions = {}, signal?: AbortSignal): Promise<TurnResult> {
    const stream = this.runStream(prompt, options, signal)
    for (;;) { const next = await stream.next(); if (next.done) return next.value }
  }

  async *runStream(prompt: string, options: XerxesQueryOptions = {}, signal?: AbortSignal): AsyncGenerator<StreamEvent, TurnResult, void> {
    const agentId = options.agentId ?? this.currentAgentId, engine = this.engineFor(options)
    if (this.memory) {
      const memories = this.memory.search(prompt, 3, undefined, { useSemantic: true }).filter(i => i.content.trim())
      if (memories.length) {
        if (engine.config.systemPrompt && !engine.state.messages.some(m => m.role === 'system')) engine.state.messages.push({ role: 'system', content: engine.config.systemPrompt })
        engine.state.messages.push({ role: 'system', content: `Relevant retained memory for this turn:\n${memories.map(i => `- ${i.content}`).join('\n')}` })
        engine.state.metadata.memory_context_agent = agentId
      }
    }
    const turnId = this.auditEmitter?.emitTurnStart({ agentId, sessionId: engine.sessionId, prompt })
    try {
      const events = engine.submitStream(prompt, signal)
      for (;;) {
        const next = await events.next()
        if (next.done) {
          const content = next.value.output.trim()
          if (this.memory && content.length >= this.memoryMinChars) this.memory.save(content, { source: 'xerxes_facade' }, { agentId, conversationId: engine.sessionId, importance: 0.5, memoryType: 'turn' })
          this.auditEmitter?.emitTurnEnd({ agentId, sessionId: engine.sessionId, ...(turnId ? { turnId } : {}), content: next.value.output, functionCallsCount: next.value.toolCalls.length })
          return next.value
        }
        this.auditEvent(next.value, agentId, engine.sessionId, turnId)
        yield next.value
      }
    } catch (error) {
      this.auditEmitter?.emitError({ agentId, sessionId: engine.sessionId, ...(turnId ? { turnId } : {}), errorType: error instanceof Error ? error.name : 'Error', errorMessage: errorMessage(error), context: 'xerxes_facade' })
      this.auditEmitter?.emitTurnEnd({ agentId, sessionId: engine.sessionId, ...(turnId ? { turnId } : {}), content: '' })
      throw error
    }
  }

  closeSession(sessionId?: string, agentId = this.currentAgentId): boolean { return this.engines.delete(engineKey(agentId, sessionId)) }

  private engineFor(options: XerxesQueryOptions): QueryEngine {
    if (options.freshSession) return this.createQueryEngine(options)
    const key = engineKey(options.agentId ?? this.currentAgentId, options.sessionId)
    let engine = this.engines.get(key)
    if (!engine) { engine = this.createQueryEngine(options); this.engines.set(key, engine) }
    return engine
  }

  private requireAgent(agentId: string): RegisteredAgent {
    const agent = this.agents.get(agentId)
    if (!agent) throw new ConfigurationError('agent', `is not registered: ${agentId}`)
    return agent
  }

  private auditEvent(event: StreamEvent, agentId: string, sessionId: string, turnId: string | undefined): void {
    if (!this.auditEmitter) return
    const ctx = { agentId, sessionId, ...(turnId ? { turnId } : {}) }
    if (event.type === 'tool_start') this.auditEmitter.emitToolCallAttempt({ ...ctx, toolName: event.call.function.name, args: event.call.function.arguments })
    else if (event.type === 'tool_end') {
      if (!event.result.permitted) this.auditEmitter.emitToolPolicyDecision({ ...ctx, toolName: event.result.name, action: 'deny', source: 'permission' })
      else if (event.result.result.startsWith('Tool execution failed:')) this.auditEmitter.emitToolCallFailure({ ...ctx, toolName: event.result.name, errorType: 'ToolExecutionError', errorMessage: event.result.result })
      else this.auditEmitter.emitToolCallComplete({ ...ctx, toolName: event.result.name, durationMs: event.result.durationMs, result: event.result.result })
    } else if (event.type === 'provider_retry' && event.final) {
      this.auditEmitter.emitError({ ...ctx, errorType: 'ProviderError', errorMessage: event.error, context: 'provider_stream' })
    }
  }
}
