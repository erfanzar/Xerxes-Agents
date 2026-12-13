// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { join, resolve } from 'node:path'

import { ACP_HELP, parseAcpCommandOptions, type AcpPermissionMode } from '../acp/command.js'
import { writeAcpRegistryFile } from '../acp/registry.js'
import { AcpAgentRunner } from '../acp/runner.js'
import { AcpServer } from '../acp/server.js'
import { serveACPStdio } from '../acp/transport.js'
import { loadAgentDefinitions, resolveAgentDefinition, type AgentDefinition } from '../agents/definitions.js'
import { parseAgentIntelligenceConfig } from '../agents/intelligence.js'
import { AgentPresetRoster } from '../agents/presets.js'
import { AgentSettingsStore } from '../agents/settingsStore.js'
import { toolListAdmits } from '../agents/toolPatterns.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { ProfileStore, resolvedProfileContextLimit, resolvedProfileMaxOutputTokens } from '../bridge/profiles.js'
import { errorMessage } from '../core/parse.js'
import { registerConfiguredAdvisor } from '../daemon/advisorWiring.js'
import { agentProviderResolver, agentProviderRouteResolver, providerRouteIdentity } from '../daemon/agentProvider.js'
import { loadSystemDaemonConfig, type DaemonConfig } from '../daemon/config.js'
import { recallMemoryDirectory, xerxesHome } from '../daemon/paths.js'
import type { InMemoryDaemonRuntime } from '../daemon/runtime.js'
import { openAiOutputTokens, runtimeConnection, runtimePermissionMode } from '../daemon/runtimeConnection.js'
import { DaemonSubagentEventBus } from '../daemon/subagentEvents.js'
import { createNativeSubagentHost } from '../daemon/subagentHost.js'
import { DaemonSwarmHost } from '../daemon/swarmHost.js'
import { createEscalationFactory } from '../daemon/turnEscalation.js'
import { formatSubagentResults } from '../daemon/turnRunner.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { DeclarativeToolForge } from '../extensions/declarativeForge.js'
import { defaultSkillDiscoveryRoots, SkillRegistry, trustedHashWorkspaceSkills } from '../extensions/skills.js'
import { createLlmClient } from '../llms/client.js'
import { resolveMaxOutputTokens } from '../llms/outputTokens.js'
import { defaultMaxNetworkRetries, getProviderConfig as providerConfigFor, parseProviderNetworkConfig, resolveProvider as resolveProviderName } from '../llms/providerRegistry.js'
import { systemEngineRecoveryFor } from '../local/systemEngineRecovery.js'
import { loadConfiguredLsp } from '../lsp/configured.js'
import { startConfiguredMcpServers } from '../mcp/configured.js'
import { MCPManager } from '../mcp/manager.js'
import { AgentMemory } from '../memory/agentMemory.js'
import { getAgentSelfMemory } from '../memory/agentSelfMemory.js'
import type { SpawnedAgentSnapshot } from '../operators/subagents.js'
import { bootstrap, bootstrapSubagentsForAgent } from '../runtime/bootstrap.js'
import { runCascadingTurn, type CascadeHooks, type CascadeStep } from '../runtime/cascade.js'
import type { OutputFormat } from '../runtime/commandOptions.js'
import { EditFeedback } from '../runtime/editFeedback.js'
import { defaultEscalationMode } from '../runtime/escalationPolicy.js'
import { buildLeanSystemPrompt, localDay, parsePromptProfileConfig, readLeanProjectInstructions, selectLeanTools, type PromptProfileRoute } from '../runtime/leanPrompt.js'
import { enableLocalOnly, localOnlyActive, parseLocalOnlyConfig } from '../runtime/localOnly.js'
import { newOneShotSessionId, OneShotSessionRecorder, oneShotTranscriptStore, parseOneShotSaveConfig, userHookRunnerForCwd } from '../runtime/oneShotSession.js'
import type { WorkflowPreflightPorts } from '../runtime/preflight.js'
import { inheritedSelectionValidator, profileInventoryHost, profileSelectionValidator } from '../runtime/profileInventory.js'
import { resolveReplyBudget } from '../runtime/replyBudget.js'
import { parseChecksConfig, renderFindings } from '../runtime/resultChecks.js'
import { RunSafetyRegistry, type RunSafety } from '../runtime/runSafety.js'
import { getActiveSession } from '../runtime/sessionContext.js'
import { nativeSubagentWorktrees } from '../runtime/subagentWorktrees.js'
import { deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'
import { createAgentState } from '../streaming/events.js'
import { DEFAULT_PERMISSION_MODE, type PermissionBroker, type PermissionMode } from '../streaming/permissions.js'
import { registerAgentPresetTools } from '../tools/agentPresets.js'
import { MacOSComputerUseHost } from '../tools/computerUse/host.js'
import { registerCreatorForgeTool } from '../tools/creatorForge.js'
import { extraToolOptions, parseExtraTools, registerClaudeAgentTools, registerClaudeSkillTool, registerCoreTools } from '../tools/index.js'
import { addLspToolToBuiltinAgents, registerConfiguredLspTool } from '../tools/lspTools.js'
import { addMcpToolsToBuiltinAgents, registerMcpTools } from '../tools/mcpTools.js'
import { createMemoryToolContextResolver, type MemoryToolContextResolver } from '../tools/memoryToolContext.js'
import { addModelInventoryToBuiltinAgents } from '../tools/modelInventoryTools.js'
import { registerSwarmTools } from '../tools/swarmTools.js'
import type { ToolDefinition } from '../types/toolCalls.js'
import { reportCommandUsageError, RuntimeConnectionRequiredError, samplingParams, stringSetting } from './ui.js'

export const applyLocalOnly = (config: DaemonConfig): void => { if (parseLocalOnlyConfig(config.runtime, process.env)) enableLocalOnly() }
export const mcpHostOptions = (workspace: string) => ({ home: xerxesHome(), workspace, allowWorkspace: /^(1|true|yes|on)$/i.test(process.env.XERXES_ALLOW_WORKSPACE_CONFIG ?? ''), report: (m: string) => console.error(`mcp: ${m}`) })
export const generateImageToolOptions = (workspaceRoot: string) => ({ resolveApiKey: () => process.env.OPENROUTER_API_KEY?.trim() ?? '', workspaceRoot })
export const memoryToolContextResolver = (defaultProjectRoot: string): MemoryToolContextResolver => createMemoryToolContextResolver({ directory: recallMemoryDirectory(), defaultProjectRoot })
export const childPromptRoute = (profileStore: Pick<ProfileStore, 'active'>, model: string): PromptProfileRoute => {
  const contextLimit = resolvedProfileContextLimit(profileStore.active(), model)
  return { model, ...(contextLimit === undefined ? {} : { contextLimit }) }
}

export function workflowPreflightPorts(profileStore: ProfileStore, workspaceRoot: string): WorkflowPreflightPorts {
  return {
    worktreeAvailable: () => {
      const cwd = getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot
      const probe = Bun.spawnSync(['git', '-C', cwd, 'rev-parse', '--is-inside-work-tree'], { stdout: 'pipe', stderr: 'ignore' })
      return probe.exitCode === 0 && probe.stdout.toString().trim() === 'true'
    },
    resolveModel: (profile?: string) => !profile || profileStore.get(profile) ? 'ok' : `no provider profile named ${JSON.stringify(profile)} is configured (see /provider list)`,
  }
}

function agentToolDefinitions(definitions: readonly ToolDefinition[], agent: AgentDefinition | undefined): readonly ToolDefinition[] {
  if (!agent) return definitions
  const listed = new Set(agent.tools), allowed = agent.allowedTools === null ? undefined : new Set(agent.allowedTools), excluded = new Set(agent.excludeTools)
  return definitions.filter(d => !excluded.has(d.function.name) && (!allowed || toolListAdmits(allowed, d.function.name)) && (!listed.size || toolListAdmits(listed, d.function.name)))
}

const joinSystemPrompts = (...sections: Array<string | undefined>): string | undefined =>
  sections.filter((s): s is string => Boolean(s?.trim())).join('\n\n') || undefined

function headlessCascadeHooks(input: {
  readonly runtime: Record<string, unknown>; readonly sessionId: string; readonly workspaceRoot: string; readonly model: string
  readonly local: () => boolean; readonly tools: ToolRegistry; readonly advisorRegistered: boolean; readonly agentId: string
}): CascadeHooks {
  const session = { id: input.sessionId, cwd: input.workspaceRoot }
  const escalate = createEscalationFactory<typeof session>({
    runtime: () => input.runtime,
    boundaryMode: () => parseDataBoundaryConfig(input.runtime, process.env, { root: input.workspaceRoot }).mode,
    advisorAvailable: () => input.advisorRegistered,
    defaultMode: () => defaultEscalationMode({ runtime: input.runtime, env: process.env, model: input.model, local: input.local }),
  })
  const checks = parseChecksConfig(input.runtime, process.env)
  return {
    checks: () => checks,
    escalate: findings => escalate(session, findings),
    ...(input.advisorRegistered ? {
      consultAdvisor: (req, sig) => input.tools.execute({
        id: `escalation-advisor-${crypto.randomUUID()}`, type: 'function',
        function: { name: 'AskAdvisor', arguments: { question: req.question, context: req.context, kind: 'answer' } },
      }, { agentId: input.agentId, metadata: {}, sessionId: input.sessionId }, sig),
    } : {}),
  }
}

const cascadeStepLines = (s: CascadeStep): string[] => [
  ...(s.checkError === undefined ? [] : [`Result checks did not run: ${s.checkError}`]),
  ...(s.escalationError === undefined ? [] : [`Escalation did not run: ${s.escalationError}`]),
  ...(s.findings.length ? [renderFindings(s.findings)] : []),
  ...(s.escalation ? [s.escalation.message] : []),
  ...(s.advisor?.answered === true ? ['Escalation: the advisor answered; the model retries with its advice.'] : []),
  ...(s.advisor?.answered === false ? [`Advisor consult failed: ${s.advisor.error}`] : []),
]

const cascadeStepRecord = (s: CascadeStep): Record<string, unknown> => ({
  checks: s.checksMode, findings: s.findings.map(f => ({ ...f })),
  ...(s.escalation ? { escalation: s.escalation.action } : {}),
  ...(s.advisor ? { advisor: s.advisor.answered ? 'answered' : 'failed' } : {}),
  retried: s.feedback !== undefined,
})

const oneShotPermissionBroker = (): PermissionBroker => ({
  request: async req => {
    process.stderr.write(`Refused without asking: ${req.description.split('\n')[0]}\nOne-shot runs don't ask for approval. Run the task in the TUI, or set runtime.permission_mode to accept-all.\n`)
    return 'reject'
  },
})

async function oneShotRunSafety(mode: PermissionMode, sessionId: string, workspaceRoot: string): Promise<RunSafety | undefined> {
  if (mode !== 'auto' && !localOnlyActive()) return undefined
  try {
    const runSafety = await new RunSafetyRegistry().forSession(sessionId, workspaceRoot)
    if (runSafety.sandboxUnavailable) process.stderr.write(`Commands are refused in this run: ${runSafety.sandboxUnavailable}.\n`)
    return runSafety
  } catch (error) {
    process.stderr.write(`The safety floor did not start, so writes and commands are refused: ${errorMessage(error)}\n`)
    return undefined
  }
}

async function createHeadlessWorkspace(input: {
  readonly config: DaemonConfig; readonly workspaceRoot: string; readonly agentReference?: string
  readonly permissionModeOverride?: PermissionMode; readonly missingConnectionError: () => Error
}) {
  const { config, workspaceRoot } = input
  const profileStore = new ProfileStore()
  const connection = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() })
  if (!connection) throw input.missingConnectionError()
  const permissionMode = input.permissionModeOverride ?? connection.permissionMode
  const mcpManager = new MCPManager(), lspManager = loadConfiguredLsp(xerxesHome()), computerUseHost = new MacOSComputerUseHost()
  const disposeBase = async () => { try { await computerUseHost.dispose() } finally { try { await lspManager.close() } finally { await mcpManager.disconnectAll() } } }
  try {
    await startConfiguredMcpServers(mcpManager, mcpHostOptions(workspaceRoot))
    const tools = new ToolRegistry(), mcpTools = registerMcpTools(tools, mcpManager)
    registerConfiguredLspTool(tools, lspManager, () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot)
    const skillRegistry = new SkillRegistry({ workspaceTrust: trustedHashWorkspaceSkills() })
    await skillRegistry.refresh(...defaultSkillDiscoveryRoots({ cwd: workspaceRoot }))
    const memoryToolContext = memoryToolContextResolver(workspaceRoot), agentMemory = new AgentMemory({ projectRoot: workspaceRoot })
    const computerUseTool = computerUseHost.toolOptions(config.runtime), extraTools = parseExtraTools(config.runtime, process.env)
    const settingsStore = new AgentSettingsStore(join(xerxesHome(), 'daemon', 'agent-settings.sqlite'))
    registerCoreTools(tools, {
      ...extraToolOptions(extraTools), modelInventory: profileInventoryHost(profileStore, settingsStore),
      workspaceRoot, activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd,
      ...(localOnlyActive() ? { includeWebTools: false } : { generateImageTool: generateImageToolOptions(workspaceRoot) }),
      ...(computerUseTool === undefined ? {} : { computerUseTool }),
      agentMemoryTools: { memory: agentMemory, resolveSelfMemory: ctx => getAgentSelfMemory(ctx.agentId ?? 'default', typeof ctx.metadata.project_root === 'string' ? ctx.metadata.project_root : workspaceRoot) },
      ...(extraTools.has('memory') ? { memoryTools: { resolveContext: memoryToolContext.resolve } } : {}),
    })
    registerCreatorForgeTool(tools, new DeclarativeToolForge())
    registerAgentPresetTools(tools, new AgentPresetRoster({ projectDirectory: workspaceRoot }))
    registerClaudeSkillTool(tools, skillRegistry)
    const advisorRegistered = registerConfiguredAdvisor(tools, { runtime: config.runtime, profiles: profileStore, workspaceRoot, reportError: m => console.error(m) })
    const definitions = loadAgentDefinitions({ cwd: workspaceRoot })
    addMcpToolsToBuiltinAgents(definitions, mcpTools); addLspToolToBuiltinAgents(definitions, lspManager); addModelInventoryToBuiltinAgents(definitions)
    const agent = input.agentReference === undefined ? definitions.get('default') : resolveAgentDefinition(input.agentReference, { builtinDefinitions: definitions, cwd: workspaceRoot })
    const agentId = agent?.name ?? 'default', selfMemory = getAgentSelfMemory(agentId, workspaceRoot), model = agent?.model || connection.model
    const maxOutputTokens = (c: string) => resolvedProfileMaxOutputTokens(profileStore.active(), c)
    const effectiveMaxTokens = openAiOutputTokens(model, { provider: connection.provider, base_url: connection.baseUrl })
      ? resolveMaxOutputTokens(connection.maxTokens, maxOutputTokens(model))
      : (connection.maxTokens === -1 ? undefined : connection.maxTokens) ?? maxOutputTokens(model)
    const providerNetwork = parseProviderNetworkConfig(config.runtime), llmModel = input.agentReference === undefined ? connection.model : model
    const llm = createLlmClient(llmModel, {
      ...(connection.apiKey ? { api_key: connection.apiKey } : {}), ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}),
      ...(connection.provider ? { provider: connection.provider } : {}), ...(connection.responsesApi ? { responses_api: true } : {}),
    }, {
      ...profileSessionOptions({ ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}), ...(connection.isolatedAuth ? { isolated_auth: true } : {}) }),
      connectTimeoutMs: providerNetwork.connectTimeoutMs,
    })
    const subagentHost = createNativeSubagentHost({
      ...(connection.reasoningEffort ? { reasoningEffort: connection.reasoningEffort } : {}),
      skillRegistry, promptProfileFor: m => parsePromptProfileConfig(config.runtime, process.env, undefined, childPromptRoute(profileStore, m)),
      worktreeForWorkspace: nativeSubagentWorktrees, resolveProviderProfile: agentProviderResolver(profileStore), resolveProviderRoute: agentProviderRouteResolver(profileStore),
      inheritedProviderRoute: providerRouteIdentity(connection.model, connection), validateProviderSelection: profileSelectionValidator(profileStore), validateInheritedSelection: inheritedSelectionValidator(connection),
      agentDefinitions: definitions, contextLimit: c => resolvedProfileContextLimit(profileStore.active(), c), cwd: workspaceRoot, eventBus: new DaemonSubagentEventBus(),
      ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}), llm,
      ...(connection.maxTokens === undefined ? {} : { maxTokens: connection.maxTokens }), maxOutputTokens, model, permissionMode,
      ...samplingParams(connection), toolExecutor: tools, tools: tools.definitions(),
    })
    registerClaudeAgentTools(tools, {
      availableAgents: bootstrapSubagentsForAgent(definitions, agentId),
      intelligence: settingsStore.read().settings ?? parseAgentIntelligenceConfig(config.runtime.agent_intelligence),
      backgroundAgents: subagentHost.turnCoordinator, manager: subagentHost.managerPort, workflowPreflight: workflowPreflightPorts(profileStore, workspaceRoot),
    })
    const activeProfile = config.runtime.provider || config.runtime.base_url || config.runtime.api_key ? undefined : profileStore.active()
    const lean = parsePromptProfileConfig(config.runtime, process.env, activeProfile?.prompt_profile, childPromptRoute(profileStore, model)) === 'lean'
    const resolvedBaseUrl = connection.baseUrl ?? providerConfigFor(resolveProviderName(llmModel, { ...(connection.provider ? { provider: connection.provider } : {}) })).baseUrl
    const maxNetworkRetries = providerNetwork.maxNetworkRetries ?? defaultMaxNetworkRetries(resolvedBaseUrl)
    return {
      profileStore, connection, permissionMode, mcpManager, lspManager, tools, skillRegistry, agentMemory, selfMemory,
      advisorRegistered, definitions, agent, agentId, model, effectiveMaxTokens, llm, subagentHost, activeProfile, lean,
      resolvedBaseUrl, maxNetworkRetries, settingsStore,
      buildPrompt: async (selectedTools: readonly ToolDefinition[], opts: { includeAgentMemory?: boolean; includeCustomAgentOnLean?: boolean; overlay?: string; commandSandbox?: boolean; localOnly?: boolean } = {}) =>
        lean
          ? joinSystemPrompts(
              buildLeanSystemPrompt({
                cwd: workspaceRoot, model, date: localDay(new Date()), toolNames: selectedTools.map(t => t.function.name),
                ...(opts.commandSandbox === undefined ? {} : { commandSandbox: opts.commandSandbox }),
                ...(opts.localOnly === undefined ? {} : { localOnly: opts.localOnly }),
                projectInstructions: await readLeanProjectInstructions(workspaceRoot),
              }),
              opts.includeCustomAgentOnLean ? agent?.systemPrompt : undefined, opts.overlay,
            )
          : joinSystemPrompts(
              (await bootstrap({ cwd: workspaceRoot, ...(skillRegistry.markdownIndex() ? { skills: skillRegistry.markdownIndex() } : {}), model, subagents: bootstrapSubagentsForAgent(definitions, agentId), tools: selectedTools })).systemPrompt,
              agent?.systemPrompt, opts.includeAgentMemory ? await agentMemory.toPromptSection() : undefined, await selfMemory.systemPromptAddendum(), opts.overlay,
            ),
      dispose: async () => { try { await subagentHost.manager.shutdown() } finally { await disposeBase() } },
    }
  } catch (error) { await disposeBase(); throw error }
}

export async function runAcp(args: readonly string[]): Promise<void> {
  const options = parseAcpCommandOptions(args)
  if (options.help) { console.log(ACP_HELP); return }
  if (options.writeRegistry) { console.log(`Wrote ACP registry manifest: ${await writeAcpRegistryFile()}`); return }
  const config = loadSystemDaemonConfig({ ...(options.projectDirectory ? { projectDirectory: options.projectDirectory } : {}) })
  applyLocalOnly(config)
  const workspaceRoot = options.projectDirectory ?? config.projectDirectory
  const ws = await createHeadlessWorkspace({
    config, workspaceRoot, ...(options.permissionMode === undefined ? {} : { permissionModeOverride: options.permissionMode as AcpPermissionMode }),
    missingConnectionError: () => new Error('ACP requires a configured runtime connection or active provider profile'),
  })
  try {
    const agentTools = agentToolDefinitions(ws.tools.definitions(), ws.agent)
    const selectedTools = ws.lean ? selectLeanTools(agentTools) : agentTools
    const systemPrompt = await ws.buildPrompt(selectedTools)
    const acpRunSafety = new RunSafetyRegistry()
    const runner = new AcpAgentRunner({
      runSafetyFor: (sid, cwd) => acpRunSafety.forSession(sid, cwd),
      recoverEngineFor: c => systemEngineRecoveryFor(config.runtime, process.env)({ baseUrl: ws.connection.baseUrl, model: c }),
      replyBudgetFor: c => resolveReplyBudget(config.runtime, c),
      cascadeFor: (sessionId, cwd) => ({
        hooks: headlessCascadeHooks({
          runtime: config.runtime, sessionId, workspaceRoot: cwd, model: ws.model,
          local: () => deriveDataTrust(ws.activeProfile ?? (ws.connection.baseUrl ? { base_url: ws.connection.baseUrl } : undefined)) === 'local',
          tools: ws.tools, advisorRegistered: ws.advisorRegistered, agentId: ws.agentId,
        }),
      }),
      ...(process.env.XERXES_EDIT_DIAGNOSTICS?.trim() === '0' ? {} : { createEditFeedback: cwd => new EditFeedback(cwd, undefined, ws.lspManager.configured ? ws.lspManager.forWorkspace(cwd) : undefined) }),
      llm: ws.llm, model: ws.model, agentId: ws.agentId, ...(systemPrompt ? { systemPrompt } : {}),
      ...(ws.effectiveMaxTokens === undefined ? {} : { maxTokens: ws.effectiveMaxTokens }),
      defaultPermissionMode: ws.permissionMode, hookRunnerForCwd: userHookRunnerForCwd({ home: xerxesHome() }),
      maxNetworkRetries: ws.maxNetworkRetries, subagentCoordinator: ws.subagentHost.turnCoordinator,
      ...samplingParams(ws.connection), tools: selectedTools, toolExecutor: ws.tools,
    })
    await serveACPStdio(new AcpServer({ runner, onSessionClose: sid => ws.subagentHost.cancelSource(sid) }), Bun.stdin.stream(), line => { process.stdout.write(line) })
  } finally { await ws.dispose() }
}

export async function runOneShotOrUsageError(
  prompt: string,
  agentReference: string | undefined,
  options: { readonly outputFormat?: OutputFormat; readonly noSave?: boolean; readonly activateImmortals?: boolean } = {},
): Promise<void> {
  try { await runOneShot(prompt, agentReference, options) } catch (error) {
    if (error instanceof RuntimeConnectionRequiredError) reportCommandUsageError(error, 'xerxes --help')
    throw error
  }
}

async function runOneShot(
  prompt: string,
  agentReference?: string,
  options: { readonly outputFormat?: OutputFormat; readonly noSave?: boolean; readonly activateImmortals?: boolean } = {},
): Promise<void> {
  const config = loadSystemDaemonConfig()
  applyLocalOnly(config)
  const saveRun = options.noSave !== true && parseOneShotSaveConfig(config.runtime), workspaceRoot = config.projectDirectory
  const ws = await createHeadlessWorkspace({
    config, workspaceRoot, ...(agentReference === undefined ? {} : { agentReference }),
    missingConnectionError: () => new RuntimeConnectionRequiredError('One-shot execution requires a configured runtime connection or active provider profile'),
  })
  let oneShotSwarmHost: DaemonSwarmHost | undefined
  try {
    const sessionId = saveRun ? newOneShotSessionId() : `oneshot-${crypto.randomUUID()}`
    oneShotSwarmHost = new DaemonSwarmHost({
      profileStore: ws.profileStore, fallbackLlm: ws.llm, defaultModel: () => ws.model,
      permissionMode: () => ws.connection.permissionMode, lspManager: ws.lspManager, mcpManager: ws.mcpManager,
      modelInventoryHost: profileInventoryHost(ws.profileStore, ws.settingsStore), skillRegistryForWorkspace: () => ws.skillRegistry,
    })
    const oneShotSwarmManager = await oneShotSwarmHost.ensureSession({ id: sessionId, cwd: workspaceRoot, model: ws.model })
    const immortalsActivation = options.activateImmortals === true ? await oneShotSwarmHost.activateCoordinator({ id: sessionId, cwd: workspaceRoot, model: ws.model, enabled: true }) : undefined
    const oneShotSwarmRegistration = registerSwarmTools(ws.tools, { swarm: oneShotSwarmManager })
    const agentTools = agentToolDefinitions(ws.tools.definitions(), ws.agent)
    const baseSelectedTools = ws.lean ? selectLeanTools(agentTools) : agentTools
    const selectedTools = [...baseSelectedTools, ...oneShotSwarmRegistration.visibleDefinitions().filter(d => !baseSelectedTools.some(e => e.function.name === d.function.name))]
    const runSafety = await oneShotRunSafety(ws.connection.permissionMode, 'oneshot', workspaceRoot)
    const systemPrompt = await ws.buildPrompt(selectedTools, {
      includeAgentMemory: true, includeCustomAgentOnLean: agentReference !== undefined,
      ...(immortalsActivation?.prompt_overlay ? { overlay: immortalsActivation.prompt_overlay } : {}),
      commandSandbox: runSafety?.commandSandbox() !== undefined, localOnly: localOnlyActive(),
    })
    const feedback = process.env.XERXES_EDIT_DIAGNOSTICS?.trim() === '0' ? undefined : new EditFeedback(workspaceRoot, undefined, ws.lspManager.configured ? ws.lspManager.forWorkspace(workspaceRoot) : undefined)
    const state = createAgentState()
    const recorder = saveRun
      ? new OneShotSessionRecorder({ store: oneShotTranscriptStore(xerxesHome(), workspaceRoot), sessionId, cwd: workspaceRoot, agentId: ws.agentId, model: ws.model, agentsRoot: join(xerxesHome(), 'agents'), permissionMode: ws.connection.permissionMode, ...(systemPrompt ? { systemPrompt } : {}) })
      : undefined
    if (recorder && process.stderr.isTTY) process.stderr.write(`session: ${sessionId}\n`)
    const interrupt = new AbortController()
    const onSigint = () => { if (interrupt.signal.aborted) process.exit(130); interrupt.abort(new DOMException('Interrupted', 'AbortError')) }
    process.on('SIGINT', onSigint)
    const subagentCohort = ws.subagentHost.turnCoordinator.begin(sessionId), outputFormat: OutputFormat = options.outputFormat ?? 'text'
    let pendingSnapshots: readonly SpawnedAgentSnapshot[] = [], wroteText = false, bufferedText = ''
    let terminalProviderError: string | undefined, stopReason: string | undefined, lastUsage: Record<string, unknown> | undefined
    const writeStreamJson = (record: Record<string, unknown>) => process.stdout.write(`${JSON.stringify(record)}\n`)
    const recoverEngine = systemEngineRecoveryFor(config.runtime, process.env)({ baseUrl: ws.resolvedBaseUrl, model: ws.model })
    const cascadeHooks: CascadeHooks = {
      ...headlessCascadeHooks({
        runtime: config.runtime, sessionId, workspaceRoot, model: ws.model,
        local: () => deriveDataTrust(ws.activeProfile ?? (ws.connection.baseUrl ? { base_url: ws.connection.baseUrl } : undefined)) === 'local',
        tools: ws.tools, advisorRegistered: ws.advisorRegistered, agentId: ws.agentId,
      }),
      ...(runSafety && ws.connection.permissionMode !== 'accept-all' ? { inputFindings: () => runSafety.inputFindings() } : {}),
    }
    const cascadeSteps: Record<string, unknown>[] = []
    try {
      for await (const event of runCascadingTurn(
        {
          model: ws.model, state, userMessage: prompt, permissionMode: ws.connection.permissionMode, sessionId,
          ...(ws.agent?.name ? { agentId: ws.agent.name } : {}), ...(systemPrompt ? { systemPrompt } : {}),
          ...(ws.effectiveMaxTokens === undefined ? {} : { maxTokens: ws.effectiveMaxTokens }),
          ...samplingParams(ws.connection), tools: selectedTools, replyBudget: resolveReplyBudget(config.runtime, ws.model),
        },
        {
          awaitAgentEvents: async sig => { pendingSnapshots = await subagentCohort.waitForResults(sig); return formatSubagentResults(pendingSnapshots) },
          acknowledgeAgentEvents: () => { if (pendingSnapshots.length) { ws.subagentHost.turnCoordinator.consume(pendingSnapshots); pendingSnapshots = [] } },
          llm: ws.llm, hookRunner: userHookRunnerForCwd({ home: xerxesHome() })(workspaceRoot), maxNetworkRetries: ws.maxNetworkRetries,
          permissionBroker: oneShotPermissionBroker(), ...(runSafety ? { runSafety } : {}), ...(recoverEngine ? { recoverEngine } : {}),
          toolExecutor: feedback ? feedback.wrap(ws.tools) : ws.tools,
        },
        {
          hooks: cascadeHooks, projectRoot: workspaceRoot,
          onStep: step => {
            if (!step.findings.length && !step.escalation && !step.checkError && !step.escalationError) return
            const record = cascadeStepRecord(step)
            cascadeSteps.push(record)
            if (outputFormat === 'stream-json') writeStreamJson({ type: 'cascade', ...record })
            else for (const line of cascadeStepLines(step)) process.stderr.write(`${line}\n`)
          },
        },
        interrupt.signal,
      )) {
        if (recorder && (event.type === 'tool_end' || event.type === 'turn_done')) recorder.schedule(state)
        if (event.type === 'text') {
          wroteText = true
          if (outputFormat === 'stream-json') writeStreamJson({ text: event.text, type: 'text' })
          else if (outputFormat === 'json') bufferedText += event.text
          else process.stdout.write(event.text)
        } else if (outputFormat === 'stream-json' && (event.type === 'tool_start' || event.type === 'tool_end')) {
          writeStreamJson({ ...(event as unknown as Record<string, unknown>), type: event.type })
        } else if (event.type === 'usage_update') {
          lastUsage = { ...(event as unknown as Record<string, unknown>) }; delete lastUsage.type
        } else if (event.type === 'turn_done') {
          stopReason = (event as unknown as Record<string, unknown>).stopReason as string | undefined
        } else if (event.type === 'provider_retry' && event.final) {
          terminalProviderError = event.error; console.error(`Provider error: ${event.error}`)
        }
      }
    } finally {
      process.off('SIGINT', onSigint); subagentCohort.close(); await runSafety?.dispose()
      try { if (recorder) try { await recorder.flush(state) } catch (e) { console.error(`Could not save session ${sessionId}: ${errorMessage(e)}`) } }
      finally { oneShotSwarmRegistration.dispose(); await oneShotSwarmHost.close() }
    }
    if (interrupt.signal.aborted) { if (recorder) process.stderr.write(`interrupted; resume with: xerxes --resume ${sessionId} "<prompt>"\n`); process.exitCode = 130 }
    const diag = await feedback?.report()
    if (diag) {
      const text = `\n\n${diag}`
      if (outputFormat === 'json') bufferedText += text
      else if (outputFormat === 'stream-json') writeStreamJson({ type: 'text', text })
      else { process.stdout.write(text); wroteText = true }
    }
    if (outputFormat === 'json' || outputFormat === 'stream-json') {
      writeStreamJson({
        is_error: terminalProviderError !== undefined, session_id: sessionId, type: 'result',
        ...(outputFormat === 'json' ? { model: ws.model, response: bufferedText, ...(cascadeSteps.length ? { cascade: cascadeSteps } : {}) } : {}),
        ...(stopReason === undefined ? {} : { stop_reason: stopReason }), ...(lastUsage === undefined ? {} : { usage: lastUsage }),
      })
    } else if (wroteText) process.stdout.write('\n')
    if (terminalProviderError !== undefined) process.exitCode = 1
  } finally { try { await oneShotSwarmHost?.close() } finally { await ws.dispose() } }
}

export async function runResumedOneShot(
  sessionId: string,
  prompt: string,
  buildRuntime: (
    config: DaemonConfig, projectDirectory: string, profileStore: ProfileStore,
    host: { mcpManager: MCPManager; declarativeForge: DeclarativeToolForge; agentPresetRoster: AgentPresetRoster },
  ) => Promise<InMemoryDaemonRuntime>,
): Promise<void> {
  const projectDirectory = resolve(process.cwd()), config = loadSystemDaemonConfig({ projectDirectory })
  applyLocalOnly(config)
  const mcpManager = new MCPManager()
  try {
    await startConfiguredMcpServers(mcpManager, mcpHostOptions(projectDirectory))
    const runtime = await buildRuntime(config, projectDirectory, new ProfileStore(), { mcpManager, declarativeForge: new DeclarativeToolForge(), agentPresetRoster: new AgentPresetRoster({ projectDirectory }) })
    let wroteText = false, turnFailed = false
    try {
      runtime.reload({ permission_mode: runtimePermissionMode(config.runtime.permission_mode) ?? DEFAULT_PERMISSION_MODE })
      const session = await runtime.openSession(sessionId, undefined, { cwd: projectDirectory, resume: true })
      await runtime.submitTurn(session.sessionKey, prompt, event => {
        if (event.type === 'text_part') {
          const text = typeof event.payload.text === 'string' ? event.payload.text : ''
          if (text) { wroteText = true; process.stdout.write(text) }
        } else if (event.type === 'approval_request') {
          const desc = stringSetting(event.payload.description) || stringSetting(event.payload.tool_name) || 'a tool call'
          process.stderr.write(`Refused without asking: ${desc.split('\n')[0]}\nOne-shot runs don't ask for approval. Run the task in the TUI, or set runtime.permission_mode to accept-all.\n`)
        } else if (event.type === 'notification' && event.payload.level === 'error') {
          turnFailed = true; const msg = stringSetting(event.payload.message); if (msg) console.error(`Provider error: ${msg}`)
        }
      })
    } finally { await runtime.shutdown() }
    if (wroteText) process.stdout.write('\n')
    if (turnFailed) process.exitCode = 1
  } finally { await mcpManager.disconnectAll() }
}
