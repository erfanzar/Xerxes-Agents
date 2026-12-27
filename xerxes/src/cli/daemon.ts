// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { createHash, createHmac, randomBytes, timingSafeEqual } from 'node:crypto'
import { renameSync, rmSync, writeFileSync } from 'node:fs'
import { join, resolve } from 'node:path'

import { loadAgentDefinitions } from '../agents/definitions.js'
import { renderDelegationModels } from '../agents/delegationModels.js'
import { parseAgentIntelligenceConfig } from '../agents/intelligence.js'
import { AgentPresetRoster } from '../agents/presets.js'
import { AgentSettingsStore } from '../agents/settingsStore.js'
import { mergePersistedSubagentSnapshots } from '../agents/subagentPersistence.js'
import { addPluginToolsToBuiltinAgents } from '../agents/toolPatterns.js'
import { JSONLSinkCollector } from '../audit/collector.js'
import { AuditEmitter } from '../audit/emitter.js'
import { profileSessionOptions } from '../auth/profileSessionOptions.js'
import { canonicalProfileName, claudeAccountInUse, ProfileStore, resolvedProfileContextLimit, resolvedProfileMaxOutputTokens, type ProviderProfile } from '../bridge/profiles.js'
import { FetchDiscordApplicationRestPort } from '../channels/discordApplications.js'
import { BunDiscordGatewayWebSocketPort, FetchDiscordGatewayRestPort } from '../channels/discordGateway.js'
import { recordCompaction } from '../context/compactionHistory.js'
import { compactionSettingsPath, DEFAULT_AUTO_COMPACT_THRESHOLD, optionalCompactionThreshold, readCompactionSetting } from '../context/compactionThreshold.js'
import { CONTEXT_CALIBRATION_METADATA_KEY, contextCalibrationRatio, estimateContextTokens } from '../context/windowUsage.js'
import { ConfigurationError } from '../core/errors.js'
import { errorMessage } from '../core/parse.js'
import { acquireCronLease, releaseCronLease } from '../cron/lease.js'
import { createAccountFailover } from '../daemon/accountFailoverWiring.js'
import { registerConfiguredAdvisor } from '../daemon/advisorWiring.js'
import { agentProviderResolver, agentProviderRouteResolver, providerRouteIdentity } from '../daemon/agentProvider.js'
import { archiveSessionSearchPort } from '../daemon/archiveSearch.js'
import { createDaemonChannelManager, daemonChannelWebhookOptions } from '../daemon/channels.js'
import { compactMessagesIfNeeded, compactionSummaryBudgets, precompactArchivePath } from '../daemon/compactionRunner.js'
import { daemonConfigPath, type DaemonConfig } from '../daemon/config.js'
import { createHybridPlacement } from '../daemon/hybridPlanTool.js'
import type { DaemonInteractionBoard } from '../daemon/interactions.js'
import { ComputerUseConsentStore } from '../daemon/superagentComputerUse.js'
import { assertLegacyDaemonReleased } from '../daemon/legacyDaemon.js'
import { daemonMonitorWebhookHub } from '../daemon/monitorWebhooks.js'
import { escalationApprovalPort, outboundApprovalPort } from '../daemon/outboundGate.js'
import { daemonPaths, isBuildScopedDaemonSocket, xerxesHome } from '../daemon/paths.js'
import { createProductionInteractionBoard } from '../daemon/productionInteractions.js'
import { createSignInReadinessProbe } from '../daemon/providerReadiness.js'
import { RemoteProviderBindings } from '../daemon/remoteProviderBindings.js'
import { runtimeSettingsFile } from '../daemon/runMode.js'
import { InMemoryDaemonRuntime, type DaemonSession } from '../daemon/runtime.js'
import { nativeHarnessMode } from '../daemon/harnessMode.js'
import { runtimeConnection, runtimePermissionMode, thinkingDefaults } from '../daemon/runtimeConnection.js'
import { compactionCompletionPort, DaemonServer } from '../daemon/server.js'
import { BoundaryRegistry, chatAgent, createOutboundGateFactory, createSessionBoundaryFactory, readPrivateFolder } from '../daemon/sessionBoundary.js'
import { agentProvider, profileAcceptsModel, sessionProvider } from '../daemon/sessionProvider.js'
import { daemonBuildIdForEntry } from '../daemon/sourceBuild.js'
import { runStorageHygiene } from '../daemon/storageHygiene.js'
import { DaemonSubagentEventBus } from '../daemon/subagentEvents.js'
import { PrivateWait } from '../daemon/privateWait.js'
import { createNativeSubagentHost, subagentRetryWirePayload, type NativeSubagentHostOptions } from '../daemon/subagentHost.js'
import { resolveSubagentRetryRequest } from '../daemon/subagentRetryOwnership.js'
import { DaemonSwarmHost } from '../daemon/swarmHost.js'
import { createEscalationFactory } from '../daemon/turnEscalation.js'
import { createTurnRouter } from '../daemon/turnRouting.js'
import { AgentTurnRunner, SessionPromptSnapshots, type TurnReflectionInput } from '../daemon/turnRunner.js'
import { DaemonWorkspaces, type WorkspaceResources } from '../daemon/workspaceResources.js'
import { WorkspaceTurnRunner } from '../daemon/workspaceTurnRunner.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import { DeclarativeToolForge } from '../extensions/declarativeForge.js'
import { ManagedPlugins } from '../extensions/managedPlugins.js'
import { SkillRegistry } from '../extensions/skills.js'
import { recordTrustedSkillContent } from '../extensions/skillsGuard.js'
import { provideSkillCommand } from '../skills/skillCommand.js'
import { workspaceShellHooks } from '../extensions/workspaceHooks.js'
import { maintainClaudeCode } from '../llms/claudeCodeMaintenance.js'
import { createLlmClient } from '../llms/client.js'
import { modelsDev } from '../llms/modelsDev.js'
import { calcCost, defaultMaxNetworkRetries, parseProviderNetworkConfig } from '../llms/providerRegistry.js'
import { probeLoadedWindows, systemWindowFetch } from '../local/loadedWindow.js'
import { systemEngineRecoveryFor } from '../local/systemEngineRecovery.js'
import { loadConfiguredLsp } from '../lsp/configured.js'
import { createPythonCompletion } from '../lsp/pythonCompletion.js'
import { ruffFormat } from '../lsp/ruffFormat.js'
import { lspSettingsView, saveLspSettings } from '../lsp/settings.js'
import { LspSettingsStore } from '../lsp/settingsStore.js'
import { MCPManager } from '../mcp/manager.js'
import { McpSettingsStore } from '../mcp/settingsStore.js'
import { macGoogleAccounts } from '../mcp/googleAccounts.js'
import { registerGoogleTools, type GoogleRequest } from '../mcp/googleTools.js'
import { gatedGoogleRequest } from '../mcp/googleIsolation.js'
import { AgentMemory, projectMemoryDirectoryFor } from '../memory/agentMemory.js'
import { getAgentSelfMemory } from '../memory/agentSelfMemory.js'
import { GovernedMemoryStore } from '../memory/governedMemoryStore.js'
import { PersonalizationStore } from '../memory/personalization.js'
import { lessonIdsInContext, LessonStore, MAX_LESSON_EVIDENCE_SUMMARY, renderApprovedLessonsForTurn } from '../memory/lessons.js'
import { LessonSharing } from '../memory/lessonSharing.js'
import { ProjectSync } from '../memory/projectSync.js'
import { createRepoIdentityResolver } from '../memory/repoIdentity.js'
import { BrowserManager, registerBrowserManagerTools } from '../operators/browser.js'
import { PtySessionManager } from '../operators/pty.js'
import { parseFailoverSettings } from '../runtime/accountFailover.js'
import { isCodeProjectFolder } from '../runtime/objectiveGuard.js'
import { bootstrap, bootstrapSubagentsForAgent, NO_PROJECT_CONTEXT } from '../runtime/bootstrap.js'
import { ensureDaemonCompanionClis } from '../runtime/companionInstall.js'
import { autoSetupCuaDriver, SCREEN_CONTROL_FILE, screenControlOn } from '../runtime/cuaDriverConfig.js'
import { CUA_DRIVER_AUTO_INSTALL_ENV, setUpCuaDriver } from '../runtime/cuaDriverInstall.js'
import { EditFeedback } from '../runtime/editFeedback.js'
import { defaultEscalationMode } from '../runtime/escalationPolicy.js'
import { nativeFileMonitorSource } from '../runtime/fileMonitorSource.js'
import { findGoalEvidenceExecution, findLatestGoalEvidenceExecution, successfulGoalEvidence } from '../runtime/goalEvidence.js'
import { GoalTokenLedger } from '../runtime/goalTokenLedger.js'
import { registerGoalTools } from '../runtime/goalTools.js'
import { registerInteractionModeTool } from '../runtime/interactionModeTool.js'
import { parsePromptProfileConfig } from '../runtime/leanPrompt.js'
import { environmentBeforeLocalOnly, isLocalUrl, localOnlyActive } from '../runtime/localOnly.js'
import { formatBytes, hostMemoryGuardPorts, MemoryGuard, memoryGuardSupported, readMemoryGuardSettings, resolveMemoryLimitBytes } from '../runtime/memoryGuard.js'
import { closeModelUsageLedger, openModelUsageLedger } from '../runtime/modelUsageLedger.js'
import { ProcessRegistry } from '../runtime/processRegistry.js'
import { inheritedSelectionValidator } from '../runtime/profileInventory.js'
import { ReactionMailbox } from '../runtime/reactionMailbox.js'
import { restoreRecoveredModelCallScopes } from '../runtime/recoveredModelCallScopes.js'
import { reflectionModeFor, ReflectionProposalStore } from '../runtime/reflection.js'
import { createReflectionApplier } from '../runtime/reflectionApplier.js'
import { resolveReplyBudget } from '../runtime/replyBudget.js'
import { parseChecksConfig } from '../runtime/resultChecks.js'
import { RunHistory } from '../runtime/runHistory.js'
import { RunSafetyRegistry } from '../runtime/runSafety.js'
import { getActiveSession } from '../runtime/sessionContext.js'
import { nativeSubagentWorktrees } from '../runtime/subagentWorktrees.js'
import { TerminalMonitors } from '../runtime/terminalMonitors.js'
import { TerminalRegistry } from '../runtime/terminalRegistry.js'
import { nativeWebSocketMonitorSource } from '../runtime/websocketMonitorSource.js'
import { parseAutoReviewConfig } from '../security/autoReview.js'
import { boundaryPermissionPort, deriveDataTrust, parseDataBoundaryConfig } from '../security/dataBoundary.js'
import { setRunBoundary } from '../security/runBoundary.js'
import { DaemonTranscriptStore } from '../session/daemonTranscript.js'
import { ComputerUseGate, DEFAULT_PERMISSION_MODE } from '../streaming/permissions.js'
import { bridgeDurableTaskLifecycle } from '../tasks/durableTaskBridge.js'
import { DurableTaskRuntime } from '../tasks/durableTaskRuntime.js'
import { addLearningToolsToBuiltinAgents, registerSessionSearchTool, registerSkillCatalogTools, SkillBundleStore } from '../tools/agentMetaTools.js'
import { registerAgentPresetTools } from '../tools/agentPresets.js'
import { ASK_USER_OPTIONS_SCHEMA, ASK_USER_POLICY } from '../tools/askUserPolicy.js'
import { BackgroundCommandManager } from '../tools/backgroundCommands.js'
import { registerClaudeNotebookTools } from '../tools/claudeTools/notebook.js'
import { MacOSComputerUseHost } from '../tools/computerUse/host.js'
import { registerCreatorForgeTool } from '../tools/creatorForge.js'
import { FILE_READS_METADATA_KEY, fileStateTracker } from '../tools/fileState.js'
import { googleSearchFromEnv, registerGoogleSearchTool } from '../tools/googleSearch.js'
import { createLlmPlanGenerator, extraToolOptions, mediaToolsFromEnv, parseExtraTools, registerClaudeAgentTools, registerClaudeSkillTool, registerClaudeWorkflowTools, registerCoreTools } from '../tools/index.js'
import { MODEL_FACING_LEARNING_TOOLS, registerLessonTools } from '../tools/lessonTools.js'
import { addLspToolToBuiltinAgents, registerConfiguredLspTool } from '../tools/lspTools.js'
import { addMcpToolsToBuiltinAgents, registerMcpTools } from '../tools/mcpTools.js'
import { addModelInventoryToBuiltinAgents, type ModelInventoryHost } from '../tools/modelInventoryTools.js'
import { registerMonitorTools } from '../tools/monitorTools.js'
import { registerPluginManageTool } from '../tools/pluginManage.js'
import { registerReflectionTools } from '../tools/reflectionTools.js'
import { registerScheduleTools, type ScheduleToolHost } from '../tools/scheduleTools.js'
import type { ChatMessage } from '../types/messages.js'
import { COMPACTION_SUMMARY_MARKER } from '../context/compressor.js'
import { childPromptRoute, generateImageToolOptions, mcpHostOptions, memoryToolContextResolver, workflowPreflightPorts } from './headless.js'
import { samplingParams, websocketOptions } from './ui.js'

export {
  bridgeDurableTaskLifecycle, createLlmClient, createNativeSubagentHost, DurableTaskRuntime, errorMessage,
  InMemoryDaemonRuntime, join, mergePersistedSubagentSnapshots, profileSessionOptions, registerGoalTools,
  resolve, resolveSubagentRetryRequest, subagentRetryWirePayload, ToolRegistry,
}
export type { DaemonConfig, DaemonInteractionBoard, NativeSubagentHostOptions, ProviderProfile }

export interface ProfileClientBuilders {
  readonly turn: (profile: ProviderProfile, model: string, resp: boolean) => ReturnType<typeof createLlmClient>
  readonly fallback: (profile: ProviderProfile, model: string, resp: boolean) => ReturnType<typeof createLlmClient>
  readonly route: (profile: ProviderProfile, model: string, resp: boolean) => ReturnType<typeof createLlmClient>
  readonly planner: (profile: ProviderProfile, model: string, resp: boolean) => ReturnType<typeof createLlmClient>
  readonly swarmWorker: (profile: ProviderProfile, model: string) => ReturnType<typeof createLlmClient>
}

export interface DaemonRuntimeHost {
  readonly googleRequest?: GoogleRequest
  readonly remoteProviderBindings?: RemoteProviderBindings
  readonly learning?: ReturnType<typeof createLearningServices>
  readonly reflection?: (input: TurnReflectionInput) => Promise<{ id: string; summary: string } | undefined>
  readonly workspaces?: DaemonWorkspaces
  readonly buildId?: string
  readonly onSessionModeChange?: (sessionId: string, mode: string) => void
  readonly exposePtySessions?: (manager: PtySessionManager) => void
  readonly exposeSwarmToolHosts?: (hosts: { readonly backgroundCommands: BackgroundCommandManager; readonly lspManager: ReturnType<typeof loadConfiguredLsp> }) => void
  readonly skillRegistry?: SkillRegistry
  readonly managedPlugins?: ManagedPlugins
  readonly mcpManager?: MCPManager
  readonly declarativeForge?: DeclarativeToolForge
  readonly agentPresetRoster?: AgentPresetRoster
  readonly terminals?: TerminalRegistry
  readonly runHistory?: RunHistory
  readonly goalTokenLedger?: GoalTokenLedger
  readonly goalTokenOwner?: string
  readonly monitors?: TerminalMonitors
  readonly schedules?: ScheduleToolHost
  readonly modelInventory?: ModelInventoryHost
  readonly validateProviderSelection?: NativeSubagentHostOptions['validateProviderSelection']
}

const OVERFLOW_SUMMARY_MAX_TOKENS = 2_048
const parseBoolOpt = (v: unknown) => (typeof v === 'boolean' ? v : v === 'true' ? true : v === 'false' ? false : undefined)
const parseEnvMs = (raw: string | undefined, fallback: number | undefined): number | undefined => {
  const n = raw?.trim() ? Number(raw.trim()) : Number.NaN
  return Number.isFinite(n) ? (n > 0 ? Math.trunc(n) : undefined) : fallback
}

export const READ_STATE_RESET_NOTE = 'File read state was reset by this compaction: ReadFile a file again before editing or writing it, or the write is refused as unread.'

/** Mid-turn compaction clears the session's file read state; tell the model in the summary so the next write's refusal is not a surprise. */
export function withReadStateResetNote(messages: readonly ChatMessage[]): ChatMessage[] {
  return messages.map(m => {
    const marked = (m as unknown as Record<string, unknown>)[COMPACTION_SUMMARY_MARKER] === true
    if (!marked || m.role !== 'user' || typeof m.content !== 'string' || m.content.includes(READ_STATE_RESET_NOTE)) return m
    return { ...m, content: `${m.content}\n\n${READ_STATE_RESET_NOTE}` }
  })
}

/** Deferred tool loading is on by default; `deferred_tool_loading: false` or XERXES_DEFERRED_TOOL_LOADING=0/false/off/no opts out. */
export function deferredToolLoadingEnabled(settings: Readonly<Record<string, unknown>>, env: Readonly<Record<string, string | undefined>>): boolean {
  const cfg = settings.deferred_tool_loading ?? settings.deferredToolLoading
  return typeof cfg === 'boolean' ? cfg : !/^(0|false|off|no)$/i.test((env.XERXES_DEFERRED_TOOL_LOADING ?? '').trim())
}

export function createLearningServices(workspaceRoot: string, registry?: SkillRegistry) {
  const home = xerxesHome(), skillsDirectory = join(home, 'skills')
  const skills = new SkillBundleStore({ directory: skillsDirectory, ...(registry ? { registry } : {}) })
  const memory = new GovernedMemoryStore({ directory: join(home, 'governed-memory') })
  const resolveRepo = createRepoIdentityResolver(), lessons = new LessonStore({ memory, resolveRepo })
  const sharing = new LessonSharing({ memory, lessons, report: m => console.error(`lessons: ${m}`) })
  const store = new ReflectionProposalStore({ directory: join(home, 'reflection') })
  const projectSync = new ProjectSync({
    memoryDirectory: projectMemoryDirectoryFor, skillsDirectory, stateDirectory: join(home, 'project-sync'), sharing, resolveRepo,
    learnedSkills: async cwd => (await store.list(cwd)).filter(r => r.status === 'applied' && (r.proposal.kind === 'skill_create' || r.proposal.kind === 'skill_update')).map(r => r.proposal.target),
    trustSkill: (p, content) => recordTrustedSkillContent(p, content, { skillsDirectory }),
  })
  return { store, applier: createReflectionApplier({ skills, activeWorkspace: () => getActiveSession<{ cwd: string }>()?.cwd ?? workspaceRoot }), lessons, sharing, projectSync }
}

/** The runtime's single native computer-use host (one CuaDriver connection), shared with XERXES screen control. */
let runtimeComputerUseHost: MacOSComputerUseHost | undefined

export function prepareDaemonRuntimeState(
  config: DaemonConfig,
  projectDirectory: string | undefined,
  profileStore: ProfileStore,
  interactions: DaemonInteractionBoard | undefined,
  browserManager: BrowserManager | undefined,
  host: DaemonRuntimeHost,
  hooks: {
    readonly profileClients: ProfileClientBuilders
    readonly createSubagentHost: (opts: NativeSubagentHostOptions) => ReturnType<typeof createNativeSubagentHost>
    readonly registerGoals: (tools: ToolRegistry, findSession: (id: string | undefined) => DaemonSession | undefined) => void
    readonly createToolRegistry: (deferred: boolean) => ToolRegistry
    readonly createDurableBridge: () => ReturnType<typeof bridgeDurableTaskLifecycle>
    readonly getRuntime: () => InMemoryDaemonRuntime | undefined
  },
) {
  const home = xerxesHome(), runSafetyRegistry = new RunSafetyRegistry(), workspaceRoot = projectDirectory ?? config.projectDirectory
  const learning = host.learning ?? createLearningServices(workspaceRoot, host.skillRegistry)
  const lspManager = loadConfiguredLsp(home), lspSettingsStore = new LspSettingsStore(join(home, 'lsp.json')), pythonCompletion = createPythonCompletion(home)
  const hooksForWorkspace = workspaceShellHooks({ home, allowWorkspace: /^(1|true|yes|on)$/i.test(process.env.XERXES_ALLOW_WORKSPACE_CONFIG ?? ''), reportError: e => console.error(`hooks: ${e}`) })
  const transcriptStore = new DaemonTranscriptStore({ currentProjectDirectory: workspaceRoot, directory: join(home, 'sessions'), workspaceRoot: join(home, 'agents'), compressSnapshots: true, reclaimCoveredJournal: true })
  setTimeout(() => { void runStorageHygiene({ homeDir: home, loadedSessionIds: hooks.getRuntime()?.listSessions().map(s => s.id) ?? [] }).catch(() => undefined) }, 5_000).unref?.()
  const agentMemories = new Map<string, AgentMemory>(), memoryToolContext = memoryToolContextResolver(workspaceRoot)
  const memoryForProject = (root: string) => { const k = resolve(root); let m = agentMemories.get(k); if (!m) { m = new AgentMemory({ projectRoot: k }); agentMemories.set(k, m) } return m }
  const initialConnection = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() })
  const initialProfile = profileStore.active(), reflection = process.env.XERXES_REFLECTION?.trim() || config.runtime.reflection || 'all'
  const reflectionChosen = Boolean(process.env.XERXES_REFLECTION?.trim() || config.runtime.reflection)
  if (reflection !== 'goals' && reflection !== 'all' && reflection !== 'off') throw new ConfigurationError('reflection', 'runtime.reflection / XERXES_REFLECTION must be goals, all or off')
  const savedCompactionThreshold = readCompactionSetting(compactionSettingsPath(home)), responsesFlag = parseBoolOpt(config.runtime.responses_api)
  const initialSettings: Record<string, unknown> = {
    provider_profile: initialProfile && initialConnection && profileAcceptsModel(initialProfile, initialConnection.model) && !(config.runtime.provider || config.runtime.base_url || config.runtime.api_key) ? initialProfile.name : undefined,
    ...config.runtime, ...(savedCompactionThreshold === undefined ? {} : { auto_compact_threshold: savedCompactionThreshold }), reflection,
    ...(initialConnection ? {
      model: initialConnection.model, permission_mode: initialConnection.permissionMode,
      ...(initialConnection.apiKey ? { api_key: initialConnection.apiKey } : {}), ...(initialConnection.baseUrl ? { base_url: initialConnection.baseUrl } : {}),
      ...(initialConnection.provider ? { provider: initialConnection.provider } : {}), ...(initialConnection.maxTokens === undefined ? {} : { max_tokens: initialConnection.maxTokens }),
      ...(initialConnection.temperature === undefined ? {} : { temperature: initialConnection.temperature }), ...(initialConnection.topK === undefined ? {} : { top_k: initialConnection.topK }),
      ...(initialConnection.topP === undefined ? {} : { top_p: initialConnection.topP }), ...(responsesFlag === undefined ? {} : { responses_api: responsesFlag }),
    } : {}),
  }
  const auditEmitter = process.env.XERXES_AUDIT?.trim() ? new AuditEmitter({ collector: new JSONLSinkCollector(join(home, 'audit', 'events.jsonl')) }) : undefined
  const subagentEvents = new DaemonSubagentEventBus(), backgroundCommands = new BackgroundCommandManager(new ProcessRegistry(), host.terminals)
  const ptySessions = new PtySessionManager({ ...(host.terminals === undefined ? {} : { terminals: host.terminals }), workspaceRoot, activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd })
  host.exposePtySessions?.(ptySessions); host.exposeSwarmToolHosts?.({ backgroundCommands, lspManager })
  const processLifecycle = {
    disposeAll: async () => { await Promise.all([backgroundCommands.disposeAll(), ptySessions.disposeAll()]) },
    disposeOwner: async (owner: string) => { await Promise.all([backgroundCommands.disposeOwner(owner), ptySessions.disposeOwner(owner)]) },
  }
  const subagentHosts = new Map<string, ReturnType<typeof createNativeSubagentHost>>(), boundaryRegistry = new BoundaryRegistry()
  const privateWait = interactions && new PrivateWait({
    running: chat => [...subagentHosts.values()].flatMap(h => h.privateWork(chat)),
    finished: ids => Promise.all([...subagentHosts.values()].map(h => { const own = ids.filter(id => h.manager.listTasks().some(t => t.id === id)); return own.length ? h.managerPort.wait(own, 86_400_000) : undefined })),
    ask: (chat, question, signal) => interactions.ask(chat, { ...question, withdrawable: true }, signal),
    lend: (chat, files) => { const session = findSession(chat); if (session) boundaryRegistry.boundaryFor(session.cwd, liveRuntime)?.lend(files, chatAgent(chat)) },
    stop: id => { for (const h of subagentHosts.values()) if (h.manager.cancel(id)) return },
    turnOf: chat => findSession(chat)?.activeTurnId,
    reportError: error => console.error(`Offering a choice about a private step failed: ${errorMessage(error)}`),
  })
  // The settings in force now. A chat still at work under older ones must not put those back for the others in its folder.
  let liveRuntime: Record<string, unknown> = { ...config.runtime }
  const promptSnapshots = new SessionPromptSnapshots(), computerUseHost = new MacOSComputerUseHost()
  const screenConsent = new ComputerUseConsentStore(join(home, SCREEN_CONTROL_FILE))
  const computerUseGate = new ComputerUseGate(() => screenConsent.read())
  runtimeComputerUseHost = computerUseHost
  let activeToolCount = 0
  const findSession = (id: string | undefined) => (id ? hooks.getRuntime()?.listSessions().find(s => s.id === id) : undefined)
  const deferredEnabled = (s: Readonly<Record<string, unknown>>) => deferredToolLoadingEnabled(s, process.env)
  const createWorkspaceRunner = (settings: Readonly<Record<string, unknown>>, wsRoot: string, resources: WorkspaceResources) => {
    let subagentHost = subagentHosts.get(wsRoot)
    const mergedRuntime = { ...config.runtime, ...settings }
    const activeProfile = profileStore.active()
    const nativeConnection = runtimeConnection({ ...config, runtime: mergedRuntime }, activeProfile, { claudeCodeChosen: profileStore.activeIsExplicit() })
    if (!nativeConnection && !host.remoteProviderBindings) { subagentHost?.invalidateAll(); activeToolCount = 0; return undefined }
    const connection = nativeConnection ?? { model: '', permissionMode: runtimePermissionMode(mergedRuntime.permission_mode) ?? DEFAULT_PERMISSION_MODE }
    const globalResponsesApi = parseBoolOpt(settings.responses_api) ?? parseBoolOpt(config.runtime.responses_api) ?? false
    const maxOutputTokens = (c: string) => resolvedProfileMaxOutputTokens(profileStore.active(), c)
    const providerRouteFor = (profile: ProviderProfile, model: string, kind: 'turn' | 'route') => ({
      llm: hooks.profileClients[kind](profile, model, globalResponsesApi),
      createLlmForModel: (c: string) => hooks.profileClients.fallback(profile, c, globalResponsesApi),
      providerOverrides: { provider: profile.provider, base_url: profile.base_url },
      contextLimit: (c: string) => resolvedProfileContextLimit(profile, c), maxOutputTokens: (c: string) => resolvedProfileMaxOutputTokens(profile, c),
      // Read per turn, not at daemon start: the thinking picker saves its choice to this profile.
      thinkingDefaults: thinkingDefaults(mergedRuntime, profile),
    })
    const activeWorkspace = () => getActiveSession<{ cwd: string }>()?.cwd ?? wsRoot
    const tools = hooks.createToolRegistry(deferredEnabled(mergedRuntime))
    if (host.managedPlugins) {
      host.managedPlugins.registerTools(tools); registerPluginManageTool(tools, host.managedPlugins, activeWorkspace)
      host.managedPlugins.project.registerTools(tools, wsRoot)
      void host.managedPlugins.project.refresh(wsRoot).catch(e => console.error(`Project plugins in ${wsRoot} were not loaded: ${errorMessage(e)}`))
    }
    const computerUseTool = computerUseHost.toolOptions(mergedRuntime)
    if (host.monitors) registerMonitorTools(tools, host.monitors)
    const mcpTools = resources.mcpManager ? registerMcpTools(tools, resources.mcpManager) : []
    if (host.googleRequest && !localOnlyActive()) registerGoogleTools(tools, host.googleRequest)
    registerConfiguredLspTool(tools, lspManager, activeWorkspace)
    if (host.schedules) registerScheduleTools(tools, host.schedules)
    const extraTools = parseExtraTools(mergedRuntime, process.env), mediaTools = localOnlyActive() ? undefined : mediaToolsFromEnv(process.env)
    const corePaths = registerCoreTools(tools, {
      ...extraToolOptions(extraTools), ...(mediaTools === undefined ? {} : { mediaTools }), ...(host.modelInventory ? { modelInventory: host.modelInventory } : {}),
      workspaceRoot: wsRoot, activeWorkspaceRoot: () => getActiveSession<{ cwd: string }>()?.cwd, readOnlyRoots: [join(home, 'tool-results')],
      backgroundCommands, ptySessions, ...(localOnlyActive() ? { includeWebTools: false } : { generateImageTool: generateImageToolOptions(wsRoot) }),
      ...(host.terminals === undefined ? {} : { terminals: host.terminals }),
      ...(host.monitors ? { completionWatch: (o: string, tid: string) => host.monitors!.start(o, { terminalId: tid, trigger: 'completion', durationMs: 86_400_000, maxEvents: 1, reaction: { maxReactions: 1 } }) } : {}),
      ...(computerUseTool === undefined ? {} : { computerUseTool: { ...computerUseTool, gate: computerUseGate } }),
      agentMemoryTools: {
        resolveMemory: ctx => memoryForProject(typeof ctx.metadata.project_root === 'string' ? ctx.metadata.project_root : wsRoot),
        resolveSelfMemory: ctx => getAgentSelfMemory(ctx.agentId ?? 'default', typeof ctx.metadata.project_root === 'string' ? ctx.metadata.project_root : wsRoot),
      },
      ...(extraTools.has('memory') ? { memoryTools: { resolveContext: memoryToolContext.resolve } } : {}),
    })
    const googleSearch = localOnlyActive() ? undefined : googleSearchFromEnv(process.env)
    if (googleSearch) registerGoogleSearchTool(tools, googleSearch)
    registerClaudeNotebookTools(tools, corePaths)
    if (host.declarativeForge) registerCreatorForgeTool(tools, host.declarativeForge)
    if (resources.agentPresetRoster) registerAgentPresetTools(tools, resources.agentPresetRoster, { onChanged: () => { hooks.getRuntime()?.reload({}) } })
    if (browserManager) registerBrowserManagerTools(tools, browserManager)
    if (interactions) {
      tools.replace({ type: 'function', function: { name: 'AskUserQuestionTool', description: `${ASK_USER_POLICY} The turn blocks until they answer.`, parameters: { type: 'object', properties: { question: { type: 'string', description: 'Question shown to the user.' }, options: ASK_USER_OPTIONS_SCHEMA }, required: ['question'] } } }, () => { throw new Error('AskUserQuestionTool requires a daemon interaction board') })
    }
    if (resources.skillRegistry) { registerClaudeSkillTool(tools, resources.skillRegistry, 'default', activeWorkspace); registerSkillCatalogTools(tools, resources.skillRegistry) }
    hooks.registerGoals(tools, findSession)
    registerReflectionTools(tools, { store: learning.store, applier: learning.applier, activeWorkspace })
    registerLessonTools(tools, {
      store: () => learning.lessons, activeWorkspace,
      resolveToolCall: (sid, tcid) => {
        const execs = findSession(sid)?.toolExecutions ?? []
        const row = (tcid ? findGoalEvidenceExecution(execs, tcid) : findLatestGoalEvidenceExecution(execs)) as Record<string, unknown> | undefined
        if (!row) return undefined
        const id = String(row.toolCallId ?? row.tool_call_id ?? ''), res = typeof row.result === 'string' ? row.result : ''
        return { id, name: String(row.name ?? ''), ok: successfulGoalEvidence(row, id), summary: res.length > MAX_LESSON_EVIDENCE_SUMMARY ? `${res.slice(0, MAX_LESSON_EVIDENCE_SUMMARY)}… [${res.length} chars]` : res }
      },
    })
    registerSessionSearchTool(tools, archiveSessionSearchPort({ liveMessages: sid => findSession(sid)?.messages, archivePath: sid => { try { return precompactArchivePath(transcriptStore.pathFor(sid)) } catch { return undefined } } }))
    registerInteractionModeTool(tools, {
      async setMode({ context, mode }) {
        const rt = hooks.getRuntime(), session = findSession(context.sessionId)
        if (!rt || !session) throw new Error('SetInteractionModeTool requires an active daemon session')
        const changed = await rt.setSessionMode(session.sessionKey, mode)
        if (!changed) throw new Error('SetInteractionModeTool could not update the active daemon session')
        return { mode, planMode: changed.planMode, contextDeltaRecorded: true }
      },
    })
    const agentDefinitions = loadAgentDefinitions({ cwd: wsRoot })
    addMcpToolsToBuiltinAgents(agentDefinitions, mcpTools); addLspToolToBuiltinAgents(agentDefinitions, lspManager)
    if (host.modelInventory) addModelInventoryToBuiltinAgents(agentDefinitions)
    addLearningToolsToBuiltinAgents(agentDefinitions, MODEL_FACING_LEARNING_TOOLS)
    addPluginToolsToBuiltinAgents(agentDefinitions, { manage: host.managedPlugins !== undefined })
    const daemonProviderNetwork = parseProviderNetworkConfig(mergedRuntime), daemonMaxNetworkRetries = daemonProviderNetwork.maxNetworkRetries ?? defaultMaxNetworkRetries(connection.baseUrl)
    const accountOptions = profileSessionOptions({ ...(connection.oauthAccountId ? { oauth_account_id: connection.oauthAccountId } : {}), ...(connection.isolatedAuth ? { isolated_auth: true } : {}) })
    const baseClientSpec = { ...(connection.apiKey ? { api_key: connection.apiKey } : {}), ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}), ...(connection.provider ? { provider: connection.provider } : {}), ...(connection.responsesApi ? { responses_api: true } : {}) }
    const llm = nativeConnection ? createLlmClient(connection.model, baseClientSpec, { ...accountOptions, connectTimeoutMs: daemonProviderNetwork.connectTimeoutMs }) : { async *stream(): AsyncGenerator<never> { throw new Error('Configure a remote provider or authorize a local provider connection before starting a turn') } }
    const fallbackModel = process.env.XERXES_FALLBACK_MODEL?.trim() || (typeof mergedRuntime.fallback_model === 'string' ? mergedRuntime.fallback_model.trim() : '') || undefined
    const hasGlobalOverride = Boolean(config.runtime.provider || config.runtime.base_url || config.runtime.api_key)
    const sessionDataTrust = (s: DaemonSession) => deriveDataTrust(((s.metadata.provider_profile || !hasGlobalOverride) ? sessionProvider(profileStore, s, s.model || connection.model) : undefined) ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined))
    // A chat on a local model while a cloud model leads, or advises, was promised to stay here: no helper of it runs in the cloud.
    const staysLocal = (s: DaemonSession): boolean => sessionDataTrust(s) === 'local'
      && (advisorRegistered || deriveDataTrust((hasGlobalOverride ? undefined : profileStore.active()) ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)) === 'cloud')
    const requireSource = (id: string) => { const s = findSession(id); if (!s) throw new Error('Subagent source session is unavailable; reopen the parent chat'); return s }
    const subagentOptions: NativeSubagentHostOptions = {
      ...(computerUseTool && interactions ? { childComputerBroker: (parent, child) => interactions.childComputerBroker(parent, child, computerUseGate) } : {}),
      autoCompactThreshold: optionalCompactionThreshold(settings.auto_compact_threshold) ?? DEFAULT_AUTO_COMPACT_THRESHOLD,
      ...(connection.reasoningEffort ? { reasoningEffort: connection.reasoningEffort } : {}), ...(resources.skillRegistry ? { skillRegistry: resources.skillRegistry } : {}),
      ...(host.remoteProviderBindings ? { resolveSourceClient: (id, m, p) => host.remoteProviderBindings!.sourceClient(requireSource(id), m, p) } : {}),
      resolveSourceProvider: (id, m) => { const s = requireSource(id); return !s.metadata.provider_profile && hasGlobalOverride ? undefined : agentProvider(profileStore, s, m)?.name },
      resolveSourceWorkspace: id => requireSource(id).cwd, dataBoundaryFor: r => boundaryRegistry.boundaryFor(r, liveRuntime),
      trustOfProfile: p => deriveDataTrust((p ? profileStore.get(p) : undefined) ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)),
      sourceTrust: id => { const s = findSession(id); return s ? sessionDataTrust(s) : 'cloud' }, staysLocal: id => { const s = findSession(id); return s !== undefined && staysLocal(s) }, runSafetyFor: (id, f) => runSafetyRegistry.forSession(id, f),
      restoreModelCallScopes: snap => restoreRecoveredModelCallScopes(snap.modelCallBindings, snap.sourceAgentId, { readSession: findSession, ledger: host.goalTokenLedger, ownerId: host.goalTokenOwner }),
      worktreeForWorkspace: nativeSubagentWorktrees,
      validateInheritedSelection: nativeConnection ? inheritedSelectionValidator(connection) : async () => { throw new Error('Configure a remote provider or authorize a local provider connection before delegating work') },
      ...(host.validateProviderSelection ? { validateProviderSelection: host.validateProviderSelection } : {}),
      promptProfileFor: m => parsePromptProfileConfig(mergedRuntime, process.env, undefined, childPromptRoute(profileStore, m)),
      resolveProviderProfile: agentProviderResolver(profileStore, undefined, systemEngineRecoveryFor(config.runtime, process.env)), resolveProviderRoute: agentProviderRouteResolver(profileStore),
      ...(nativeConnection ? { inheritedProviderRoute: providerRouteIdentity(connection.model, connection) } : {}),
      ...(host.runHistory ? { runHistory: host.runHistory } : {}), agentDefinitions, contextLimit: m => resolvedProfileContextLimit(profileStore.active(), m),
      cwd: wsRoot, durableTaskBridge: hooks.createDurableBridge(), eventBus: subagentEvents,
      ...(resources.skillRegistry?.markdownIndex() ? { skills: resources.skillRegistry.markdownIndex() } : {}), llm,
      ...(connection.maxTokens === undefined ? {} : { maxTokens: connection.maxTokens }), maxOutputTokens, model: connection.model, permissionMode: connection.permissionMode,
      ...samplingParams(connection), toolExecutor: tools, tools: tools.definitions(), currentTools: () => tools.definitions(), transcriptStore, disposeProcessOwner: processLifecycle.disposeOwner,
    }
    if (subagentHost) subagentHost.reconfigure(subagentOptions)
    else { subagentHost = hooks.createSubagentHost(subagentOptions); subagentHosts.set(wsRoot, subagentHost) }
    registerClaudeAgentTools(tools, {
      availableAgents: bootstrapSubagentsForAgent(agentDefinitions),
      intelligence: new AgentSettingsStore(join(home, 'daemon', 'agent-settings.sqlite')).read().settings ?? parseAgentIntelligenceConfig(config.runtime.agent_intelligence),
      ...(privateWait ? { privateWait } : {}), backgroundAgents: subagentHost.turnCoordinator, manager: subagentHost.managerPort, workflowPreflight: workflowPreflightPorts(profileStore, wsRoot),
      estimateCostUsd: (model, usage, providerProfile) => {
        const profile = providerProfile ? profileStore.get(providerProfile) : undefined, rep = profile?.model_capabilities?.[model]?.cost
        return calcCost(model, usage.input, usage.output, {
          ...(profile ? { provider: profile.provider, baseUrl: profile.base_url } : {}),
          ...(rep ? { reported: { ...(rep.input === undefined ? {} : { input: rep.input }), ...(rep.output === undefined ? {} : { output: rep.output }), ...(rep.cache_read === undefined ? {} : { cacheRead: rep.cache_read }), ...(rep.cache_write === undefined ? {} : { cacheWrite: rep.cache_write }) } } : {}),
          ...(usage.cacheRead ? { cacheReadTokens: usage.cacheRead } : {}), ...(usage.cacheWrite ? { cacheWriteTokens: usage.cacheWrite } : {}),
        })
      },
    })
    // A cloud advisor is an escalation, so the person is asked first
    // (escalation.ask_before_cloud), in the same question card as AskUserQuestion.
    const advisorRegistered = registerConfiguredAdvisor(tools, {
      runtime: mergedRuntime, profiles: profileStore, workspaceRoot: wsRoot,
      ...(interactions ? {
        approveOutbound: outboundApprovalPort((sid, q, sig) => interactions.ask(sid, q, sig)),
        approveEscalation: escalationApprovalPort((sid, q, sig) => interactions.ask(sid, q, sig)),
      } : {}),
      reportError: m => console.error(m),
    })
    registerClaudeWorkflowTools(tools, {
      ...(agentDefinitions.size ? { agentDefinitions: [...agentDefinitions.values()] } : {}), ...(resources.skillRegistry ? { skillRegistry: resources.skillRegistry } : {}),
      planGenerator: {
        generate: (request, signal) => {
          const active = getActiveSession<DaemonSession>(), model = active?.model || connection.model
          const localClient = active ? host.remoteProviderBindings?.client(active, model) : undefined
          const profile = !localClient && active && (active.metadata.provider_profile || !hasGlobalOverride) ? sessionProvider(profileStore, active, model) : undefined
          return createLlmPlanGenerator(localClient ?? (profile ? hooks.profileClients.planner(profile, model, globalResponsesApi) : llm), { model }).generate(request, signal)
        },
      },
      hybridPlacement: createHybridPlacement({ runtime: () => mergedRuntime, cwd: () => getActiveSession<DaemonSession>()?.cwd ?? wsRoot, profiles: profileStore }),
      subagentManager: subagentHost.managerPort,
    })
    activeToolCount = tools.definitionsForTranscript([]).length
    const defaultProfile = activeProfile?.provider === connection.provider && activeProfile?.base_url === connection.baseUrl ? activeProfile : undefined
    const projectRootFor = (s: DaemonSession) => (s.metadata.session_kind === 'subagent' && typeof s.metadata.project_root === 'string' && s.metadata.project_root.trim() ? s.metadata.project_root : s.cwd)
    return new AgentTurnRunner({
      lessonsForTurn: async (s, userText, sig) => {
        sig.throwIfAborted(); if (!userText.trim()) return ''
        await learning.sharing.syncBeforeTurn(s.cwd, sig)
        const lessons = await learning.lessons.recall(userText, s.cwd, { limit: 30 })
        sig.throwIfAborted()
        return renderApprovedLessonsForTurn(lessons, { inContext: lessonIdsInContext(s.messages) })
      },
      ...(host.reflection ? { reflection: host.reflection } : {}),
      reflectionMode: s => reflectionModeFor({ configured: hooks.getRuntime()?.status().reflection ?? settings.reflection, chosen: reflectionChosen, trust: () => { if (!s) return 'cloud'; try { return sessionDataTrust(s) } catch { return 'cloud' } } }),
      promptSnapshots, ...(host.managedPlugins ? { beforeTurn: s => host.managedPlugins!.project.whenReady(s.cwd || wsRoot) } : {}),
      ...(host.remoteProviderBindings ? { remoteProviderBindings: host.remoteProviderBindings } : {}),
      accountFailover: createAccountFailover({ profiles: profileStore, settings: () => parseFailoverSettings(mergedRuntime) }),
      resolveSessionProvider: (s, m) => {
        const p = !s.metadata.provider_profile && hasGlobalOverride ? undefined : sessionProvider(profileStore, s, m)
        return p ? providerRouteFor(p, m, 'turn') : { llm, contextLimit: candidate => resolvedProfileContextLimit(defaultProfile, candidate) }
      },
      providerOverrides: { ...(connection.provider ? { provider: connection.provider } : {}), ...(connection.baseUrl ? { base_url: connection.baseUrl } : {}) },
      agentDefinitions, agentMemory: s => memoryForProject(projectRootFor(s)), agentSelfMemory: s => getAgentSelfMemory(s.agentId, projectRootFor(s)),
      bootstrapSystemPrompt: ({ agentId, session, model, tools: rt, privateWorkspace }) => bootstrap({ cwd: session.cwd, documentFolder: !isCodeProjectFolder(session.cwd), ...(privateWorkspace ? NO_PROJECT_CONTEXT : {}), ...(resources.skillRegistry?.markdownIndex() ? { skills: resources.skillRegistry.markdownIndex() } : {}), model, subagents: bootstrapSubagentsForAgent(agentDefinitions, agentId), ...(rt === undefined ? {} : { tools: rt }) }).then(r => r.systemPrompt),
      llm, hookRunnerForSession: s => hooksForWorkspace(s.cwd), runSafetyForSession: (s, f) => runSafetyRegistry.forSession(s.id, f),
      recoverEngineFor: systemEngineRecoveryFor(config.runtime, process.env), replyBudgetFor: c => resolveReplyBudget(mergedRuntime, c),
      autoReviewFor: () => parseAutoReviewConfig((mergedRuntime as Record<string, unknown>).auto_review),
      dataBoundaryForSession: createSessionBoundaryFactory<DaemonSession>({ runtime: () => liveRuntime, trustOf: sessionDataTrust, registry: boundaryRegistry }),
      maxNetworkRetries: daemonMaxNetworkRetries,
      promptProfileForSession: (s, turn) => nativeHarnessMode(s, {
        profiles: profileStore, defaultModel: connection.model, hasGlobalOverride, runtime: mergedRuntime, env: process.env, turn,
      }),
      resultChecksForSession: () => parseChecksConfig(mergedRuntime, process.env),
      outboundGateForSession: createOutboundGateFactory<DaemonSession>({
        runtime: () => mergedRuntime,
        routeOf: (s, m) => { const p = (s.metadata.provider_profile || !hasGlobalOverride) ? sessionProvider(profileStore, s, m) : undefined; return { trust: deriveDataTrust(p ?? (connection.baseUrl ? { base_url: connection.baseUrl } : undefined)), provider: p?.name ?? connection.provider ?? 'provider' } },
        ...(interactions ? { approve: outboundApprovalPort((sid, q, sig) => interactions.ask(sid, q, sig)) } : {}),
      }),
      routeForSession: createTurnRouter<DaemonSession>({ runtime: () => mergedRuntime, profiles: profileStore, boundaryMode: s => parseDataBoundaryConfig(mergedRuntime, process.env, { root: s.cwd }).mode, buildProvider: (p, m) => providerRouteFor(p, m, 'route') }),
      escalationForSession: createEscalationFactory<DaemonSession>({ runtime: () => mergedRuntime, boundaryMode: s => parseDataBoundaryConfig(mergedRuntime, process.env, { root: s.cwd }).mode, touchesPrivate: s => readPrivateFolder(boundaryRegistry.boundaryFor(s.cwd, liveRuntime), s.id), advisorAvailable: () => advisorRegistered, defaultMode: s => defaultEscalationMode({ runtime: mergedRuntime, env: process.env, model: s.model || connection.model, local: () => sessionDataTrust(s) === 'local' }) }),
      ...(advisorRegistered ? { consultAdvisor: (s, req, sig) => tools.execute({ id: `escalation-advisor-${crypto.randomUUID()}`, type: 'function', function: { name: 'AskAdvisor', arguments: { question: req.question, context: req.context, kind: 'answer' } } }, { agentId: s.agentId, metadata: s.metadata, sessionId: s.id }, sig) } : {}),
      ...(fallbackModel === undefined ? {} : { fallbackModel, createLlmForModel: c => createLlmClient(c, baseClientSpec, accountOptions) }),
      ...(connection.maxTokens === undefined ? {} : { maxTokens: connection.maxTokens }),
      maxTokensProvider: (m, s) => { const v = (hooks.getRuntime()?.settings() ?? settings).max_tokens ?? (s.metadata.provider_profile ? sessionProvider(profileStore, s, m) : profileStore.active())?.sampling.max_tokens; return typeof v === 'number' ? v : undefined },
      maxOutputTokens, model: connection.model, permissionMode: connection.permissionMode,
      ...(connection.reasoningEffort === undefined ? {} : { reasoningEffort: connection.reasoningEffort }), subagentCoordinator: subagentHost.turnCoordinator,
      delegationModels: s => renderDelegationModels(localOnlyActive() || staysLocal(s) ? profileStore.list().filter(p => isLocalUrl(p.base_url ?? '')) : profileStore.list(), typeof s.metadata.provider_profile === 'string' ? canonicalProfileName(s.metadata.provider_profile) : profileStore.active()?.name),
      subagentEvents, ...samplingParams(connection),
      ...(connection.thinking === undefined ? {} : { thinking: connection.thinking }), ...(connection.thinkingBudget === undefined ? {} : { thinkingBudget: connection.thinkingBudget }),
      tools: tools.definitions(), toolExecutor: tools, toolRegistry: tools, toolCapabilities: (n, a, args) => tools.capabilities(n, a, args), toolResultDirectory: join(home, 'tool-results'),
      editDiagnostics: process.env.XERXES_EDIT_DIAGNOSTICS?.trim() !== '0', createEditFeedback: cwd => new EditFeedback(cwd, undefined, lspManager.configured ? lspManager.forWorkspace(cwd) : undefined),
      ...(auditEmitter ? { auditEmitter } : {}), autoCompactThreshold: () => optionalCompactionThreshold(hooks.getRuntime()?.status().auto_compact_threshold) ?? DEFAULT_AUTO_COMPACT_THRESHOLD,
      reduceContext: async (messages, signal, session, target) => {
        // A routed turn or fallback may deliberately differ from the session's saved provider.
        const { model, contextLimit: ctxWin, maxOutputTokens: overflowOut } = target
        const hookRunner = hooksForWorkspace(session.cwd || wsRoot)
        if (hookRunner.hasHooks('on_compact')) await hookRunner.run('on_compact', { message_count: messages.length, model, trigger: 'context_overflow' })
        const priced = messages as unknown as Readonly<Record<string, unknown>>[], before = estimateContextTokens(priced, { model })
        const [overflowTokens = OVERFLOW_SUMMARY_MAX_TOKENS] = compactionSummaryBudgets(ctxWin, { midTurn: true, ...(overflowOut === undefined ? {} : { maxOutputTokens: overflowOut }) })
        const toolOverhead = ctxWin ? estimateContextTokens([], { model, toolSchemas: tools.definitions() as unknown as readonly Readonly<Record<string, unknown>>[] }) : 0
        const midTurnBudget = ctxWin ? Math.max(4096, Math.floor((ctxWin - overflowTokens - Math.min(toolOverhead, Math.floor(ctxWin * 0.35))) / (session ? contextCalibrationRatio(session.metadata, model) : 1))) : undefined
        const outcome = await compactMessagesIfNeeded({
          model, completion: compactionCompletionPort(target.llm, model, undefined, signal, target.provider),
          summaryBudgets: [overflowTokens], messages: priced, reason: 'mid-turn-auto-compact', deterministicFallback: true,
          ...(midTurnBudget ? { maxContextTokens: midTurnBudget } : {}), ...(session ? { archivePath: precompactArchivePath(transcriptStore.pathFor(session.id)) } : {}),
        })
        if (!outcome.compacted) {
          if (outcome.reason === 'unchanged' || outcome.reason === 'below-threshold') return { messages, tokensFreed: 0, nothingToCompact: true }
          const reason = outcome.error ?? `Compaction ${outcome.reason}; history retained`
          if (session) session.metadata.last_compaction_failure = { reason, at: new Date().toISOString() }
          throw new Error(`Automatic context compaction failed: ${reason}. Original conversation retained.`)
        }
        signal?.throwIfAborted()
        if (session) { recordCompaction(session.metadata, outcome.stamp); fileStateTracker.clearSession(session.id); session.metadata[FILE_READS_METADATA_KEY] = []; delete session.metadata[CONTEXT_CALIBRATION_METADATA_KEY] }
        const reduced = session ? withReadStateResetNote(outcome.messages as unknown as ChatMessage[]) : outcome.messages as unknown as ChatMessage[]
        return { messages: reduced, tokensFreed: Math.max(0, before - estimateContextTokens(reduced as unknown as Readonly<Record<string, unknown>>[], { model })), tokensBefore: outcome.stamp.tokens_before, tokensAfter: outcome.stamp.tokens_after }
      },
      ...(interactions ? { interactions } : {}),
      ...(computerUseTool === undefined ? {} : { computerUseGate }),
    })
  }
  setRunBoundary(cwd => { const boundary = boundaryRegistry.boundaryFor(cwd, liveRuntime); return boundary && boundaryPermissionPort(boundary, () => 'cloud') })
  const runnerFactory = (settings: Readonly<Record<string, unknown>>) => (liveRuntime = { ...config.runtime, ...settings }, host.workspaces)
    ? new WorkspaceTurnRunner(host.workspaces, (cwd, res) => createWorkspaceRunner(settings, cwd, res))
    : createWorkspaceRunner(settings, workspaceRoot, { skillRegistry: host.skillRegistry ?? new SkillRegistry(), mcpManager: host.mcpManager ?? new MCPManager(), agentPresetRoster: host.agentPresetRoster ?? new AgentPresetRoster({ projectDirectory: workspaceRoot }) })
  return {
    home, workspaceRoot, initialSettings, transcriptStore, lspManager, lspSettingsStore, pythonCompletion,
    hooksForWorkspace, processLifecycle, subagentHosts, memoryToolContext, computerUseHost, auditEmitter, runnerFactory,
    getActiveToolCount: () => activeToolCount, lspSettings: () => lspSettingsView(lspSettingsStore.read()),
    saveLspSettings: (r: unknown, s?: AbortSignal) => saveLspSettings(lspManager, lspSettingsStore, r, s),
    completeCode: (cwd: string, r: Parameters<typeof pythonCompletion.complete>[1], s?: AbortSignal) => pythonCompletion.complete(cwd, r, s),
    formatCode: (cwd: string, r: Parameters<typeof ruffFormat>[1], s?: AbortSignal) => ruffFormat(cwd, r, s),
    findGoalEvidenceExecution, findLatestGoalEvidenceExecution,
  }
}

/** Rotated under the global daemon lease. Only a short-lived, single-use
 * project-bound proof goes over the owner socket. */
export function desktopPersonalization(home: string) {
  const path = join(home, 'daemon', 'desktop-personal.key')
  const temporary = `${path}.${crypto.randomUUID()}`
  const key = randomBytes(32)
  const used = new Map<string, number>()
  try {
    writeFileSync(temporary, key, { flag: 'wx', mode: 0o600 })
    renameSync(temporary, path)
  } catch {
    try { rmSync(temporary, { force: true }) } catch { console.error('Could not remove temporary Desktop key') }
    return undefined
  }
  return {
    store: new PersonalizationStore(home),
    authenticate(proof: unknown, project: string) {
      if (typeof proof !== 'string' || !/^\d{13}:[a-f0-9]{32}:[a-f0-9]{64}$/.test(proof)) return false
      const now = Date.now(), time = Number(proof.slice(0, 13)), nonce = proof.slice(0, 46)
      if (Math.abs(now - time) > 30_000 || used.has(nonce)) return false
      const expected = createHmac('sha256', key).update(`${nonce}:${project}`).digest()
      if (!timingSafeEqual(expected, Buffer.from(proof.slice(47), 'hex'))) return false
      for (const [id, expiry] of used) if (expiry < now) used.delete(id)
      used.set(nonce, time + 30_000)
      return true
    },
    close() {
      key.fill(0)
      try { rmSync(path, { force: true }) } catch { console.error('Could not remove expired Desktop key') }
    },
  }
}

export async function runDaemonProcess(
  config: DaemonConfig,
  projectDirectory: string | undefined,
  socketPath: string,
  pidPath: string | undefined,
  entryDir: string,
  entryFile: string,
  buildRuntime: (config: DaemonConfig, projectDirectory: string | undefined, profileStore: ProfileStore, interactions?: DaemonInteractionBoard, browserManager?: BrowserManager, host?: DaemonRuntimeHost) => InMemoryDaemonRuntime,
  wireModeChange: (daemon: DaemonServer) => (sessionId: string) => void,
  swarmWorkerClient: ProfileClientBuilders['swarmWorker'],
): Promise<void> {
  // Fail closed before acquiring a daemon lease or opening resources if websocket settings are invalid.
  websocketOptions(config)
  const leasePath = join(xerxesHome(), 'daemon', 'owners', `${createHash('sha256').update(socketPath).digest('hex')}.json`)
  const claim = { ownerKey: socketPath }
  if (!acquireCronLease(leasePath, claim).held) return
  let personalization: ReturnType<typeof desktopPersonalization>
  try {
    const home = xerxesHome(), remoteProviderBindings = new RemoteProviderBindings(), profileStore = new ProfileStore()
    void provideSkillCommand({ home, env: process.env, platform: process.platform, bun: process.execPath, entry: resolve(entryDir, entryFile) })
      .catch(e => console.error(`The xerxes skill command is not available to skills: ${errorMessage(e)}`))
    const interactions = createProductionInteractionBoard({ onApprovalStoreError: e => console.error(`Could not persist approval decision: ${errorMessage(e)}`) })
    const browserManager = new BrowserManager()
    const workspaces = new DaemonWorkspaces({
      ...mcpHostOptions(projectDirectory ?? config.projectDirectory),
      ...(socketPath === daemonPaths(projectDirectory).socketPath && !process.env.XERXES_DAEMON_SOCKET ? { beforeOpen: assertLegacyDaemonReleased } : {}),
    })
    const { mcpManager, skillRegistry, agentPresetRoster } = await workspaces.get(projectDirectory ?? config.projectDirectory)
    const managedPlugins = new ManagedPlugins(join(home, 'managed-plugins.json'))
    try {
      await managedPlugins.load()
      for (const e of managedPlugins.inventory()) if (e.loadError) console.error(`Managed plugin ${e.name} (${e.module}) was not loaded: ${e.loadError}`)
    } catch (e) { console.error(`Managed plugins were not loaded: ${errorMessage(e)}`) }
    const declarativeForge = new DeclarativeToolForge(), runHistory = new RunHistory(join(home, 'runs', 'history.sqlite'))
    const goalTokenLedger = new GoalTokenLedger(join(home, 'runs', 'goal-tokens.sqlite')), goalTokenOwner = crypto.randomUUID()
    openModelUsageLedger(join(home, 'usage', 'model-usage.sqlite'))
    const reactionMailbox = new ReactionMailbox(join(home, 'runs', 'reactions.sqlite')), monitorWebhookHub = daemonMonitorWebhookHub(config, process.env)
    const terminals = new TerminalRegistry({ runHistory })
    let announceMonitorEvent: ConstructorParameters<typeof TerminalMonitors>[2], announceModeChange: ((sid: string) => void) | undefined
    let ptySessions: PtySessionManager | undefined, sharedBackgroundCommands: BackgroundCommandManager | undefined, sharedLspManager: ReturnType<typeof loadConfiguredLsp> | undefined
    const learning = createLearningServices(projectDirectory ?? config.projectDirectory, skillRegistry)
    const resolveMonitorWorkspace = (owner: string, label: string): string => {
      const active = getActiveSession<{ id?: string; cwd?: string }>()
      if (active?.cwd && active.id === owner) return active.cwd
      const base = owner.includes(':swarm:') ? owner.split(':swarm:', 1)[0]! : owner
      const session = runtime.listSessions().find(c => c.id === owner || c.id === base)
      if (!session) throw new Error(`${label} monitor owner session is unavailable`)
      return session.cwd
    }
    const monitors = new TerminalMonitors(
      terminals, runHistory, (m, ev) => announceMonitorEvent?.(m, ev), undefined, reactionMailbox,
      { source: nativeFileMonitorSource, resolveWorkspace: o => resolveMonitorWorkspace(o, 'File') },
      { source: nativeWebSocketMonitorSource, resolveWorkspace: o => resolveMonitorWorkspace(o, 'WebSocket') },
      monitorWebhookHub ? { source: monitorWebhookHub, resolveWorkspace: o => resolveMonitorWorkspace(o, 'Webhook') } : undefined,
    )
    const buildId = await daemonBuildIdForEntry(entryDir, entryFile)
    const google = process.platform === 'darwin' && !process.env.XERXES_DAEMON_SOCKET && socketPath === daemonPaths(projectDirectory).socketPath
      ? macGoogleAccounts(home) : undefined
    // Delegated callers (subagents, swarm workers, side questions) are refused before the account or Keychain is touched.
    const googleRequest: GoogleRequest = gatedGoogleRequest({
      accounts: google, localOnly: localOnlyActive, eligible: sessionId => daemon.isGoogleDesktopTurn(sessionId),
    })
    const runtime = buildRuntime(config, projectDirectory, profileStore, interactions, browserManager, {
      ...(google ? { googleRequest } : {}),
      ...(buildId ? { buildId } : {}), remoteProviderBindings, learning, reflection: i => daemon.reflectAfterTurn(i),
      onSessionModeChange: sid => announceModeChange?.(sid), exposePtySessions: m => { ptySessions = m },
      exposeSwarmToolHosts: h => { sharedBackgroundCommands = h.backgroundCommands; sharedLspManager = h.lspManager },
      workspaces, skillRegistry, managedPlugins, mcpManager, declarativeForge, agentPresetRoster, terminals, runHistory,
      goalTokenLedger, goalTokenOwner, monitors, schedules: (sid, a, p, sig) => daemon.scheduleToolRequest(sid, a, p, sig, true),
      validateProviderSelection: (p, m, e, sig) => daemon.validateAgentProviderSelection(p, m, e, sig),
      modelInventory: (sid, p, sig) => daemon.modelInventoryToolRequest(sid, p, sig),
    })
    const channelManager = createDaemonChannelManager(config, runtime, {
      discordApplicationRest: new FetchDiscordApplicationRestPort(),
      discordGatewayPorts: { rest: new FetchDiscordGatewayRestPort(), webSocket: new BunDiscordGatewayWebSocketPort() },
      environment: process.env, interactions, ...(projectDirectory === undefined ? {} : { projectDirectory }),
    })
    let finishDaemon: (() => void) | undefined
    const daemonLifetime = new Promise<void>(r => { finishDaemon = r }), finish = () => { finishDaemon?.() }
    const memoryGuardFile = join(home, 'daemon', 'memory-guard.json')
    let memoryGuardSettings = await readMemoryGuardSettings(memoryGuardFile), daemonRef: DaemonServer | undefined
    const requireDaemon = () => { if (!daemonRef) throw new Error('Daemon is still initializing'); return daemonRef }
    const swarmHost = new DaemonSwarmHost({
      profileStore, modelInventoryHost: (sid, p, sig) => requireDaemon().modelInventoryToolRequest(sid, p, sig),
      scheduleHost: (sid, a, p, sig) => requireDaemon().scheduleToolRequest(sid, a, p, sig, true),
      ...(sharedBackgroundCommands ? { backgroundCommands: sharedBackgroundCommands } : {}), ptySessions: () => ptySessions,
      terminalRegistry: terminals, terminalMonitors: monitors, ...(sharedLspManager ? { lspManager: sharedLspManager } : {}),
      mcpManager: cwd => workspaces.peek(cwd)?.mcpManager ?? mcpManager,
      permissionMode: s => s?.interactionMode === 'plan' ? 'plan' : runtimePermissionMode(s?.permissionMode ?? runtime.status().permission_mode) ?? DEFAULT_PERMISSION_MODE,
      skillRegistryForWorkspace: cwd => workspaces.peek(cwd)?.skillRegistry ?? skillRegistry,
      sessionLookup: sid => runtime.listSessions().find(i => i.id === sid),
      defaultModel: () => String(runtime.status().model ?? profileStore.active()?.model ?? ''),
      resolveWorkerLlm: (session, member) => {
        if (session) { const remote = remoteProviderBindings.client(session, member.model); if (remote) return remote }
        const profile = (session ? sessionProvider(profileStore, session, member.model) : undefined) ?? profileStore.list().find(c => c.model === member.model) ?? profileStore.active()
        if (profile && (profile.api_key || ['ollama', 'openai-codex', 'claude-code', 'github-copilot'].includes(profile.provider))) return swarmWorkerClient(profile, member.model)
        const conn = runtimeConnection(config, profileStore.active(), { claudeCodeChosen: profileStore.activeIsExplicit() })
        return conn ? createLlmClient(member.model, { ...(conn.provider ? { provider: conn.provider } : {}), ...(conn.apiKey ? { api_key: conn.apiKey } : {}), ...(conn.baseUrl ? { base_url: conn.baseUrl } : {}), ...(conn.responsesApi ? { responses_api: true } : {}) }) : runtime.defaultLlmClient?.()
      },
      onCoordinatorModelSwitch: async (sid, info) => { const t = runtime.listSessions().find(i => i.id === sid); if (t) { t.model = info.id; t.modelPinned = true; await runtime.flushSessions() } },
    })
    const idleExitMs = parseEnvMs(process.env.XERXES_DAEMON_IDLE_EXIT_MS, isBuildScopedDaemonSocket(socketPath) ? 120_000 : undefined)
    const idleSessionEvictMs = parseEnvMs(process.env.XERXES_DAEMON_IDLE_SESSION_EVICT_MS, 10 * 60 * 1000)
    if (!process.env.XERXES_DAEMON_SOCKET && socketPath === daemonPaths(projectDirectory).socketPath) personalization = desktopPersonalization(home)
    const daemon = new DaemonServer({
      ...(personalization ? { personalization } : {}),
      ...(google ? { googleSettings: params => localOnlyActive()
        ? Promise.resolve({ ok: false, error: 'Google services require network access. Switch out of private mode.' })
        : google.settings(params) } : {}),
      learning, swarmHost, memoryGuard: { settingsFile: memoryGuardFile, applied: s => { memoryGuardSettings = s } },
      compactionSettingsFile: compactionSettingsPath(home), goalRearmFile: join(home, 'daemon', 'goal-rearm.json'),
      remoteProviderBindings, providerReadiness: createSignInReadinessProbe(),
      localSetup: async (argv, io) => {
        const [{ runLocalCommand }, { systemLocalCommandPorts }] = await Promise.all([import('../local/command.js'), import('../local/cliEntry.js')])
        return runLocalCommand([...argv], systemLocalCommandPorts(io))
      },
      modeSettings: { file: runtimeSettingsFile(daemonConfigPath(home)), loaded: config.runtime, env: environmentBeforeLocalOnly() },
      mcpManagers: () => workspaces.mcpManagers,
      workspaceResources: cwd => workspaces.get(cwd), peekWorkspaceResources: cwd => workspaces.peek(cwd), workspaceRelease: cwd => workspaces.release(cwd),
      autoSnapshotTurns: true, managedPlugins, agentSettingsDefaults: config.runtime.agent_intelligence,
      modelCardContext: () => ({ runtime: config.runtime, env: process.env }),
      socketPath, runtime, ...(projectDirectory ? { projectDirectory } : {}), interactions, browserManager, terminalRegistry: terminals,
      ...(ptySessions ? { ptySessions } : {}), reactionMailbox, runHistory, goalTokenLedger, goalTokenOwner, monitors,
      ...(monitorWebhookHub ? { monitorWebhookServer: monitorWebhookHub } : {}), profileStore, autoDiscoverModelCapabilities: true,
      localWindowProbe: i => probeLoadedWindows(i, systemWindowFetch), skillRegistry, declarativeForge, agentPresetRoster, mcpManager,
      onRestart: finish, mcpSettingsStore: new McpSettingsStore(join(home, 'mcp.json')), onShutdown: finish, crashHandlers: true,
      // XERXES screen control reuses the runtime's single native host under its own session key; it stays off until the owner opts in.
      superagentComputerUse: () => {
        // Resolved lazily: buildRuntime has created the runtime's single host by now. No host means unavailable.
        try { return runtimeComputerUseHost?.toolOptions(config.runtime)?.resolveSession?.({ sessionId: 'xerxes-superagent', agentId: 'xerxes', metadata: {} }) }
        catch { return undefined }
      },
      // Owner-confirmed updates exist only for the packaged macOS app runtime.
      appUpdates: process.platform === 'darwin' && process.execPath.includes('/Xerxes Agents.app/Contents/'),
      ...(idleExitMs === undefined ? {} : { idleExitMs }), ...(idleSessionEvictMs === undefined ? {} : { idleSessionEvictMs }),
      websocket: websocketOptions(config), ...(channelManager.hasConfiguredChannels ? { channelManager } : {}),
      ...(channelManager.hasWebhookChannels() ? { channelWebhook: daemonChannelWebhookOptions(config) } : {}), ...(pidPath ? { pidPath } : {}),
    })
    daemonRef = daemon; announceModeChange = wireModeChange(daemon); announceMonitorEvent = (m, ev) => daemon.notifyMonitorEvent(m, ev)
    const ignoreSighup = (): void => {}, ignoreBrokenPipe = (e: NodeJS.ErrnoException): void => { if (e?.code === 'EPIPE' || e?.code === 'ERR_STREAM_DESTROYED') return }
    if (process.platform !== 'win32') process.on('SIGHUP', ignoreSighup)
    process.stderr?.on('error', ignoreBrokenPipe); process.stdout?.on('error', ignoreBrokenPipe)
    let memoryGuard: MemoryGuard | undefined
    const bgController = new AbortController()
    try {
      await daemon.start()
      if (memoryGuardSupported()) {
        memoryGuard = new MemoryGuard({
          rootPid: process.pid, limitBytes: () => resolveMemoryLimitBytes(memoryGuardSettings), ports: hostMemoryGuardPorts(),
          exclude: () => { const s = new Set<number>(terminals.pidsLabelled('User shell')); for (const p of daemon.activeAcpProcessPids()) s.add(p); return s },
          onStop: stop => daemon.broadcast('notification', { level: 'warning', message: `Memory guard stopped \`${stop.command.slice(0, 160)}\`: it used ${formatBytes(stop.bytes)}, over the ${formatBytes(stop.limitBytes)} limit. Change the limit in Settings → General.` }),
        })
        memoryGuard.start()
      }
      void modelsDev.load(false, bgController.signal)
      // A Claude account runs through Anthropic's own command-line tool, so it is installed once one is in use. Every
      // other external agent installs what it needs when it is started; nothing is downloaded before that.
      const usesClaude = claudeAccountInUse(profileStore)
      void ensureDaemonCompanionClis({ environment: process.env, bunExecutable: process.execPath, only: usesClaude ? ['claude'] : [], signal: bgController.signal }).then(outcomes => {
        if (bgController.signal.aborted) return
        for (const [name, o] of Object.entries(outcomes)) {
          if (o.status === 'installed') console.error(`Companion CLI installed (${name}): ${o.path}`)
          else if (o.status === 'failed') console.error(`Companion CLI auto-install failed (${name}): ${o.error}`)
        }
      })
      // Every surface (terminal, Desktop, VS Code) shares this daemon, so the screen-control driver is set up here:
      // once the user has turned screen control on, it is installed if needed and its permission setup opens at every
      // start until both macOS switches are on. A running Desktop app shows it in its own window; otherwise CuaDriver's
      // guide opens. Before that nothing is downloaded and no permission is asked for.
      if (process.platform === 'darwin' && screenControlOn(home) && autoSetupCuaDriver(config.runtime, process.env)) {
        void setUpCuaDriver({ environment: process.env, signal: bgController.signal }).then(outcome => {
          if (outcome.warning) console.error(`CuaDriver: ${outcome.warning}`)
          if (bgController.signal.aborted) return
          if (outcome.status !== 'present') console.error(`CuaDriver ${outcome.status}: ${outcome.path}`)
          if (outcome.permissions === 'unknown') console.error('CuaDriver did not report its permissions; the guide opens on first use if one is missing')
          if (outcome.permissions === 'guide') daemon.broadcast('notification', { level: 'warning', message: 'Finish setting up screen control: turn on Accessibility and Screen Recording in the CuaDriver window.' })
        }).catch(error => {
          const message = errorMessage(error)
          if (!bgController.signal.aborted && !message.includes(CUA_DRIVER_AUTO_INSTALL_ENV)) console.error(`CuaDriver setup failed: ${message}`)
        })
      }
      void maintainClaudeCode({ inUse: usesClaude, signal: bgController.signal }).then(o => {
        if (bgController.signal.aborted) return
        if (o.action === 'failed') console.error(`Claude Code update failed: ${o.error}`)
        else if (o.action === 'updated' || o.action === 'installed') console.error(`Claude Code ${o.action}: ${o.output}`)
      })
      await channelManager.startConfigured()
    } catch (error) {
      bgController.abort()
      for (const cleanup of [() => channelManager.stopAll(), () => daemon.stop(), () => workspaces.close(), () => reactionMailbox.close(), () => runHistory.close(), () => goalTokenLedger.close(), () => closeModelUsageLedger()]) {
        try { await cleanup() } catch (e) { console.error('Daemon startup cleanup failed:', e) }
      }
      if (process.platform !== 'win32') process.off('SIGHUP', ignoreSighup)
      process.stderr?.off('error', ignoreBrokenPipe); process.stdout?.off('error', ignoreBrokenPipe)
      throw error
    }
    console.error(`Xerxes Bun daemon listening on ${socketPath}`)
    process.on('SIGINT', finish); process.on('SIGTERM', finish)
    try { await daemonLifetime } finally {
      if (process.platform !== 'win32') process.off('SIGHUP', ignoreSighup)
      process.off('SIGINT', finish); process.off('SIGTERM', finish)
      try {
        memoryGuard?.stop(); bgController.abort(); await daemon.stop(); await workspaces.close()
        reactionMailbox.close(); runHistory.close(); goalTokenLedger.close(); closeModelUsageLedger()
      } finally { process.stderr?.off('error', ignoreBrokenPipe); process.stdout?.off('error', ignoreBrokenPipe) }
    }
  } finally { personalization?.close(); releaseCronLease(leasePath, claim) }
}
