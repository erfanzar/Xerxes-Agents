// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { TerminalRegistry } from '../runtime/terminalRegistry.js'
import { registerAgentMemoryTools, type AgentMemoryToolsOptions } from './agentMemoryTools.js'
import { registerAgentMetaTools, type AgentMetaToolsOptions } from './agentMetaTools.js'
import { registerAiTools, type AiToolProviders } from './aiTools.js'
import { registerBrowserTools, type BrowserToolsOptions } from './browserTools.js'
import { registerClaudeCompatibilityTools, type ClaudeCompatibilityToolsOptions } from './claudeTools/index.js'
import { registerClarifyTool, type ClarifyToolOptions } from './clarify.js'
import { registerComputerUseTool, type ComputerUseToolsOptions } from './computerUse/index.js'
import { registerApplyPatchTool } from './applyPatchTool.js'
import { registerCodingTools } from './codingTools.js'
import { registerDataTools } from './dataTools.js'
import { DuckDuckGoInstantAnswerProvider, DuckDuckGoSearch, registerDuckDuckGoSearchTool } from './duckduckgoEngine.js'
import { registerXlsxTools } from './xlsxTools.js'
import { registerFileTools } from './fileTools.js'
import { registerFileOutlineTool } from './outlineTool.js'
import { registerProjectSetupTool } from './projectSetup.js'
import { registerHomeAssistantTools, type HomeAssistantToolsOptions } from './homeAssistantTools.js'
import { registerGenerateImageTool, type GenerateImageToolOptions } from './imageGen.js'
import { registerSearchHistoryTool, type SearchHistoryTool } from './history.js'
import { registerModelInventoryTool, type ModelInventoryHost } from './modelInventoryTools.js'
import { registerMathTools } from './mathTools.js'
import { registerMediaTools, type MediaToolPorts } from './mediaTools.js'
import { registerMemoryTools, type MemoryToolsOptions } from './memoryTools.js'
import { WorkspacePathResolver } from './pathSafety.js'
import type { BackgroundCommandManager } from './backgroundCommands.js'
import type { PtySessionManager } from '../operators/pty.js'
import { registerProcessTools, type CommandCompletionWatch } from './processTools.js'
import { registerPtyTools } from './ptyTools.js'
import { registerSendMessageTool, type SendMessageToolOptions } from './sendMessage.js'
import { registerSkillManageTool, type SkillManageOptions } from './skillManage.js'
import { registerSystemTools } from './systemTools.js'
import { PublicWebClient, registerWebTools } from './webTools.js'
import { registerWorkspaceMemoryTools, type WorkspaceMemoryToolsOptions } from './workspaceMemory.js'

export * from './agentMemoryTools.js'
export * from './agentMetaTools.js'
export * from './aiTools.js'
export * from './applyPatchTool.js'
export * from './browserTools.js'
export * from './dataTools.js'
export * from './claudeTools/index.js'
export * from './clarify.js'
export * from './computerUse/index.js'
export * as codingTools from './codingTools.js'
export {
  CODING_TOOL_DEFINITIONS,
  createUnifiedDiff,
  detectLanguage,
  registerCodingTools,
} from './codingTools.js'
export * from './duckduckgoEngine.js'
export * from './fileTools.js'
export * from './googleSearch.js'
export * from './history.js'
export * from './homeAssistantTools.js'
export * from './imageGen.js'
export * from './imageGeneration.js'
export * from './modelInventoryTools.js'
export * from './mathTools.js'
export * from './mediaHttp.js'
export * from './mediaTools.js'
export * from './memoryTools.js'
export * from './outlineTool.js'
export * from './pathSafety.js'
export * from './processTools.js'
export * from './sendMessage.js'
export * from './skillManage.js'
export * from './systemTools.js'
export * from './testDiscovery.js'
export * from './transcription.js'
export * from './tts.js'
export * from './vision.js'
export * from './voiceMode.js'
export * from './webTools.js'
export * from './workspaceMemory.js'
export * from './workspaceTools.js'

export interface CoreToolsOptions {
  /** Host-owned provider inventory; never read another application's credentials implicitly. */
  readonly modelInventory?: ModelInventoryHost
  /** Persistent memory is host/session scoped and is registered only when supplied. */
  readonly agentMemoryTools?: AgentMemoryToolsOptions
  /** Agent orchestration, session search, and skill ports are host-owned and opt-in. */
  readonly agentMetaTools?: AgentMetaToolsOptions
  /** Optional explicit provider hooks for AI text tools; local deterministic methods need none. */
  readonly aiTools?: AiToolProviders
  /** Browser tools are registered only when a host injects a real browser session or resolver. */
  readonly browserTools?: BrowserToolsOptions
  /** Clarification tooling requires a host-owned UI adapter. */
  readonly clarifyTool?: ClarifyToolOptions
  /** Desktop computer use is registered only with a host-injected privileged session or resolver. */
  readonly computerUseTool?: ComputerUseToolsOptions
  /**
   * Host-bound Claude-compatible adapters. Omit this until the caller has
   * supplied real subagent, MCP, prompt, remote, or notebook ports.
   */
  readonly claudeCompatibilityTools?: ClaudeCompatibilityToolsOptions
  readonly includeDataTools?: boolean
  /** The `text` group of EXTRA_TOOL_GROUPS; off unless asked for. */
  readonly includeAiTools?: boolean
  /** Lower-case compatibility coding tools include destructive Git/file actions and stay opt-in. */
  readonly includeCodingTools?: boolean
  /** The `math` group of EXTRA_TOOL_GROUPS; off unless asked for. */
  readonly includeMathTools?: boolean
  readonly includeProcessTools?: boolean
  /**
   * Owner of background commands, so a host can terminate them at session end.
   *
   * Passing one in is how the daemon keeps a `run_in_background` process from
   * outliving the session that started it — after which nothing is left to read
   * its output or notice that it failed. Omitted, each registration owns a
   * private manager and the caller accepts that responsibility.
   */
  readonly backgroundCommands?: BackgroundCommandManager
  /**
   * Mirror every command this registry runs into a host-owned terminal registry.
   *
   * Purely observational: the mirror is written to as output flows to the model
   * and is never drained, so attaching one cannot change what a tool returns.
   */
  readonly completionWatch?: CommandCompletionWatch
  readonly terminals?: TerminalRegistry
  /** The `system` group of EXTRA_TOOL_GROUPS; off unless asked for. */
  readonly includeSystemTools?: boolean
  /** Safe public HTTP tools; enabled by default and independently permission-gated. */
  readonly includeWebTools?: boolean
  /** Home Assistant is registered only after a host supplies an explicit client or resolver. */
  readonly homeAssistantTools?: HomeAssistantToolsOptions
  /**
   * Catalogued image generation (OpenRouter-style chat-modality image APIs).
   * Registered only when a host supplies a credential resolver and workspace
   * root; the credential itself is resolved per call, never captured.
   */
  readonly generateImageTool?: GenerateImageToolOptions
  /** History search requires a host-owned index or session store wrapper. */
  readonly historyTool?: SearchHistoryTool
  /** Media tools are registered only for explicitly configured provider ports. */
  readonly mediaTools?: MediaToolPorts
  /** Legacy long-term memory management is registered only with a host-owned memory resolver. */
  readonly memoryTools?: MemoryToolsOptions
  /** Outbound messages are registered only with a configured channel dispatcher. */
  readonly sendMessageTool?: SendMessageToolOptions
  /** Skill authoring writes are opt-in because they mutate persistent user storage. */
  readonly skillManageTools?: SkillManageOptions
  /** Persistent interactive PTY sessions (pty_open/pty_write/pty_close/pty_list); opt-in per host. */
  readonly ptySessions?: PtySessionManager
  /** Optional injectable web transport, useful for hosts with DNS-pinning policy. */
  readonly webClient?: PublicWebClient
  /** Workspace MEMORY.md/USER.md CRUD is opt-in for hosts that own a markdown workspace. */
  readonly workspaceMemoryTools?: WorkspaceMemoryToolsOptions
  readonly workspaceRoot?: string
  /** Trusted host resolver for concurrent sessions sharing one tool registry. */
  readonly activeWorkspaceRoot?: () => string | undefined
  /** Host directories ReadFile may also read (the spilled tool-result store). */
  readonly readOnlyRoots?: readonly string[]
}

/**
 * Register the Bun-native baseline tool surface for one workspace.
 *
 * Filesystem, data, mathematical, and inspection tools are registered by
 * default. Process execution is direct argv-only and can be disabled while a
 * caller has not yet connected its permission and sandbox layers.
 */
/**
 * Tool groups that are off by default, turned on with `runtime.extra_tools`
 * (a list) or `XERXES_EXTRA_TOOLS` (comma-separated; it wins over the file):
 * - `math`: Calculator, StatisticalAnalyzer, MathematicalFunctions, NumberTheory, UnitConverter.
 * - `text`: TextClassifier, TextSummarizer, EntityExtractor, TextEmbedder, TextSimilarity.
 * - `system`: SystemInfo, EnvironmentManager.
 * - `memory`: the older save_memory and search_memory store, next to the markdown memory.
 *
 * A model doing knowledge work does these in code, and every schema is sent
 * with every request.
 */
export const EXTRA_TOOL_GROUPS = ['math', 'text', 'system', 'memory'] as const
export type ExtraToolGroup = (typeof EXTRA_TOOL_GROUPS)[number]
export const EXTRA_TOOLS_ENV = 'XERXES_EXTRA_TOOLS'

/** The extra tool groups asked for. An unknown group is refused, not ignored. */
export function parseExtraTools(
  runtime: Readonly<Record<string, unknown>>,
  env: Readonly<Record<string, string | undefined>>,
): ReadonlySet<ExtraToolGroup> {
  const fromEnv = env[EXTRA_TOOLS_ENV]?.trim()
  const field = fromEnv ? EXTRA_TOOLS_ENV : 'extra_tools'
  const raw: unknown = fromEnv ? fromEnv.split(',') : runtime['extra_tools']
  if (raw === undefined || raw === null) return new Set()
  const values = typeof raw === 'string' ? raw.split(',') : raw
  if (!Array.isArray(values)) throw new ValidationError(field, `must be a list of: ${EXTRA_TOOL_GROUPS.join(', ')}`, raw)
  const groups = new Set<ExtraToolGroup>()
  for (const value of values) {
    const name = typeof value === 'string' ? value.trim().toLowerCase() : value
    if (name === '') continue
    if (!(EXTRA_TOOL_GROUPS as readonly unknown[]).includes(name)) {
      throw new ValidationError(field, `must be a list of: ${EXTRA_TOOL_GROUPS.join(', ')}`, value)
    }
    groups.add(name as ExtraToolGroup)
  }
  return groups
}

/** registerCoreTools options for the extra tool groups asked for. */
export function extraToolOptions(groups: ReadonlySet<ExtraToolGroup>): Pick<CoreToolsOptions, 'includeAiTools' | 'includeMathTools' | 'includeSystemTools'> {
  return { includeAiTools: groups.has('text'), includeMathTools: groups.has('math'), includeSystemTools: groups.has('system') }
}

export function registerCoreTools(registry: ToolRegistry, options: CoreToolsOptions = {}): WorkspacePathResolver {
  if (options.agentMetaTools !== undefined && options.skillManageTools !== undefined) {
    throw new ConfigurationError(
      'coreTools',
      'agentMetaTools and skillManageTools both register skill_manage; configure one skill-management surface',
    )
  }
  if (options.modelInventory) registerModelInventoryTool(registry, options.modelInventory)
  const paths = new WorkspacePathResolver(options.workspaceRoot ?? process.cwd(), options.activeWorkspaceRoot, options.readOnlyRoots)
  registerFileTools(registry, paths)
  registerApplyPatchTool(registry, paths)
  registerFileOutlineTool(registry, paths)
  registerProjectSetupTool(registry, paths)
  if (options.includeAiTools ?? false) {
    registerAiTools(registry, options.aiTools ?? {})
  }
  if (options.includeDataTools ?? true) {
    registerDataTools(registry, paths)
    registerXlsxTools(registry, { resolvePath: candidate => paths.resolve(candidate) })
  }
  if (options.includeCodingTools ?? false) {
    registerCodingTools(registry, paths)
  }
  if (options.includeMathTools ?? false) {
    registerMathTools(registry)
  }
  if (options.includeProcessTools ?? true) {
    registerProcessTools(registry, paths, options.backgroundCommands, options.terminals, options.completionWatch)
    if (options.ptySessions !== undefined) {
      registerPtyTools(registry, options.ptySessions)
    }
  }
  if (options.includeSystemTools ?? false) {
    registerSystemTools(registry)
  }
  if (options.includeWebTools ?? true) {
    const webClient = options.webClient ?? new PublicWebClient()
    registerWebTools(registry, webClient)
    // The agent allow-list has always named DuckDuckGoSearch; without this it
    // was never registered and the default agent had no way to look anything up.
    // The keyless Instant Answer adapter goes through the same public-only client.
    registerDuckDuckGoSearchTool(registry, new DuckDuckGoSearch(new DuckDuckGoInstantAnswerProvider({ webClient })))
  }
  if (options.agentMemoryTools !== undefined) {
    registerAgentMemoryTools(registry, options.agentMemoryTools)
  }
  if (options.agentMetaTools !== undefined) {
    registerAgentMetaTools(registry, options.agentMetaTools)
  }
  if (options.browserTools !== undefined) {
    registerBrowserTools(registry, options.browserTools)
  }
  if (options.clarifyTool !== undefined) {
    registerClarifyTool(registry, options.clarifyTool)
  }
  if (options.computerUseTool !== undefined) {
    registerComputerUseTool(registry, options.computerUseTool)
  }
  if (options.mediaTools !== undefined) {
    registerMediaTools(registry, options.mediaTools)
  }
  if (options.memoryTools !== undefined) {
    registerMemoryTools(registry, options.memoryTools)
  }
  if (options.homeAssistantTools !== undefined) {
    registerHomeAssistantTools(registry, options.homeAssistantTools)
  }
  if (options.generateImageTool !== undefined) {
    registerGenerateImageTool(registry, options.generateImageTool)
  }
  if (options.historyTool !== undefined) {
    registerSearchHistoryTool(registry, options.historyTool)
  }
  if (options.sendMessageTool !== undefined) {
    registerSendMessageTool(registry, options.sendMessageTool)
  }
  if (options.skillManageTools !== undefined) {
    registerSkillManageTool(registry, options.skillManageTools)
  }
  if (options.workspaceMemoryTools !== undefined) {
    registerWorkspaceMemoryTools(registry, options.workspaceMemoryTools)
  }
  if (options.claudeCompatibilityTools !== undefined) {
    registerClaudeCompatibilityTools(registry, options.claudeCompatibilityTools)
  }
  return paths
}
