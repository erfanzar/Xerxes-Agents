// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ConfigurationError, ValidationError } from '../core/errors.js'
import { ToolRegistry } from '../executors/toolRegistry.js'
import type { PtySessionManager } from '../operators/pty.js'
import type { TerminalRegistry } from '../runtime/terminalRegistry.js'
import { registerAgentMemoryTools, type AgentMemoryToolsOptions } from './agentMemoryTools.js'
import { registerAgentMetaTools, type AgentMetaToolsOptions } from './agentMetaTools.js'
import { registerAiTools, type AiToolProviders } from './aiTools.js'
import { registerApplyPatchTool } from './applyPatchTool.js'
import type { BackgroundCommandManager } from './backgroundCommands.js'
import { registerBrowserTools, type BrowserToolsOptions } from './browserTools.js'
import { registerClarifyTool, type ClarifyToolOptions } from './clarify.js'
import { registerClaudeCompatibilityTools, type ClaudeCompatibilityToolsOptions } from './claudeTools/index.js'
import { registerCodingTools } from './codingTools.js'
import { registerComputerUseTool, type ComputerUseToolsOptions } from './computerUse/index.js'
import { registerDataTools } from './dataTools.js'
import { DuckDuckGoInstantAnswerProvider, DuckDuckGoSearch, registerDuckDuckGoSearchTool } from './duckduckgoEngine.js'
import { registerFileTools } from './fileTools.js'
import { registerSearchHistoryTool, type SearchHistoryTool } from './history.js'
import { registerHomeAssistantTools, type HomeAssistantToolsOptions } from './homeAssistantTools.js'
import { registerGenerateImageTool, type GenerateImageToolOptions } from './imageGen.js'
import { registerMathTools } from './mathTools.js'
import { registerMediaTools, type MediaToolPorts } from './mediaTools.js'
import { registerMemoryTools, type MemoryToolsOptions } from './memoryTools.js'
import { registerModelInventoryTool, type ModelInventoryHost } from './modelInventoryTools.js'
import { registerFileOutlineTool } from './outlineTool.js'
import { registerOfficeTools } from './officeTools.js'
import { WorkspacePathResolver } from './pathSafety.js'
import { registerPdfEditTools } from './pdfEdit.js'
import { registerPdfTools } from './pdfTools.js'
import { registerProcessTools, type CommandCompletionWatch } from './processTools.js'
import { registerProjectSetupTool } from './projectSetup.js'
import { registerPtyTools } from './ptyTools.js'
import { registerSendMessageTool, type SendMessageToolOptions } from './sendMessage.js'
import { registerSkillManageTool, type SkillManageOptions } from './skillManage.js'
import { registerSystemTools } from './systemTools.js'
import { PublicWebClient, registerWebTools } from './webTools.js'
import { registerWorkspaceMemoryTools, type WorkspaceMemoryToolsOptions } from './workspaceMemory.js'
import { registerXlsxTools } from './xlsxTools.js'

export * from './agentMemoryTools.js'; export * from './agentMetaTools.js'; export * from './aiTools.js'; export * from './applyPatchTool.js'
export * from './browserTools.js'; export * from './dataTools.js'; export * from './claudeTools/index.js'; export * from './clarify.js'
export * from './computerUse/index.js'; export * as codingTools from './codingTools.js'
export { CODING_TOOL_DEFINITIONS, createUnifiedDiff, detectLanguage, registerCodingTools } from './codingTools.js'
export * from './duckduckgoEngine.js'; export * from './fileTools.js'; export * from './googleSearch.js'; export * from './history.js'
export * from './homeAssistantTools.js'; export * from './imageGen.js'; export * from './imageGeneration.js'; export * from './modelInventoryTools.js'
export * from './mathTools.js'; export * from './mediaHttp.js'; export * from './mediaTools.js'; export * from './memoryTools.js'
export * from './outlineTool.js'; export * from './pathSafety.js'; export * from './processTools.js'; export * from './sendMessage.js'
export * from './skillManage.js'; export * from './systemTools.js'; export * from './testDiscovery.js'; export * from './transcription.js'
export * from './tts.js'; export * from './vision.js'; export * from './voiceMode.js'; export * from './webTools.js'
export * from './workspaceMemory.js'; export * from './workspaceTools.js'

export interface CoreToolsOptions {
  readonly modelInventory?: ModelInventoryHost; readonly agentMemoryTools?: AgentMemoryToolsOptions; readonly agentMetaTools?: AgentMetaToolsOptions
  readonly aiTools?: AiToolProviders; readonly browserTools?: BrowserToolsOptions; readonly clarifyTool?: ClarifyToolOptions
  readonly computerUseTool?: ComputerUseToolsOptions; readonly claudeCompatibilityTools?: ClaudeCompatibilityToolsOptions
  readonly includeDataTools?: boolean; readonly includeAiTools?: boolean; readonly includeCodingTools?: boolean; readonly includeLegacyFileTools?: boolean; readonly includeMathTools?: boolean
  readonly includeProcessTools?: boolean; readonly backgroundCommands?: BackgroundCommandManager; readonly completionWatch?: CommandCompletionWatch
  readonly terminals?: TerminalRegistry; readonly includeSystemTools?: boolean; readonly includeWebTools?: boolean
  readonly homeAssistantTools?: HomeAssistantToolsOptions; readonly generateImageTool?: GenerateImageToolOptions; readonly historyTool?: SearchHistoryTool
  readonly mediaTools?: MediaToolPorts; readonly memoryTools?: MemoryToolsOptions; readonly sendMessageTool?: SendMessageToolOptions
  readonly skillManageTools?: SkillManageOptions; readonly ptySessions?: PtySessionManager; readonly webClient?: PublicWebClient
  readonly workspaceMemoryTools?: WorkspaceMemoryToolsOptions; readonly workspaceRoot?: string
  readonly activeWorkspaceRoot?: () => string | undefined; readonly readOnlyRoots?: readonly string[]
}

/**
 * Legacy coding tools that duplicate the main-agent file set (ReadFile, WriteFile, ListDir,
 * FileEditTool, ApplyPatchTool) with different conventions: 1-based numbered reads, replace-all
 * edits with .bak backups. `includeLegacyFileTools: false` keeps them out of a coding registry.
 */
export const LEGACY_FILE_TOOL_DUPLICATES: readonly string[] = ['read_file', 'write_file', 'list_directory', 'find_and_replace', 'git_apply_patch']

export const EXTRA_TOOL_GROUPS = ['math', 'text', 'system', 'memory'] as const
export type ExtraToolGroup = (typeof EXTRA_TOOL_GROUPS)[number]
export const EXTRA_TOOLS_ENV = 'XERXES_EXTRA_TOOLS'

export function parseExtraTools(runtime: Readonly<Record<string, unknown>>, env: Readonly<Record<string, string | undefined>>): ReadonlySet<ExtraToolGroup> {
  const fromEnv = env[EXTRA_TOOLS_ENV]?.trim(), field = fromEnv ? EXTRA_TOOLS_ENV : 'extra_tools'
  const raw: unknown = fromEnv ? fromEnv.split(',') : runtime['extra_tools']
  if (raw === undefined || raw === null) return new Set()
  const values = typeof raw === 'string' ? raw.split(',') : raw
  if (!Array.isArray(values)) throw new ValidationError(field, `must be a list of: ${EXTRA_TOOL_GROUPS.join(', ')}`, raw)
  const groups = new Set<ExtraToolGroup>()
  for (const value of values) {
    const name = typeof value === 'string' ? value.trim().toLowerCase() : value
    if (name === '') continue
    if (!(EXTRA_TOOL_GROUPS as readonly unknown[]).includes(name)) throw new ValidationError(field, `must be a list of: ${EXTRA_TOOL_GROUPS.join(', ')}`, value)
    groups.add(name as ExtraToolGroup)
  }
  return groups
}

export const extraToolOptions = (groups: ReadonlySet<ExtraToolGroup>): Pick<CoreToolsOptions, 'includeAiTools' | 'includeMathTools' | 'includeSystemTools'> =>
  ({ includeAiTools: groups.has('text'), includeMathTools: groups.has('math'), includeSystemTools: groups.has('system') })

export function registerCoreTools(registry: ToolRegistry, o: CoreToolsOptions = {}): WorkspacePathResolver {
  if (o.agentMetaTools !== undefined && o.skillManageTools !== undefined) {
    throw new ConfigurationError('coreTools', 'agentMetaTools and skillManageTools both register skill_manage; configure one skill-management surface')
  }
  if (o.modelInventory) registerModelInventoryTool(registry, o.modelInventory)
  const paths = new WorkspacePathResolver(o.workspaceRoot ?? process.cwd(), o.activeWorkspaceRoot, o.readOnlyRoots)
  registerFileTools(registry, paths); registerApplyPatchTool(registry, paths); registerFileOutlineTool(registry, paths); registerProjectSetupTool(registry, paths)
  if (o.includeAiTools ?? false) registerAiTools(registry, o.aiTools ?? {})
  if (o.includeDataTools ?? true) {
    registerDataTools(registry, paths); registerXlsxTools(registry, { resolvePath: c => paths.resolve(c) })
    registerOfficeTools(registry, { resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c) })
    registerPdfEditTools(registry, { resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c), platform: process.platform })
    registerPdfTools(registry, { resolvePath: c => paths.resolve(c), resolveReadable: c => paths.resolveReadable(c), platform: process.platform })
  }
  if (o.includeCodingTools ?? false) {
    registerCodingTools(registry, paths)
    if (o.includeLegacyFileTools === false) for (const name of LEGACY_FILE_TOOL_DUPLICATES) registry.unregister(name)
  }
  if (o.includeMathTools ?? false) registerMathTools(registry)
  if (o.includeProcessTools ?? true) {
    registerProcessTools(registry, paths, o.backgroundCommands, o.terminals, o.completionWatch)
    if (o.ptySessions !== undefined) registerPtyTools(registry, o.ptySessions)
  }
  if (o.includeSystemTools ?? false) registerSystemTools(registry)
  if (o.includeWebTools ?? true) {
    const webClient = o.webClient ?? new PublicWebClient()
    registerWebTools(registry, webClient); registerDuckDuckGoSearchTool(registry, new DuckDuckGoSearch(new DuckDuckGoInstantAnswerProvider({ webClient })))
  }
  if (o.agentMemoryTools !== undefined) registerAgentMemoryTools(registry, o.agentMemoryTools)
  if (o.agentMetaTools !== undefined) registerAgentMetaTools(registry, o.agentMetaTools)
  if (o.browserTools !== undefined) registerBrowserTools(registry, o.browserTools)
  if (o.clarifyTool !== undefined) registerClarifyTool(registry, o.clarifyTool)
  if (o.computerUseTool !== undefined) registerComputerUseTool(registry, o.computerUseTool)
  if (o.mediaTools !== undefined) registerMediaTools(registry, o.mediaTools)
  if (o.memoryTools !== undefined) registerMemoryTools(registry, o.memoryTools)
  if (o.homeAssistantTools !== undefined) registerHomeAssistantTools(registry, o.homeAssistantTools)
  if (o.generateImageTool !== undefined) registerGenerateImageTool(registry, o.generateImageTool)
  if (o.historyTool !== undefined) registerSearchHistoryTool(registry, o.historyTool)
  if (o.sendMessageTool !== undefined) registerSendMessageTool(registry, o.sendMessageTool)
  if (o.skillManageTools !== undefined) registerSkillManageTool(registry, o.skillManageTools)
  if (o.workspaceMemoryTools !== undefined) registerWorkspaceMemoryTools(registry, o.workspaceMemoryTools)
  if (o.claudeCompatibilityTools !== undefined) registerClaudeCompatibilityTools(registry, o.claudeCompatibilityTools)
  return paths
}
