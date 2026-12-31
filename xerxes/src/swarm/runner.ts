// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { ToolRegistry } from '../executors/toolRegistry.js'
import type { LlmClient } from '../llms/client.js'
import { iterateAsDelegate, withoutGoogleTools } from '../mcp/googleIsolation.js'
import { createAgentState, type StreamEvent } from '../streaming/events.js'
import { runTurn, type TurnDependencies, type TurnRequest } from '../streaming/loop.js'
import type { PermissionMode } from '../streaming/permissions.js'
import type { ChatMessage } from '../types/messages.js'
import { registerSwarmTools, type SwarmToolHost } from '../tools/swarmTools.js'
import { isSwarmKillSignal, isSwarmParkSignal, type SwarmMemberSnapshot, type SwarmWorkerWakeReason } from './types.js'

export interface SwarmWorkerTurnInput {
  readonly swarm: SwarmToolHost; readonly sessionId: string; readonly member: SwarmMemberSnapshot
  readonly workspacePath: string; readonly reason: SwarmWorkerWakeReason; readonly prompt: string
  readonly systemPromptOverlay: string; readonly messages: ChatMessage[]; readonly signal: AbortSignal
}
export interface SwarmWorkerTurnResult { readonly messages: readonly ChatMessage[]; readonly parked?: boolean; readonly error?: string }
export type SwarmWorkerRunnerPort = (input: SwarmWorkerTurnInput) => Promise<SwarmWorkerTurnResult | void>
export const MAX_RETAINED_WORKER_TOOL_CONTENT_CHARS = 32_768
export interface NormalizeWorkerHistoryOptions { readonly clone?: boolean; readonly maxToolContentChars?: number }

export function normalizeWorkerHistory(source: readonly ChatMessage[], options: NormalizeWorkerHistoryOptions = {}): ChatMessage[] {
  const shouldClone = options.clone !== false, maxChars = options.maxToolContentChars
  const filtered: ChatMessage[] = []
  for (const m of source) {
    if (m.role === 'system') continue
    const bounded: ChatMessage = maxChars !== undefined && m.role === 'tool' && typeof m.content === 'string' && m.content.length > maxChars
      ? { ...m, content: `${m.content.slice(0, maxChars)}… [truncated ${m.content.length - maxChars} chars for memory]` }
      : m
    filtered.push(shouldClone ? structuredClone(bounded) : bounded)
  }
  const repaired: ChatMessage[] = []
  for (let i = 0; i < filtered.length; ) {
    const cur = filtered[i++]
    if (!cur) continue
    repaired.push(cur)
    if (cur.role !== 'assistant' || !cur.tool_calls?.length) continue
    const answered = new Set<string>()
    while (i < filtered.length && filtered[i]?.role === 'tool') {
      const toolMsg = filtered[i++]!
      if (toolMsg.role === 'tool') { answered.add(toolMsg.tool_call_id); repaired.push(toolMsg) }
    }
    for (const call of cur.tool_calls) {
      if (!answered.has(call.id)) {
        repaired.push({ role: 'tool', tool_call_id: call.id, name: call.function.name, content: '[forked while parent tool call was still in progress]' })
      }
    }
  }
  return repaired
}

export const sanitizeForkedMessages = (source: readonly ChatMessage[]): ChatMessage[] => normalizeWorkerHistory(source, { clone: true })

export interface CreateRunTurnWorkerRunnerOptions {
  readonly llm: LlmClient | ((member: SwarmMemberSnapshot) => LlmClient)
  readonly configureWorkerRegistry?: (params: { readonly registry: ToolRegistry; readonly member: SwarmMemberSnapshot; readonly workspacePath: string; readonly swarm: SwarmToolHost }) => Promise<void> | void
  readonly baseSystemPrompt?: string | ((member: SwarmMemberSnapshot) => string)
  readonly permissionMode?: PermissionMode
  readonly maxToolTurns?: number
  readonly turnDependencies?: Omit<Partial<TurnDependencies>, 'llm' | 'toolExecutor' | 'capabilities'>
  readonly onStreamEvent?: (memberName: string, event: StreamEvent) => void
}

export function createRunTurnWorkerRunner(options: CreateRunTurnWorkerRunnerOptions): SwarmWorkerRunnerPort {
  return async (input: SwarmWorkerTurnInput): Promise<SwarmWorkerTurnResult> => {
    const registry = new ToolRegistry({ onDuplicateRegistration: () => undefined })
    await options.configureWorkerRegistry?.({ registry, member: input.member, workspacePath: input.workspacePath, swarm: input.swarm })
    const registration = registerSwarmTools(registry, { swarm: input.swarm, caller: input.member.name, agentId: input.member.name })
    try {
      const llm = typeof options.llm === 'function' ? options.llm(input.member) : options.llm
      const baseSystem = typeof options.baseSystemPrompt === 'function' ? options.baseSystemPrompt(input.member) : options.baseSystemPrompt
      const state = createAgentState([...input.messages])
      state.metadata.swarmMember = input.member.name
      state.metadata.swarmSessionId = input.sessionId
      state.metadata.workspaceDir = input.workspacePath

      const request: TurnRequest = {
        agentId: input.member.name, sessionId: `${input.sessionId}:swarm:${input.member.name}`, model: input.member.model,
        state, systemPrompt: baseSystem ? `${baseSystem.trim()}\n\n${input.systemPromptOverlay}` : input.systemPromptOverlay,
        systemPromptRequestOnly: true, tools: withoutGoogleTools(registry.definitions(input.member.name)),
        userMessage: input.prompt, userOrigin: 'agent', subagent: true, permissionMode: options.permissionMode ?? 'accept-all',
        ...(options.maxToolTurns === undefined ? {} : { maxToolTurns: options.maxToolTurns }),
      }
      const dependencies: TurnDependencies = {
        ...options.turnDependencies, llm, toolExecutor: registry,
        capabilities: (toolName, agentId, args) => registry.capabilities(toolName, agentId, args),
      }
      let finalProviderError: string | undefined, failedStopReason: string | undefined
      for await (const event of iterateAsDelegate('swarm-worker', runTurn(request, dependencies, input.signal))) {
        if (event.type === 'provider_retry' && event.final && event.error) finalProviderError = event.error
        else if (event.type === 'turn_done' && (event.reason === 'provider_failed' || event.reason === 'turn_failed' || event.reason === 'context_overflow')) {
          failedStopReason = event.reason
        }
        options.onStreamEvent?.(input.member.name, event)
      }
      const abortReason: unknown = input.signal.aborted ? input.signal.reason : undefined
      if (isSwarmKillSignal(abortReason)) return { messages: state.messages, parked: false }
      if (isSwarmParkSignal(abortReason)) return { messages: state.messages, parked: true }
      if (failedStopReason !== undefined || finalProviderError !== undefined) {
        return { messages: state.messages, parked: false, error: finalProviderError ?? `Worker turn failed (${failedStopReason})` }
      }
      return { messages: state.messages, parked: false }
    } finally { registration.dispose() }
  }
}
