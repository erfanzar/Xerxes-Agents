// Copyright 2026 The Xerxes-Agents Author @erfanzar (Erfan Zare Chavoshi).
// Licensed under the Apache License, Version 2.0.

import { expect, test } from 'bun:test'

import type { AgentDefinition } from '../src/agents/definitions.js'
import { wrapImmortalsSteerDirective } from '../src/daemon/serverHelpers.js'
import { DaemonSubagentEventBus } from '../src/daemon/subagentEvents.js'
import { createNativeSubagentHost } from '../src/daemon/subagentHost.js'
import { ToolRegistry } from '../src/executors/toolRegistry.js'
import type { CompletionRequest, LlmClient, LlmDelta } from '../src/llms/client.js'
import {
  buildSwarmCoordinatorActivationNotice, buildSwarmCoordinatorPromptOverlay, buildSwarmWorkerPromptOverlay,
} from '../src/swarm/prompts.js'
import type { SwarmMemberSnapshot } from '../src/swarm/types.js'
import type { ToolDefinition } from '../src/types/toolCalls.js'

const member = (lastRead: number): SwarmMemberSnapshot => ({
  name: 'fix-x', role: 'worker', added_by: 'coordinator', model: 'm', model_display_name: 'M', workspace: 'inherit',
  workspace_path: '/repo', channels: ['main'], state: 'waiting', killed: false, last_read_seq: lastRead,
} as SwarmMemberSnapshot)

test('worker and coordinator overlays are byte-identical across board heads', () => {
  expect(buildSwarmWorkerPromptOverlay(member(3))).toBe(buildSwarmWorkerPromptOverlay(member(154)))
  const coord = (head: number, lastReadSeq: number) => buildSwarmCoordinatorPromptOverlay({ sessionId: 's1', active: true, head, lastReadSeq })
  expect(coord(5, 2)).toBe(coord(900, 870))
  expect(coord(5, 2)).not.toMatch(/#\d/)
  expect(buildSwarmWorkerPromptOverlay(member(154))).not.toContain('#154')
})

test('delegation prompts name the registered SpawnAgents tool, never SpawnAgentsTool', () => {
  const texts = [
    buildSwarmCoordinatorPromptOverlay({ sessionId: 's1', active: false, head: 0, lastReadSeq: 0 }),
    buildSwarmCoordinatorActivationNotice({ active: false, head: 0 }),
    buildSwarmCoordinatorActivationNotice({ active: true, head: 4, explicitInvocation: true }),
    wrapImmortalsSteerDirective('task'),
  ]
  for (const t of texts) { expect(t).not.toContain('SpawnAgentsTool'); expect(t).toContain('`SpawnAgents`') }
})

class CapturingClient implements LlmClient {
  requests: CompletionRequest[] = []
  async *stream(request: CompletionRequest): AsyncGenerator<LlmDelta> { this.requests.push(request); yield { content: 'ready' } }
}

const def = (name: string, excludeTools: string[]): AgentDefinition => ({
  allowedTools: null, description: `${name} test agent`, excludeTools, isolation: '', maxDepth: 3, model: '', name, source: 'test',
  systemPrompt: `You are the ${name} test agent.`, tools: [],
})
const tool = (name: string): ToolDefinition => ({ type: 'function', function: { name, description: `${name} tool`, parameters: { type: 'object', properties: {} } } })
const SKILLS = '- deploy-check: SKILLS_INDEX_MARKER verify release readiness'

async function childSystemPrompt(excludeTools: string[]): Promise<string> {
  const client = new CapturingClient(); const registry = new ToolRegistry()
  const host = createNativeSubagentHost({
    agentDefinitions: new Map([['coder', def('coder', excludeTools)]]), cwd: process.cwd(), eventBus: new DaemonSubagentEventBus(),
    llm: client, model: 'test-model', permissionMode: 'accept-all', skills: SKILLS,
    toolExecutor: registry, tools: [tool('ReadFile'), tool('SkillTool')],
  })
  try {
    const child = await host.managerPort.spawn({ message: 'do the work', promptProfile: 'coder', title: 'Child' })
    await host.managerPort.wait([child.id], 2_000)
    return client.requests[0]?.messages.filter(m => m.role === 'system').map(m => String(m.content)).join('\n') ?? ''
  } finally { await host.manager.shutdown() }
}

test('the skills index reaches a child only when its effective tools include SkillTool', async () => {
  const withSkill = await childSystemPrompt([])
  expect(withSkill).toContain('SKILLS_INDEX_MARKER')
  const without = await childSystemPrompt(['SkillTool'])
  expect(without).toContain('You are the coder test agent.')
  expect(without).not.toContain('SKILLS_INDEX_MARKER')
  expect(without).not.toContain('activate it with SkillTool')
})
